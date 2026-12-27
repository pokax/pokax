"""Fixed-seed evaluation baseline on held-out teams & historical checkpoint leagues."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pokax.arena import Actor, Arena, SplitActor
from pokax.rl.dex_features import build_dex_tables
from pokax.rl.model import BattleNetConfig, PreviewNetConfig
from pokax.rl.nn import load_checkpoint
from pokax.rl.rnad import load_rnad_checkpoint
from pokax.rl.runner import PreviewPolicyActor, RNaDBattleActor
from pokax.singles_63.players import MaxDamageBattleActor, RandomBattleActor, RandomPreviewActor

EVAL_BASE_SEED = 20260101


def load_team_dir(path: str | Path) -> List[str]:
    """Load all `.txt` Showdown-export teams sorted by filename."""
    root = Path(path)
    teams = [p.read_text(encoding="utf-8").strip() for p in sorted(root.glob("*.txt")) if p.is_file()]
    if not teams:
        raise ValueError(f"No .txt Showdown export teams found in {root}")
    return teams


def build_eval_pairs(
    teams: Sequence[str], *, max_pairs: Optional[int] = None
) -> List[Tuple[str, str]]:
    """Build deterministic round-robin ordered team pairs `(teams[i], teams[j])` for `i < j`."""
    if len(teams) < 2:
        raise ValueError(f"Need at least 2 teams to build evaluation pairs, got {len(teams)}")
    pairs: List[Tuple[str, str]] = [
        (teams[i], teams[j]) for i in range(len(teams)) for j in range(i + 1, len(teams))
    ]
    if max_pairs is not None:
        pairs = pairs[: max(1, int(max_pairs))]
    return pairs


def make_actor_from_checkpoint(
    path: str | Path,
    env: Any,
    *,
    use_target: bool = True,
    greedy: bool = False,
    temperature: float = 1.0,
) -> SplitActor:
    """Load a v2 full R-NaD checkpoint (or legacy v1 checkpoint) into a playable `SplitActor`."""
    dex_tables, _ = build_dex_tables(env.dex)
    ckpt_path = Path(path)

    # Peek metadata to handle both v2 (`load_rnad_checkpoint`) and legacy v1 checkpoints cleanly.
    raw_data, meta = load_checkpoint(ckpt_path)
    net_cfg = BattleNetConfig(**meta["net_cfg"]) if "net_cfg" in meta else BattleNetConfig()
    preview_cfg = PreviewNetConfig(**meta["preview_cfg"]) if "preview_cfg" in meta else PreviewNetConfig()

    if meta.get("checkpoint_version", 1) >= 2 and "params_target" in raw_data:
        state, preview_params, _, _ = load_rnad_checkpoint(ckpt_path, num_envs=1, net_cfg=net_cfg)
        battle_params = state.params_target if use_target else state.params
        actor_params = battle_params["actor"]
    else:
        battle_params = raw_data.get("battle_target" if use_target else "battle_params")
        if battle_params is None:
            actor_params = raw_data["actor"]
        else:
            actor_params = battle_params["actor"]
        preview_params = raw_data.get("preview_params", raw_data.get("preview"))

    battle_actor = RNaDBattleActor(
        actor_params, dex_tables, net_cfg, greedy=greedy, temperature=temperature
    )
    if preview_params is not None:
        preview_actor: Any = PreviewPolicyActor(
            preview_params, dex_tables, preview_cfg, greedy=greedy, temperature=temperature
        )
    else:
        preview_actor = RandomPreviewActor(canonical_60_only=True)
    return SplitActor(preview_actor, battle_actor)


def _summarize_tournament(tr: Any) -> Dict[str, Any]:
    return {
        "p0_wins": int(tr.p0_wins),
        "p1_wins": int(tr.p1_wins),
        "ties": int(tr.ties),
        "total_games": int(tr.total_games),
        "win_rate": float(tr.p0_win_rate),
        "avg_turns": float(tr.avg_turns),
    }


def evaluate_agent(
    env: Any,
    candidate: Actor,
    eval_teams: Sequence[str],
    *,
    historical_checkpoints: Sequence[str | Path] = (),
    max_pairs: Optional[int] = None,
    base_seed: int = EVAL_BASE_SEED,
    greedy_hist: bool = False,
) -> Dict[str, Any]:
    """Evaluate `candidate` with fixed seeds on held-out teams against baselines and history."""
    arena = Arena(env)
    pairs = build_eval_pairs(eval_teams, max_pairs=max_pairs)
    opponents: List[Tuple[str, Actor]] = [
        ("Random", SplitActor(RandomPreviewActor(canonical_60_only=True), RandomBattleActor())),
        ("MaxDamage", SplitActor(RandomPreviewActor(canonical_60_only=True), MaxDamageBattleActor())),
    ]
    for ckpt in historical_checkpoints:
        p = Path(ckpt)
        opponents.append(
            (f"ckpt:{p.stem}", make_actor_from_checkpoint(p, env, use_target=True, greedy=greedy_hist))
        )

    results: Dict[str, Any] = {}
    for opp_idx, (label, opp_actor) in enumerate(opponents):
        cand_actor = candidate.clone() if hasattr(candidate, "clone") else candidate
        opp_copy = opp_actor.clone() if hasattr(opp_actor, "clone") else opp_actor
        tr = arena.play_duplicate_matchup(
            cand_actor, opp_copy, pairs, base_seed=base_seed + opp_idx * 10_000
        )
        results[label] = _summarize_tournament(tr)
    return results


def evaluate_checkpoint_league(
    env: Any,
    checkpoint_paths: Sequence[str | Path],
    eval_teams: Sequence[str],
    *,
    max_pairs: Optional[int] = None,
    base_seed: int = EVAL_BASE_SEED,
    greedy: bool = False,
) -> Dict[str, Any]:
    """Run pairwise duplicate matchups among historical checkpoints on held-out eval teams."""
    paths = [Path(p) for p in checkpoint_paths]
    names = [p.stem for p in paths]
    n = len(paths)
    if n < 2:
        raise ValueError(f"Need at least 2 checkpoints for league evaluation, got {n}")

    actors = [make_actor_from_checkpoint(p, env, use_target=True, greedy=greedy) for p in paths]
    pairs = build_eval_pairs(eval_teams, max_pairs=max_pairs)
    arena = Arena(env)

    matrix: List[List[float]] = [[0.5 if i == j else 0.0 for j in range(n)] for i in range(n)]
    matchups: Dict[str, Any] = {}

    match_idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            ai = actors[i].clone()
            aj = actors[j].clone()
            tr = arena.play_duplicate_matchup(
                ai, aj, pairs, base_seed=base_seed + match_idx * 10_000
            )
            match_idx += 1
            wr = float(tr.p0_win_rate)
            matrix[i][j] = wr
            matrix[j][i] = 1.0 - wr
            matchups[f"{names[i]}_vs_{names[j]}"] = _summarize_tournament(tr)

    avg_win_rates = {
        names[i]: sum(matrix[i][j] for j in range(n) if j != i) / float(n - 1)
        for i in range(n)
    }
    return {
        "checkpoints": names,
        "win_rate_matrix": matrix,
        "avg_win_rates": avg_win_rates,
        "matchups": matchups,
    }


__all__ = [
    "EVAL_BASE_SEED",
    "build_eval_pairs",
    "evaluate_agent",
    "evaluate_checkpoint_league",
    "load_team_dir",
    "make_actor_from_checkpoint",
]
