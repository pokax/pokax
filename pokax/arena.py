"""Standalone Arena match runner and SplitActor composition (inspired by `mahjax/arena.py`).

Decouples evaluation & tournament orchestration from both UI and RL training loops,
and natively supports plugging a separate Team Preview Neural Network (`PreviewActor`)
together with an In-Battle Policy (`BattleActor`) via `SplitActor`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from pokax.common.constants import Phase
from pokax.common.env import PokeEnv

#: `(obs_dict, rng) -> int action_id` (preview id in TeamPreview, battle id in Turn/ForceSwitch)
Actor = Callable[[Dict[str, Any], np.random.Generator], int]
PreviewActor = Callable[[Dict[str, Any], np.random.Generator], int]
BattleActor = Callable[[Dict[str, Any], np.random.Generator], int]


class SplitActor:
    """Composes an independent Team Preview model and an In-Battle model into one Actor."""

    def __init__(self, preview_actor: PreviewActor, battle_actor: BattleActor):
        self.preview_actor = preview_actor
        self.battle_actor = battle_actor

    def reset(self) -> None:
        if hasattr(self.preview_actor, "reset"):
            self.preview_actor.reset()
        if hasattr(self.battle_actor, "reset"):
            self.battle_actor.reset()

    def clone(self) -> "SplitActor":
        p_copy = self.preview_actor.clone() if hasattr(self.preview_actor, "clone") else self.preview_actor
        b_copy = self.battle_actor.clone() if hasattr(self.battle_actor, "clone") else self.battle_actor
        return SplitActor(p_copy, b_copy)

    def snapshot_state(self) -> Any:
        if hasattr(self.battle_actor, "snapshot_state"):
            return self.battle_actor.snapshot_state()
        return None

    def restore_state(self, state: Any) -> None:
        if state is not None and hasattr(self.battle_actor, "restore_state"):
            self.battle_actor.restore_state(state)

    def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
        if obs.get("phase") == int(Phase.TEAM_PREVIEW):
            return int(self.preview_actor(obs, rng))
        return int(self.battle_actor(obs, rng))


@dataclass(frozen=True)
class MatchResult:
    winner: Optional[int]
    turns: int
    steps: int
    terminated: bool
    seed: int
    pkai_log_path: Optional[str] = None


@dataclass(frozen=True)
class TournamentResult:
    p0_wins: int
    p1_wins: int
    ties: int
    total_games: int
    avg_turns: float

    @property
    def p0_win_rate(self) -> float:
        return (self.p0_wins + 0.5 * self.ties) / max(self.total_games, 1)


class Arena:
    """Runs single matches or mirrored-seed duplicate evaluations on any `PokeEnv`."""

    def __init__(self, env: PokeEnv):
        self.env = env

    def play_match(
        self,
        actors: Tuple[Actor, Actor],
        teams: Tuple[str, str],
        *,
        seed: int = 0,
        max_steps: int = 512,
        record_pkai_path: Optional[Union[str, Path]] = None,
    ) -> MatchResult:
        rng0 = np.random.default_rng(seed * 2 + 1)
        rng1 = np.random.default_rng(seed * 2 + 2)
        a0_actor = actors[0]
        a1_actor = actors[1]
        if a0_actor is a1_actor and hasattr(a1_actor, "clone"):
            a1_actor = a1_actor.clone()
        if hasattr(a0_actor, "reset"):
            a0_actor.reset()
        if hasattr(a1_actor, "reset"):
            a1_actor.reset()

        res = self.env.reset(
            teams[0],
            teams[1],
            seed=seed,
            record_log=record_pkai_path is not None,
        )
        steps = 0
        while not res.terminated and steps < max_steps:
            obs0 = self.env.observe(0)
            obs1 = self.env.observe(1)
            a0 = int(a0_actor(obs0, rng0)) if res.needs_action[0] else 15
            a1 = int(a1_actor(obs1, rng1)) if res.needs_action[1] else 15
            res = self.env.step((a0, a1))
            steps += 1

        saved_path: Optional[str] = None
        if record_pkai_path is not None:
            # Direct Rust serialization + Zstd/Gzip compression (zero Python JSON round-trips)
            self.env.engine.save_pkai_log(str(record_pkai_path))
            saved_path = str(record_pkai_path)

        return MatchResult(
            winner=res.winner,
            turns=res.turn,
            steps=steps,
            terminated=res.terminated,
            seed=seed,
            pkai_log_path=saved_path,
        )

    def play_duplicate_matchup(
        self,
        candidate: Actor,
        baseline: Actor,
        team_pairs: Sequence[Tuple[str, str]],
        *,
        base_seed: int = 0,
    ) -> TournamentResult:
        """Duplicate evaluation: plays each (team_a, team_b, seed) twice swapping seats."""
        c_wins = 0
        b_wins = 0
        ties = 0
        total_turns = 0
        total_games = 0

        for idx, (ta, tb) in enumerate(team_pairs):
            s = base_seed + idx
            # Game A: candidate as P1 (side 0)
            r1 = self.play_match((candidate, baseline), (ta, tb), seed=s)
            total_turns += r1.turns
            total_games += 1
            if r1.winner == 0:
                c_wins += 1
            elif r1.winner == 1:
                b_wins += 1
            else:
                ties += 1

            # Game B: candidate as P2 (side 1) with mirrored teams
            r2 = self.play_match((baseline, candidate), (tb, ta), seed=s)
            total_turns += r2.turns
            total_games += 1
            if r2.winner == 1:
                c_wins += 1
            elif r2.winner == 0:
                b_wins += 1
            else:
                ties += 1

        return TournamentResult(
            p0_wins=c_wins,
            p1_wins=b_wins,
            ties=ties,
            total_games=total_games,
            avg_turns=total_turns / max(total_games, 1),
        )
