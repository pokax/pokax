#!/usr/bin/env python3
"""Controlled ablation across critic history modes (`none`, `gru`, `actor_carry`)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import jax
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pokax  # noqa: E402
from pokax.arena import Arena  # noqa: E402
from pokax.common.constants import OBS_SCHEMA_VERSION, default_teams_dir  # noqa: E402
from pokax.rl import (  # noqa: E402
    EVAL_BASE_SEED,
    VALID_CRITIC_HISTORY_MODES,
    BattleNetConfig,
    DoubleBufferedVecRunner,
    RNaDActor,
    RNaDConfig,
    build_dex_tables,
    build_eval_pairs,
    count_params,
    evaluate_agent,
    init_rnad_state,
    load_team_dir,
    rnad_update,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ablate critic_history_mode under identical seeds")
    parser.add_argument("--modes", nargs="+", default=list(VALID_CRITIC_HISTORY_MODES))
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eta", type=float, default=0.2)
    parser.add_argument("--m-period", type=int, default=50)
    parser.add_argument("--eval-pairs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    env = pokax.make("champions_singles_regmd")
    dex_tables, vocab = build_dex_tables(env.dex)
    train_teams = load_team_dir(default_teams_dir("regmd_train"))
    eval_teams = load_team_dir(default_teams_dir("regmd_eval"))
    print(
        f"[Ablation] obs_schema_v={OBS_SCHEMA_VERSION} | modes={args.modes} | "
        f"updates={args.updates} B={args.num_envs} T={args.horizon} D={args.d_model} "
        f"eval_pairs={args.eval_pairs} seed={args.seed}"
    )

    rnad_cfg = RNaDConfig(eta=args.eta, m_period=args.m_period, lr=args.lr)
    results: Dict[str, dict] = {}
    actors: Dict[str, RNaDActor] = {}

    for mode in args.modes:
        net_cfg = BattleNetConfig(
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            critic_d_model=args.d_model,
            critic_num_heads=args.num_heads,
            critic_num_layers=args.num_layers,
            critic_history_mode=mode,
        )
        key = jax.random.PRNGKey(args.seed)
        key, k_init = jax.random.split(key)
        state = init_rnad_state(k_init, vocab, net_cfg, num_envs=args.num_envs)
        jit_upd = jax.jit(lambda st, b, cfg=net_cfg: rnad_update(st, b, dex_tables, cfg, rnad_cfg))
        runner = DoubleBufferedVecRunner(
            train_teams,
            num_envs=args.num_envs,
            horizon=args.horizon,
            net_cfg=net_cfg,
            dex_tables=dex_tables,
            seed=args.seed,
            num_buffers=2,
            dex=env.dex,
        )
        v_losses: List[float] = []
        nb_losses: List[float] = []
        np_losses: List[float] = []
        t0 = time.perf_counter()
        try:
            for _ in range(args.updates):
                batch, key = runner.collect_rollout(
                    state.params["actor"],
                    key,
                    explore_eps=rnad_cfg.explore_eps,
                    preview_explore_eps=rnad_cfg.preview_explore_eps,
                )
                state, met = jit_upd(state, batch)
                v_losses.append(float(met["loss_critic"]))
                nb_losses.append(float(met["loss_neurd_battle"]))
                np_losses.append(float(met["loss_neurd_preview"]))
        finally:
            runner.close()
        dt = time.perf_counter() - t0
        actor = RNaDActor(state.params_target["actor"], dex_tables, net_cfg, greedy=False)
        actors[mode] = actor
        ev = evaluate_agent(env, actor, eval_teams, max_pairs=args.eval_pairs, base_seed=EVAL_BASE_SEED)
        tail = max(1, args.updates // 4)
        results[mode] = {
            "critic_params": count_params(state.params["critic"]),
            "actor_params": count_params(state.params["actor"]),
            "elapsed_s": round(dt, 2),
            "episodes": runner.episodes_completed,
            "v_loss_all_mean": float(np.mean(v_losses)),
            "v_loss_tail_mean": float(np.mean(v_losses[-tail:])),
            "nb_tail_mean": float(np.mean(nb_losses[-tail:])),
            "np_tail_mean": float(np.mean(np_losses[-tail:])),
            "eval": ev,
        }
        print(
            f"  [{mode:11s}] critic_p={results[mode]['critic_params']:,} | "
            f"v_all={results[mode]['v_loss_all_mean']:.4f} "
            f"v_tail={results[mode]['v_loss_tail_mean']:.4f} | "
            f"vs_Rand={ev['Random']['win_rate']:.1%} vs_MaxDmg={ev['MaxDamage']['win_rate']:.1%} "
            f"| {dt:.1f}s eps={runner.episodes_completed}"
        )

    pairwise: Dict[str, dict] = {}
    if len(args.modes) >= 2:
        arena = Arena(env)
        pairs = build_eval_pairs(eval_teams, max_pairs=args.eval_pairs)
        print("[Ablation] Pairwise duplicate matchups:")
        for i, m1 in enumerate(args.modes):
            for j in range(i + 1, len(args.modes)):
                m2 = args.modes[j]
                tr = arena.play_duplicate_matchup(
                    actors[m1].clone(),
                    actors[m2].clone(),
                    pairs,
                    base_seed=EVAL_BASE_SEED + (i * 10 + j) * 1000,
                )
                pairwise[f"{m1}_vs_{m2}"] = {
                    "p0_wins": tr.p0_wins,
                    "p1_wins": tr.p1_wins,
                    "ties": tr.ties,
                    "win_rate": tr.p0_win_rate,
                }
                print(
                    f"  {m1:11s} vs {m2:11s}: {tr.p0_wins:2d}-{tr.p1_wins:2d}-{tr.ties:2d} "
                    f"(wr={tr.p0_win_rate:.1%})"
                )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({"obs_schema_version": OBS_SCHEMA_VERSION, "modes": results, "pairwise": pairwise}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
