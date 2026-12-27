#!/usr/bin/env python3
"""Colab GPU / TPU Pure-JAX R-NaD Training Entrypoint for Pokémon Champions Singles 6-3 (Reg M-D).

Trains:
1. **BattleNet** (Hierarchical Entity-Transformer + Event Cross-Attention + Single-Layer GRU
   + Asymmetric Privileged Critic + Aux-Belief Head) via OpenSpiel-style **R-NaD** (per-action
   `1/mu` NeuRD + log-space moving KL anchor `pi_reg` + learner-side carry continuation +
   separate actor/critic AdamW) using a **double-buffered Rust Rayon `VecEngine`**.
2. **PreviewNet** (Standalone thin 2-layer Cross-Team Set-Transformer) continuously from completed
   self-play episode outcomes. Eval uses `PreviewPolicyActor` (matching rollout policy head).

Usage:
    # Fast local CPU smoke test
    python examples/train_jax_rnad.py --updates 5 --num-envs 8 --horizon 16 --d-model 64 --eval-pairs 2

    # Colab GPU / multi-core run with resumable full checkpoints
    python examples/train_jax_rnad.py --updates 2000 --num-envs 128 --horizon 32 --d-model 128 \\
        --checkpoint-dir checkpoints/run1 --checkpoint-every 500 \\
        --save-checkpoint checkpoints/rnad_regmd.npz
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from typing import List

import jax
import numpy as np

import pokax
from pokax.arena import SplitActor
from pokax.common.constants import default_teams_dir
from pokax.rl import (
    EVAL_BASE_SEED,
    BattleNetConfig,
    DoubleBufferedVecRunner,
    PreviewNetConfig,
    PreviewPolicyActor,
    RNaDBattleActor,
    RNaDConfig,
    adamw_init,
    build_dex_tables,
    count_params,
    evaluate_agent,
    init_preview_params,
    init_rnad_state,
    load_rnad_checkpoint,
    load_team_dir,
    preview_update_step,
    rnad_update,
    save_rnad_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-JAX R-NaD trainer for pokax Singles 6-3")
    parser.add_argument("--updates", type=int, default=20, help="Number of R-NaD updates to run")
    parser.add_argument("--num-envs", type=int, default=16, help="Total parallel battles `B`")
    parser.add_argument("--horizon", type=int, default=16, help="Rollout horizon `T` per update")
    parser.add_argument("--num-buffers", type=int, default=2, help="Double-buffer slots (1 or 2)")
    parser.add_argument("--d-model", type=int, default=128, help="Entity Transformer hidden dim")
    parser.add_argument("--num-layers", type=int, default=3, help="Entity Transformer depth")
    parser.add_argument("--num-heads", type=int, default=4, help="Attention heads")
    parser.add_argument("--lr", type=float, default=3e-4, help="Actor AdamW learning rate")
    parser.add_argument("--critic-lr", type=float, default=None, help="Critic AdamW learning rate")
    parser.add_argument("--eta", type=float, default=0.2, help="R-NaD KL regularization eta")
    parser.add_argument("--m-period", type=int, default=500, help="Anchor rotation period T_reg")
    parser.add_argument("--explore-eps", type=float, default=0.05, help="Behavior exploration floor")
    parser.add_argument(
        "--teams-dir",
        type=str,
        default=None,
        help="Training teams directory (default: pokax/data/teams/regmd_train)",
    )
    parser.add_argument(
        "--eval-teams-dir",
        type=str,
        default=None,
        help="Held-out eval teams directory (default: pokax/data/teams/regmd_eval)",
    )
    parser.add_argument(
        "--eval-pairs",
        type=int,
        default=0,
        help="Held-out duplicate eval pairs (0 disables eval; each pair plays 2 mirrored games)",
    )
    parser.add_argument(
        "--eval-checkpoints",
        nargs="*",
        default=[],
        help="Optional historical checkpoints to include in post-training eval",
    )
    parser.add_argument("--resume", type=str, default=None, help="Resume full RNaDState from .npz")
    parser.add_argument("--save-checkpoint", type=str, default=None, help="Final output .npz path")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Periodic checkpoint dir")
    parser.add_argument(
        "--checkpoint-every", type=int, default=0, help="Save periodic checkpoint every N updates"
    )
    parser.add_argument("--seed", type=int, default=42, help="Master PRNG seed")
    args = parser.parse_args()

    print(f"[JAX] devices={jax.devices()} backend={jax.default_backend()}")
    env = pokax.make("champions_singles_regmd")
    rep = env.support_report()
    print(
        f"[pokax] format={rep['format_id']} | moves={rep['supported_moves']}/{rep['total_moves']} "
        f"| items={rep['supported_items']}/{rep['total_items']} "
        f"| abilities={rep['supported_abilities']}/{rep['total_abilities']}"
    )

    dex_tables, vocab = build_dex_tables(env.dex)
    train_dir = Path(args.teams_dir) if args.teams_dir else default_teams_dir("regmd_train")
    eval_dir = Path(args.eval_teams_dir) if args.eval_teams_dir else default_teams_dir("regmd_eval")
    team_pool: List[str] = load_team_dir(train_dir)
    print(f"[Teams] loaded {len(team_pool)} train teams from {train_dir} | vocab={vocab}")

    net_cfg = BattleNetConfig(
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        critic_d_model=args.d_model,
        critic_num_heads=args.num_heads,
        critic_num_layers=args.num_layers,
    )
    preview_cfg = PreviewNetConfig()
    rnad_cfg = RNaDConfig(
        eta=args.eta,
        m_period=args.m_period,
        lr=args.lr,
        critic_lr=args.critic_lr,
        explore_eps=args.explore_eps,
    )

    key = jax.random.PRNGKey(args.seed)
    key, k_bat, k_prev = jax.random.split(key, 3)

    if args.resume:
        state, loaded_prev, loaded_prev_opt, resume_meta = load_rnad_checkpoint(
            args.resume, num_envs=args.num_envs, net_cfg=None
        )
        if "net_cfg" in resume_meta:
            net_cfg = BattleNetConfig(**resume_meta["net_cfg"])
        if "preview_cfg" in resume_meta:
            preview_cfg = PreviewNetConfig(**resume_meta["preview_cfg"])
        if "rnad_cfg" in resume_meta:
            rnad_cfg = RNaDConfig(**resume_meta["rnad_cfg"])
        preview_params = (
            loaded_prev
            if loaded_prev is not None
            else init_preview_params(k_prev, vocab, preview_cfg)
        )
        preview_opt = (
            loaded_prev_opt if loaded_prev_opt is not None else adamw_init(preview_params)
        )
        print(
            f"[Resume] restored {args.resume} at step={int(state.step)} m_step={int(state.m_step)}"
        )
    else:
        state = init_rnad_state(k_bat, vocab, net_cfg, num_envs=args.num_envs)
        preview_params = init_preview_params(k_prev, vocab, preview_cfg)
        preview_opt = adamw_init(preview_params)

    print(
        f"[Models] BattleActor={count_params(state.params['actor']):,} params | "
        f"PrivCritic={count_params(state.params['critic']):,} params | "
        f"PreviewNet={count_params(preview_params):,} params"
    )

    jit_rnad_update = jax.jit(lambda st, b: rnad_update(st, b, dex_tables, net_cfg, rnad_cfg))
    jit_preview_update = jax.jit(
        lambda p, opt, ob, c0, c1, y: preview_update_step(
            p, opt, ob, c0, c1, y, dex_tables, preview_cfg
        )
    )

    runner = DoubleBufferedVecRunner(
        team_pool,
        num_envs=args.num_envs,
        horizon=args.horizon,
        net_cfg=net_cfg,
        dex_tables=dex_tables,
        seed=args.seed + int(state.step),
        num_buffers=args.num_buffers,
        dex=env.dex,
        preview_cfg=preview_cfg,
    )
    np_rng = np.random.default_rng(args.seed + 999 + int(state.step))

    def _meta() -> dict:
        return {
            "format_id": rep["format_id"],
            "net_cfg": asdict(net_cfg),
            "preview_cfg": asdict(preview_cfg),
            "rnad_cfg": asdict(rnad_cfg),
            "teams_dir": str(train_dir),
            "eval_teams_dir": str(eval_dir),
        }

    try:
        t0 = time.perf_counter()
        total_env_steps = 0
        log_every = max(args.updates // 10, 1)

        for upd in range(1, args.updates + 1):
            batch, key = runner.collect_rollout(
                state.params["actor"],
                key,
                explore_eps=rnad_cfg.explore_eps,
                preview_params=preview_params if len(runner.preview_buffer) >= 32 else None,
            )
            state, metrics = jit_rnad_update(state, batch)
            total_env_steps += args.num_envs * args.horizon

            prev_bce = float("nan")
            prev_batch = runner.preview_buffer.sample_batch(64, np_rng)
            if prev_batch is not None:
                p_obs, p_c0, p_c1, p_y = prev_batch
                preview_params, preview_opt, p_met = jit_preview_update(
                    preview_params, preview_opt, p_obs, p_c0, p_c1, p_y
                )
                prev_bce = float(p_met["preview_bce"])

            if args.checkpoint_dir and args.checkpoint_every > 0 and upd % args.checkpoint_every == 0:
                cpath = Path(args.checkpoint_dir) / f"step_{int(state.step):06d}.npz"
                save_rnad_checkpoint(
                    cpath, state, preview_params, preview_opt, metadata=_meta()
                )
                print(f"[Checkpoint] saved periodic checkpoint to {cpath}")

            if upd == 1 or upd == args.updates or upd % log_every == 0:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                sps = total_env_steps / elapsed
                print(
                    f"[R-NaD step={int(state.step):5d} ({upd:4d}/{args.updates})] "
                    f"loss={float(metrics['loss_total']):.4f} "
                    f"(neurd={float(metrics['loss_neurd']):+.4f}, "
                    f"v={float(metrics['loss_critic']):.4f}, "
                    f"belief={float(metrics['loss_belief']):.4f}) "
                    f"| H={float(metrics['entropy']):.3f} "
                    f"| |KL|={float(metrics['mean_abs_kl']):.3f} "
                    f"| gnorm=(a={float(metrics['actor_grad_norm']):.2f}, "
                    f"c={float(metrics['critic_grad_norm']):.2f}) "
                    f"| prev_bce={prev_bce:.3f} "
                    f"| eps={runner.episodes_completed} | {sps:,.0f} env-steps/s"
                )
    finally:
        runner.close()

    if args.save_checkpoint:
        out = save_rnad_checkpoint(
            args.save_checkpoint, state, preview_params, preview_opt, metadata=_meta()
        )
        print(f"[Checkpoint] saved full resumable state to {out} (step={int(state.step)})")

    if args.eval_pairs > 0:
        eval_teams = load_team_dir(eval_dir)
        rnad_agent = SplitActor(
            PreviewPolicyActor(preview_params, dex_tables, preview_cfg, greedy=False),
            RNaDBattleActor(state.params_target["actor"], dex_tables, net_cfg, greedy=False),
        )
        print(
            f"[Eval] Running held-out eval on {eval_dir} "
            f"({args.eval_pairs} pairs = {args.eval_pairs * 2} games/opp, seed={EVAL_BASE_SEED})"
        )
        eval_res = evaluate_agent(
            env,
            rnad_agent,
            eval_teams,
            historical_checkpoints=args.eval_checkpoints,
            max_pairs=args.eval_pairs,
            base_seed=EVAL_BASE_SEED,
        )
        for label, stats in eval_res.items():
            print(
                f"[Arena Eval vs {label:16s}] wins={stats['p0_wins']}/{stats['total_games']} "
                f"(wr={stats['win_rate']:.1%}, avg_turns={stats['avg_turns']:.1f})"
            )


if __name__ == "__main__":
    main()
