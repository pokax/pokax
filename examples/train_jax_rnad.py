#!/usr/bin/env python3
"""Colab GPU / TPU Pure-JAX Unified R-NaD Trainer for Pokémon Champions Singles 6-3 (Reg M-D).

Trains a single unified **BattleNet** (Hierarchical Entity-Transformer + Event Cross-Attention
+ Single-Layer GRU + 120-action Ordered Team Preview Head + 16-action Battle Pointer Head
+ History-Aware Asymmetric Privileged Critic + Aux-Belief Head) inside ONE OpenSpiel-style
**R-NaD** game using a **double-buffered Rust Rayon `VecEngine`**.

Usage:
    # Fast local CPU smoke test
    python examples/train_jax_rnad.py --updates 5 --num-envs 8 --horizon 16 --d-model 64 --eval-pairs 2

    # Colab GPU / multi-core run with resumable full checkpoints
    python examples/train_jax_rnad.py --updates 2000 --num-envs 128 --horizon 32 --d-model 128 \\
        --critic-history-mode gru --checkpoint-dir checkpoints/run1 --checkpoint-every 500 \\
        --save-checkpoint checkpoints/rnad_regmd.npz
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import List

import jax

import pokax
from pokax.common.constants import OBS_SCHEMA_VERSION, default_teams_dir
from pokax.rl import (
    EVAL_BASE_SEED,
    VALID_ARCHS,
    VALID_CRITIC_HISTORY_MODES,
    VALID_FTT_EVENT_MODES,
    VALID_FTT_TOPOLOGIES,
    VALID_KV_DTYPES,
    BattleNetConfig,
    DoubleBufferedVecRunner,
    RNaDActor,
    RNaDConfig,
    build_dex_tables,
    count_params,
    evaluate_agent,
    init_rnad_state,
    load_rnad_checkpoint,
    load_team_dir,
    rnad_update,
    save_rnad_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-JAX unified R-NaD trainer for pokax Singles 6-3")
    parser.add_argument("--updates", type=int, default=20, help="Number of R-NaD updates to run")
    parser.add_argument("--num-envs", type=int, default=16, help="Total parallel battles `B`")
    parser.add_argument("--horizon", type=int, default=16, help="Rollout horizon `T` per update")
    parser.add_argument("--num-buffers", type=int, default=2, help="Double-buffer slots (1 or 2)")
    parser.add_argument("--d-model", type=int, default=128, help="Entity Transformer hidden dim")
    parser.add_argument("--num-layers", type=int, default=3, help="Entity Transformer depth")
    parser.add_argument("--num-heads", type=int, default=4, help="Attention heads")
    parser.add_argument("--arch", choices=VALID_ARCHS, default="gru", help="Actor temporal backbone: gru | ftt")
    parser.add_argument("--ftt-window", type=int, default=32, help="FTT temporal sliding window W")
    parser.add_argument(
        "--ftt-attn-dim",
        type=int,
        default=None,
        help="FTT attention projection dim (default: d_model)",
    )
    parser.add_argument(
        "--ftt-kv-dtype",
        choices=VALID_KV_DTYPES,
        default="float32",
        help="FTT KV cache storage dtype: float32 | bfloat16",
    )
    parser.add_argument(
        "--ftt-topology",
        choices=VALID_FTT_TOPOLOGIES,
        default="v2",
        help="FTT token topology: v1 (M0 17-tok) | v2 (M1 20-tok linked)",
    )
    parser.add_argument(
        "--ftt-event-mode",
        choices=VALID_FTT_EVENT_MODES,
        default="delta_route",
        help="FTT Pre-FTT event injection: legacy_xattn | delta_route | delta_route+xattn",
    )
    parser.add_argument(
        "--critic-history-mode",
        choices=VALID_CRITIC_HISTORY_MODES,
        default=None,
        help="Critic history conditioning: none | gru | actor_carry (default: actor_carry for ftt, gru for gru)",
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="Actor AdamW learning rate")
    parser.add_argument("--critic-lr", type=float, default=None, help="Critic AdamW learning rate")
    parser.add_argument("--eta", type=float, default=0.2, help="R-NaD KL regularization eta")
    parser.add_argument("--m-period", type=int, default=500, help="Anchor rotation period T_reg")
    parser.add_argument("--explore-eps", type=float, default=0.05, help="Battle exploration floor")
    parser.add_argument(
        "--preview-explore-eps", type=float, default=0.10, help="Preview exploration floor"
    )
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
    parser.add_argument("--rollout-staging", choices=("host", "device"), default="host",
                        help="Keep actor inputs and policy outputs on device across rollout steps")
    parser.add_argument("--require-tpu", action="store_true", help="Fail if JAX did not select a TPU")
    parser.add_argument("--metrics-jsonl", type=Path, help="Append one record per update and evaluation")
    parser.add_argument("--eval-every", type=int, default=0, help="Evaluate every N global steps plus the final step")
    args = parser.parse_args()
    if args.updates < 1 or min(args.eval_pairs, args.eval_every, args.checkpoint_every) < 0:
        parser.error("expected positive updates and nonnegative intervals and eval pairs")
    if args.eval_every and not args.eval_pairs:
        parser.error("--eval-every requires positive --eval-pairs")
    if args.checkpoint_every and not args.checkpoint_dir:
        parser.error("--checkpoint-every requires --checkpoint-dir")
    if args.metrics_jsonl:
        args.metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if args.require_tpu and jax.default_backend() != "tpu":
        parser.error("TPU requested but JAX selected " + jax.default_backend())

    print(
        f"[JAX] devices={jax.devices()} backend={jax.default_backend()} "
        f"| obs_schema_v={OBS_SCHEMA_VERSION}"
    )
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

    critic_history_mode = (
        args.critic_history_mode
        if args.critic_history_mode is not None
        else ("actor_carry" if args.arch == "ftt" else "gru")
    )
    net_cfg = BattleNetConfig(
        ordered_preview=True,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        critic_d_model=args.d_model,
        critic_num_heads=args.num_heads,
        critic_num_layers=args.num_layers,
        critic_history_mode=critic_history_mode,
        arch=args.arch,
        ftt_window=args.ftt_window,
        ftt_attn_dim=args.ftt_attn_dim,
        ftt_kv_dtype=args.ftt_kv_dtype,
        ftt_topology=args.ftt_topology,
        ftt_event_mode=args.ftt_event_mode,
    )
    rnad_cfg = RNaDConfig(
        eta=args.eta,
        m_period=args.m_period,
        lr=args.lr,
        critic_lr=args.critic_lr,
        explore_eps=args.explore_eps,
        preview_explore_eps=args.preview_explore_eps,
    )

    key = jax.random.PRNGKey(args.seed)
    key, k_bat = jax.random.split(key, 2)

    if args.resume:
        state, resume_meta = load_rnad_checkpoint(args.resume, num_envs=args.num_envs)
        if "sampling_key" in resume_meta:
            key = jax.numpy.asarray(resume_meta["sampling_key"], dtype=jax.numpy.uint32)
        if "net_cfg" in resume_meta:
            net_cfg = BattleNetConfig(**resume_meta["net_cfg"])
        if "rnad_cfg" in resume_meta:
            rnad_cfg = RNaDConfig(**resume_meta["rnad_cfg"])
        print(
            f"[Resume] restored {args.resume} at step={int(state.step)} m_step={int(state.m_step)} "
            f"(critic_history={net_cfg.critic_history_mode})"
        )
    else:
        state = init_rnad_state(k_bat, vocab, net_cfg, num_envs=args.num_envs)

    arch_desc = (
        f"ftt[{net_cfg.ftt_topology}/{net_cfg.ftt_event_mode}](W={net_cfg.ftt_window},kv={net_cfg.ftt_kv_dtype})"
        if net_cfg.arch == "ftt"
        else "gru"
    )
    print(
        f"[Models] UnifiedActor[{arch_desc}]={count_params(state.params['actor']):,} params | "
        f"PrivCritic({net_cfg.critic_history_mode})={count_params(state.params['critic']):,} params"
    )

    jit_rnad_update = jax.jit(lambda st, b: rnad_update(st, b, dex_tables, net_cfg, rnad_cfg))
    runner = DoubleBufferedVecRunner(
        team_pool,
        num_envs=args.num_envs,
        horizon=args.horizon,
        net_cfg=net_cfg,
        dex_tables=dex_tables,
        rollout_staging=args.rollout_staging,
        seed=args.seed + int(state.step),
        num_buffers=args.num_buffers,
        dex=env.dex,
    )

    def _meta() -> dict:
        return {
            "sampling_key": key.tolist(),
            "format_id": rep["format_id"],
            "net_cfg": asdict(net_cfg),
            "rnad_cfg": asdict(rnad_cfg),
            "teams_dir": str(train_dir),
            "eval_teams_dir": str(eval_dir),
        }

    def record(kind, step, **data):
        if args.metrics_jsonl:
            with args.metrics_jsonl.open("a", encoding="utf-8") as stream:
                print(json.dumps(dict(kind=kind, step=step, **data), allow_nan=False), file=stream)

    def evaluate(step):
        eval_teams = load_team_dir(eval_dir)
        rnad_agent = RNaDActor(state.params_target["actor"], dex_tables, net_cfg, greedy=False)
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
        record("eval", step, matchups=eval_res)
        for label, stats in eval_res.items():
            print(
                f"[Arena Eval vs {label:16s}] wins={stats['p0_wins']}/{stats['total_games']} "
                f"(wr={stats['win_rate']:.1%}, avg_turns={stats['avg_turns']:.1f})"
            )

    try:
        t0 = time.perf_counter()
        total_env_steps = 0
        log_every = max(args.updates // 10, 1)

        for upd in range(1, args.updates + 1):
            batch, key = runner.collect_rollout(
                state.params["actor"],
                key,
                explore_eps=rnad_cfg.explore_eps,
                preview_explore_eps=rnad_cfg.preview_explore_eps,
            )
            state, metrics = jit_rnad_update(state, batch)
            step = int(state.step)
            values = {k: float(v) for k, v in jax.device_get(metrics).items()}
            if not all(math.isfinite(v) for v in values.values()):
                raise FloatingPointError(f"non-finite metrics at step {step}")
            record("train", step, metrics=values, episodes=runner.episodes_completed,
                   env_steps=args.num_envs * args.horizon, elapsed_s=time.perf_counter() - t0)
            total_env_steps += args.num_envs * args.horizon

            if args.checkpoint_dir and args.checkpoint_every > 0 and step % args.checkpoint_every == 0:
                cpath = Path(args.checkpoint_dir) / f"step_{int(state.step):06d}.npz"
                save_rnad_checkpoint(cpath, state, metadata=_meta())
                print(f"[Checkpoint] saved periodic checkpoint to {cpath}")

            if args.eval_every and step % args.eval_every == 0:
                evaluate(step)

            if upd == 1 or upd == args.updates or upd % log_every == 0:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                sps = total_env_steps / elapsed
                print(
                    f"[R-NaD step={int(state.step):5d} ({upd:4d}/{args.updates})] "
                    f"loss={float(metrics['loss_total']):.4f} "
                    f"(nb={float(metrics['loss_neurd_battle']):+.4f}, "
                    f"np={float(metrics['loss_neurd_preview']):+.4f}, "
                    f"v={float(metrics['loss_critic']):.4f}, "
                    f"belief={float(metrics['loss_belief']):.4f}) "
                    f"| H=({float(metrics['entropy']):.3f}, p={float(metrics['preview_entropy']):.3f}) "
                    f"| |KL|={float(metrics['mean_abs_kl']):.3f} "
                    f"| gnorm=(a={float(metrics['actor_grad_norm']):.2f}, "
                    f"c={float(metrics['critic_grad_norm']):.2f}) "
                    f"| eps={runner.episodes_completed} | {sps:,.0f} env-steps/s"
                )
    finally:
        runner.close()

    if args.save_checkpoint:
        out = save_rnad_checkpoint(args.save_checkpoint, state, metadata=_meta())
        print(f"[Checkpoint] saved full resumable state to {out} (step={int(state.step)})")

    if args.eval_pairs and (not args.eval_every or step % args.eval_every):
        evaluate(step)


if __name__ == "__main__":
    main()
