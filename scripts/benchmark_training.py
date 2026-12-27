"""Warm, synchronized R-NaD and simulator timings. Run from the repository root."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pokax  # noqa: E402
from pokax.common.constants import default_teams_dir  # noqa: E402
from pokax.rl import (  # noqa: E402
    BattleNetConfig,
    DoubleBufferedVecRunner,
    RNaDConfig,
    build_dex_tables,
    init_rnad_state,
    load_team_dir,
    rnad_update,
)
from pokax.rl.runner import _CTS_OBS_KEYS  # noqa: E402
from pokax.rl.staging import pack_frame  # noqa: E402


def transfer_probe(obs, staging):
    # Separate synchronized probes. Exclude actor computation and device-side batch assembly.
    if staging == "device":
        inputs = pack_frame(obs)
    else:
        inputs = {k: obs[k] for k in (*_CTS_OBS_KEYS, "phase", "needs_action")}
    actions = np.zeros(obs["needs_action"].shape, np.int32)
    outputs = [actions] if staging == "device" else [actions, actions.copy(), actions.astype(np.float32)]
    upload = download = 0.0
    for i in range(21):
        fresh = jax.block_until_ready(jax.device_put(outputs))
        start = perf_counter()
        jax.block_until_ready(jax.device_put(inputs))
        mid = perf_counter()
        jax.device_get(fresh)
        end = perf_counter()
        if i:
            upload += mid - start
            download += end - mid
    return upload / 20, download / 20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--buffers", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--rollout-staging",
        choices=("host", "device"),
        default="host",
        help="Keep actor inputs and policy outputs on device across rollout steps",
    )
    parser.add_argument("--require-tpu", action="store_true", help="Fail if JAX did not select a TPU")
    args = parser.parse_args()
    if args.require_tpu and jax.default_backend() != "tpu":
        parser.error("TPU requested but JAX selected " + jax.default_backend())
    if min(args.envs, args.horizon, args.width, args.layers, args.updates) < 1 or args.width % 4:
        parser.error("positive sizes and width divisible by four required")
    teams = load_team_dir(default_teams_dir("regmd_train"))
    vec = pokax.make("champions_singles_regmd", num_envs=args.envs, team_pool=teams, seed=42)
    cts, priv = vec.alloc_obs_buffers(), vec.alloc_obs_buffers()
    vec.observe_both_into(cts, priv)
    step = encode = 0.0
    rng = np.random.default_rng(42)
    for i in range(210):
        preview = np.argmax(rng.random(cts["preview_mask"].shape) * cts["preview_mask"], axis=-1)
        battle = np.argmax(rng.random(cts["battle_mask"].shape) * cts["battle_mask"], axis=-1)
        actions = np.where(cts["phase"][:, None] == 0, preview, battle)
        start = perf_counter()
        vec._step_actions(actions)
        mid = perf_counter()
        vec.observe_both_into(cts, priv)
        end = perf_counter()
        if i >= 10:
            step += mid - start
            encode += end - mid

    tables, vocab = build_dex_tables(vec.dex)
    net = BattleNetConfig(
        ordered_preview=True,
        d_model=args.width,
        num_heads=4,
        num_layers=args.layers,
        critic_d_model=args.width,
        critic_num_heads=4,
        critic_num_layers=args.layers,
    )
    cfg = RNaDConfig()
    key, init = jax.random.split(jax.random.PRNGKey(42))
    state = init_rnad_state(init, vocab, net, num_envs=args.envs)
    update = jax.jit(lambda st, batch: rnad_update(st, batch, tables, net, cfg))
    runner = DoubleBufferedVecRunner(
        teams,
        num_envs=args.envs,
        horizon=args.horizon,
        net_cfg=net,
        dex_tables=tables,
        rollout_staging=args.rollout_staging,
        dex=vec.dex,
        seed=42,
        num_buffers=args.buffers,
    )
    try:
        # Isolate actor + staging on one buffer without advancing the simulation.
        slot = runner._slots[0]
        upload, download = transfer_probe(slot.cur_cts, args.rollout_staging)
        for i in range(21):
            if i == 1:
                actor_start = perf_counter()
            _, key = runner._prepare_and_sample_slot(
                slot, 0, state.params["actor"], key, cfg.explore_eps, cfg.preview_explore_eps
            )
            jax.block_until_ready(slot.pending_carry)
            slot.pending_carry = None
            slot.frames.clear()
        actor = perf_counter() - actor_start
        collect = learn = 0.0
        for i in range(args.updates + 1):
            start = perf_counter()
            batch, key = runner.collect_rollout(
                state.params["actor"], key, explore_eps=cfg.explore_eps, preview_explore_eps=cfg.preview_explore_eps
            )
            jax.block_until_ready(batch)
            mid = perf_counter()
            state, metrics = update(state, batch)
            jax.block_until_ready((state, metrics))
            end = perf_counter()
            if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(metrics)):
                raise FloatingPointError(f"non-finite metrics at update {i}")
            if i:
                collect += mid - start
                learn += end - mid
            else:
                initial_episodes = runner.episodes_completed
        count = args.envs * args.horizon * args.updates
        print(
            json.dumps(
                {
                    "backend": jax.default_backend(),
                    "jax_version": jax.__version__,
                    "device": jax.devices()[0].device_kind,
                    **vars(args),
                    "actual_buffers": runner.num_buffers,
                    "actor_output_arrays_to_host_per_step": 1 if args.rollout_staging == "device" else 3,
                    "rollout_pct": 100 * collect / (collect + learn),
                    "learner_pct": 100 * learn / (collect + learn),
                    "isolated_step_ms_per_update": 1000 * step * args.horizon / 200,
                    "isolated_encode_ms_per_update": 1000 * encode * args.horizon / 200,
                    "isolated_upload_ms_per_slot": 1000 * upload,
                    "isolated_download_ms_per_slot": 1000 * download,
                    "rollout_ms": 1000 * collect / args.updates,
                    "end_to_end_ms": 1000 * (collect + learn) / args.updates,
                    "loss": float(metrics["loss_total"]),
                    "step_env_steps_s": 200 * args.envs / step,
                    "dual_encode_env_steps_s": 200 * args.envs / encode,
                    "actor_preview_env_steps_s": 20 * (slot.end - slot.start) / actor,
                    "rollout_env_steps_s": count / collect,
                    "update_ms": 1000 * learn / args.updates,
                    "training_env_steps_s": count / (collect + learn),
                    "training_updates_s": args.updates / (collect + learn),
                    "completed_games": runner.episodes_completed - initial_episodes,
                },
                indent=2,
            )
        )
    finally:
        runner.close()


if __name__ == "__main__":
    main()
