"""Check TPU StableHLO lowering on a development host. This does not execute TPU code."""

import sys
from functools import partial
from pathlib import Path

import jax
import numpy as np
from jax import export

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pokax  # noqa: E402
from pokax.accelerator import battle  # noqa: E402
from pokax.accelerator.fixtures import (  # noqa: E402
    ABILITY_LEFT,
    ABILITY_RIGHT,
    HELD_LEFT,
    HELD_RIGHT,
    ITEM_LEFT,
    ITEM_RIGHT,
    PIVOT_LEFT,
    PIVOT_RIGHT,
    STAGE_LEFT,
    STAGE_RIGHT,
    STAT_LEFT,
    STAT_RIGHT,
    SUITE_PAIRS,
)
from pokax.accelerator.matchup import compile_matchup, compile_pool  # noqa: E402
from pokax.accelerator.queue import play_queue, replay_schedule  # noqa: E402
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
from pokax.rl.staging import assemble_frames, pack_frame  # noqa: E402
from scripts.benchmark_device_battles import _advance, _preview, mixed_schedule  # noqa: E402
from scripts.benchmark_lanes import select  # noqa: E402


def check(name, fn, *args):
    program = export.export(fn, platforms=("tpu",))(*args)
    print(f"{name}: {program.platforms} StableHLO OK, {len(program.out_avals)} outputs")


def main():
    check("selection", select, np.ones((8, 2, 128), np.uint32))
    match = compile_matchup(PIVOT_LEFT, PIVOT_RIGHT)
    seeds = battle.prepare_seeds(0, 257)
    check("resident", battle.play, match, seeds)
    check("refill", jax.jit(partial(play_queue, lanes=128)), match, seeds)
    check("mixed_refill", jax.jit(partial(play_queue, lanes=128)), mixed_schedule(0, len(seeds)), seeds)
    items = compile_pool([(ITEM_LEFT, ITEM_RIGHT), (PIVOT_LEFT, PIVOT_RIGHT)], np.arange(len(seeds)) % 2)
    check("item_refill", jax.jit(partial(play_queue, lanes=128)), items, seeds)
    held = compile_pool(
        [(PIVOT_LEFT, PIVOT_RIGHT), (HELD_LEFT, HELD_RIGHT), (STAT_LEFT, STAT_RIGHT)], np.arange(len(seeds)) % 3
    )
    check("held_refill", jax.jit(partial(play_queue, lanes=128)), held, seeds)
    abilities = compile_pool([(STAT_LEFT, STAT_RIGHT), (ABILITY_LEFT, ABILITY_RIGHT)], np.arange(len(seeds)) % 2)
    check("ability_refill", jax.jit(partial(play_queue, lanes=128)), abilities, seeds)
    stages = compile_pool([(PIVOT_LEFT, PIVOT_RIGHT), (STAGE_LEFT, STAGE_RIGHT)], np.arange(len(seeds)) % 2)
    check("stage_refill", jax.jit(partial(play_queue, lanes=128)), stages, seeds)
    random_team = tuple(member._replace(gender="", moves=(*member.moves[:3], "protect")) for member in STAGE_LEFT)
    mirror = compile_matchup(random_team, random_team)
    check("mirror_refill", jax.jit(partial(play_queue, lanes=128)), mirror, seeds)
    suite = mixed_schedule(0, len(seeds), SUITE_PAIRS)
    state, _ = jax.eval_shape(battle.initial, suite, seeds)
    check("suite_preview", jax.jit(_preview), suite, seeds)
    check("suite_step", jax.jit(_advance), suite, state)
    check("suite_resident", battle.play, suite, seeds)
    check("suite_waves", jax.jit(partial(play_queue, lanes=128, refill=False)), suite, seeds)
    check("suite_refill", jax.jit(partial(play_queue, lanes=128)), suite, seeds)
    check("compaction", jax.jit(partial(replay_schedule, lanes=128)), state.steps)
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    net = BattleNetConfig(ordered_preview=True, d_model=32, num_layers=1, critic_d_model=32, critic_num_layers=1)
    key = jax.random.PRNGKey(42)
    state = init_rnad_state(key, vocab, net, num_envs=8)
    runner = DoubleBufferedVecRunner(
        load_team_dir(default_teams_dir("regmd_train")),
        num_envs=8,
        horizon=4,
        net_cfg=net,
        dex_tables=tables,
        dex=env.dex,
        rollout_staging="device",
    )
    try:
        slot = runner._slots[0]
        frame = pack_frame(slot.cur_cts)
        args = (state.params["actor"], slot.carry, frame, key, 0.05, 0.1)
        check("actor", runner._jit_sample_frame, *args)
        _, actions, lp, _, _ = jax.eval_shape(runner._jit_sample_frame, *args)
        shard = ((frame, actions, lp),) * runner.horizon
        check("assembly", assemble_frames, (shard,) * runner.num_buffers)
        batch, _ = runner.collect_rollout(state.params["actor"], key)
        update = jax.jit(lambda st, b: rnad_update(st, b, tables, net, RNaDConfig()))
        check("learner", update, state, batch)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
