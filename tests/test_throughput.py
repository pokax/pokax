"""Parity tests for fixed-width selection, queue scheduling and device staging."""

import jax
import numpy as np
import pytest

import pokax
from pokax.accelerator import battle
from pokax.accelerator.fixtures import LEFT, RIGHT
from pokax.accelerator.matchup import compile_matchup
from pokax.accelerator.queue import play_queue
from pokax.common.constants import Phase, default_teams_dir
from pokax.rl import BattleNetConfig, DoubleBufferedVecRunner, build_dex_tables, init_rnad_state, load_team_dir
from pokax.rl.staging import pack_frame, unpack_frame
from pokax.singles_63.constants import CANONICAL_60_INDICES
from pokax.singles_63.observation import alloc_batch_obs_buffers
from scripts.benchmark_device_battles import verify
from scripts.benchmark_lanes import pack, select


@pytest.mark.parametrize("lanes", [16, 128])
def test_packed_actions_tail(lanes):
    masks = np.arange(1, 260, dtype=np.uint16) * np.uint16(137)
    bits = (masks[:, None] >> np.arange(16)) & 1
    ranks = np.arange(len(bits)) % bits.sum(axis=1)
    expected = (bits.cumsum(axis=1) > ranks[:, None]).argmax(axis=1)
    packed = pack(bits, ranks, lanes)
    for dtype in (np.uint16, np.uint32):
        actual = np.asarray(select(packed.astype(dtype))).ravel()
        np.testing.assert_array_equal(actual[: len(bits)], expected)
        assert (actual[len(bits) :] == 15).all()


def test_queue_preserves_game_ids_and_partial_tail():
    assert verify(7, first=19) > 7
    match = compile_matchup(LEFT, RIGHT)
    seeds = battle.prepare_seeds(19, 37)
    ref = battle.play(match, seeds)
    assert (np.asarray(ref.phase) == Phase.TERMINAL).all()
    assert not np.asarray(ref.invalid).any()
    for refill in (False, True):
        result = play_queue(match, seeds, lanes=7, refill=refill)
        for name in ("winner", "steps", "invalid"):
            np.testing.assert_array_equal(getattr(result, name), getattr(ref, name))
        assert int(result.rounds) * 7 >= int(ref.steps.sum()) - 37


def test_frame_preserves_ids_float_bits_and_reset_flags():
    source = alloc_batch_obs_buffers(3)
    rng = np.random.default_rng(72)
    for arr in source.values():
        if arr.dtype == np.float32:
            arr[:] = rng.normal(size=arr.shape)
        elif arr.dtype == np.bool_:
            arr[:] = rng.integers(2, size=arr.shape)
        else:
            arr[:] = rng.integers(-(2**31), 2**31, size=arr.shape, dtype=np.int32)
    frame = pack_frame(source)
    obs, phase, needs, reset = unpack_frame(jax.device_put(frame))
    for key, value in obs.items():
        expected = source["preview_mask"][..., CANONICAL_60_INDICES] if key == "preview_mask_60" else source[key]
        assert value.dtype == expected.dtype
        np.testing.assert_array_equal(value, expected)
    for value, key in zip((phase, needs, reset), ("phase", "needs_action", "terminated"), strict=True):
        np.testing.assert_array_equal(value, source[key])


@pytest.mark.parametrize("buffers", [1, 2])
def test_device_staging_matches_host_across_rollouts(buffers):
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    net = BattleNetConfig(d_model=32, num_layers=1, critic_d_model=32, critic_num_layers=1)
    key = jax.random.PRNGKey(42)
    state = init_rnad_state(key, vocab, net, num_envs=5)
    teams = load_team_dir(default_teams_dir("regmd_train"))
    runners = [
        DoubleBufferedVecRunner(
            teams,
            num_envs=5,
            horizon=16,
            net_cfg=net,
            dex_tables=tables,
            seed=42,
            num_buffers=buffers,
            dex=env.dex,
            rollout_staging=mode,
        )
        for mode in ("host", "device")
    ]
    try:
        for i in range(3):
            left, right = [runner.collect_rollout(state.params["actor"], key) for runner in runners]
            assert jax.tree.structure(left) == jax.tree.structure(right)
            for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
                assert a.dtype == b.dtype
                np.testing.assert_array_equal(a, b)
            key = left[1]
            if i == 0:
                saved = right[0]
                snapshot = [np.array(x) for x in jax.tree.leaves(saved)]
        for a, b in zip(snapshot, jax.tree.leaves(saved), strict=True):
            np.testing.assert_array_equal(a, b)
        assert runners[0].episodes_completed == runners[1].episodes_completed > 0
    finally:
        for runner in runners:
            runner.close()
