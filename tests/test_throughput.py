"""Parity tests for fixed-width selection, queue scheduling and device staging."""

import json
import os
import sys

import jax
import numpy as np
import pytest

import pokax
from pokax.accelerator import battle
from pokax.accelerator.fixtures import (
    ABILITY_LEFT,
    ABILITY_RIGHT,
    HELD_LEFT,
    HELD_RIGHT,
    ITEM_LEFT,
    ITEM_RIGHT,
    LEFT,
    MIXED_PAIRS,
    PIVOT_LEFT,
    PIVOT_RIGHT,
    RIGHT,
    STAGE_LEFT,
    STAGE_RIGHT,
    STAT_LEFT,
    STAT_RIGHT,
    SUITE_PAIRS,
)
from pokax.accelerator.matchup import Item, compile_matchup, compile_pool, reference_team, sample_pool
from pokax.accelerator.queue import play_queue, replay_schedule
from pokax.common.constants import Phase, default_teams_dir
from pokax.rl import BattleNetConfig, DoubleBufferedVecRunner, build_dex_tables, init_rnad_state, load_team_dir
from pokax.rl.staging import pack_frame, unpack_frame
from pokax.singles_63.constants import CANONICAL_60_INDICES
from pokax.singles_63.observation import alloc_batch_obs_buffers
from scripts import benchmark_device_battles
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


@pytest.mark.parametrize(("left", "right"), [(LEFT, RIGHT), (PIVOT_LEFT, PIVOT_RIGHT)])
def test_queue_preserves_game_ids_and_partial_tail(left, right):
    assert verify(7, first=19, left=left, right=right) > 7
    match = compile_matchup(left, right)
    seeds = battle.prepare_seeds(19, 37)
    ref = battle.play(match, seeds)
    assert (np.asarray(ref.phase) == Phase.TERMINAL).all()
    assert not np.asarray(ref.invalid).any()
    for refill in (False, True):
        result = play_queue(match, seeds, lanes=7, refill=refill)
        for name in ("winner", "steps", "invalid"):
            np.testing.assert_array_equal(getattr(result, name), getattr(ref, name))
        assert int(result.rounds) * 7 >= int(ref.steps.sum()) - 37


def test_mixed_queue_preserves_arbitrary_schedule_and_rng():
    assert verify(11, first=29, mixed=True) > 11
    ids = np.array([2, 0, 2, 3, 0, 3, 1, 1, 3, 1, 2, 0], np.int32)
    seeds = battle.prepare_seeds(79, len(ids))
    pool = compile_pool(MIXED_PAIRS, ids)
    ref = jax.device_get(battle.play(pool, seeds))
    assert not ref.invalid.any()
    # Compare every terminal field with independently compiled single-pair games.
    for i, pair in enumerate(MIXED_PAIRS):
        subset = ids == i
        actual = jax.device_get(battle.play(compile_matchup(*pair), seeds[subset]))
        for expected, field in zip(jax.tree.leaves(ref), jax.tree.leaves(actual), strict=True):
            np.testing.assert_array_equal(expected[subset], field)
    for lanes, refill in ((1, True), (5, True), (5, False), (len(ids), True)):
        output = play_queue(pool, seeds, lanes=lanes, refill=refill)
        assert replay_schedule(ref.steps, lanes=lanes, refill=refill) == output.rounds
        for field in ("winner", "steps", "invalid"):
            np.testing.assert_array_equal(getattr(output, field), getattr(ref, field))
    with pytest.raises(ValueError, match="one matchup ID"):
        play_queue(pool, seeds[:-1], lanes=5)


@pytest.mark.parametrize("queue_only", [False, True])
def test_suite_benchmark(monkeypatch, tmp_path, queue_only):
    # Setting the target opts in to the same end-to-end test on a real Vulkan device.
    path = tmp_path / "suite.json"
    argv = ["benchmark", "--suite", "--verify", "28", "--games", "57", "--lanes", "11"]
    argv.extend(["--repeats", "1", "--out", str(path)])
    if queue_only:
        argv.append("--queue-only")
    target = os.environ.get("POKAX_VULKAN_TARGET")
    if target:
        argv.extend(["--vulkan-target", target])
    monkeypatch.setattr(sys, "argv", argv)
    benchmark_device_battles.main()
    report = json.loads(path.read_text())
    assert report["backend"] == ("iree-vulkan" if target else jax.default_backend())
    assert report["matchups"] == len(SUITE_PAIRS) == 14
    assert ("resident" in report) != queue_only
    assert report["verified_steps"] > report["verified"] == 28
    assert report["compaction_rounds"] == report["refill"]["rounds_after_preview"]
    assert report["compaction_replay_ms"] > 0
    assert report["wins_p1"] + report["wins_p2"] == 57


def test_device_tables_are_only_available_at_preview():
    env = pokax.make("champions_singles_regmd")
    env.reset(reference_team(STAGE_LEFT), reference_team(STAGE_RIGHT), seed=37)
    neutral = env.engine._device_tables(False)
    staged = env.engine._device_tables(True)
    np.testing.assert_array_equal(neutral["damage"], np.reshape(staged["damage"], (-1, 13))[:, 6])
    env.engine.step_indices(0, 0)
    with pytest.raises(ValueError, match="team preview"):
        env.engine._device_tables(True)


@pytest.mark.parametrize("bad", [[], [-1], [4], [1.2], [[0, 1]]])
def test_reject_invalid_matchup_schedule(bad):
    with pytest.raises(ValueError, match="matchup"):
        compile_pool(MIXED_PAIRS, np.asarray(bad))


def test_consumable_thresholds_and_survival():
    # Full HP, a chipped target, lethal damage, half HP, and a miss.
    before = np.array([101, 100, 101, 101, 101, 101, 50], np.int32)
    damage = np.array([130, 100, 101, 51, 50, 51, 0], np.int32)
    sash, sitrus, oran = Item.FOCUS_SASH, Item.SITRUS_BERRY, Item.ORAN_BERRY
    held = np.array([sash, sash, sitrus, sitrus, sitrus, oran, oran], np.int32)
    hp, items, dealt = jax.jit(battle._after_damage)(before, damage, 101, held)
    np.testing.assert_array_equal(dealt, [100, 100, 101, 51, 50, 51, 0])
    np.testing.assert_array_equal(hp, [1, 0, 0, 75, 51, 60, 50])
    np.testing.assert_array_equal(items, [0, sash, sitrus, 0, sitrus, 0, oran])
    hp, _, _ = battle._after_damage(hp, 30, 101, items)
    assert hp[0] == 0 and hp[3] == 45 and hp[5] == 30


def test_item_state_survives_pivots_and_resets_on_refill():
    assert verify(15, first=37, left=ITEM_LEFT, right=ITEM_RIGHT) > 15
    ids = np.arange(67) % 2
    seeds = battle.prepare_seeds(9, len(ids))
    pool = compile_pool([(LEFT, RIGHT), (ITEM_LEFT, ITEM_RIGHT)], ids)
    final = jax.device_get(battle.play(pool, seeds))
    assert not final.invalid.any() and not final.items[ids == 0].any()
    consumed = np.where(final.items[ids == 1] == 0, pool.tables.items[1], 0)
    assert set(np.unique(consumed)) == {Item.NONE, Item.FOCUS_SASH, Item.SITRUS_BERRY, Item.ORAN_BERRY}
    result = play_queue(pool, seeds, lanes=5)
    for field in ("winner", "steps", "invalid"):
        np.testing.assert_array_equal(getattr(result, field), getattr(final, field))


def test_unsupported_item_interactions_are_rejected():
    with pytest.raises(ValueError, match="Unnerve"):
        compile_matchup(ITEM_LEFT, RIGHT)
    with pytest.raises(ValueError, match="unburden"):
        compile_matchup((*LEFT[:-1], LEFT[-1]._replace(item="focussash")), RIGHT)
    with pytest.raises(ValueError, match="duplicate"):
        compile_matchup((ITEM_LEFT[0], LEFT[1]._replace(item="focussash"), *LEFT[2:]), ITEM_RIGHT)
    with pytest.raises(ValueError, match="lifeorb"):
        compile_matchup((LEFT[0]._replace(item="lifeorb"), *LEFT[1:]), RIGHT)


def test_held_item_mixed_queue_matches_independent_games():
    assert verify(21, first=47, left=HELD_LEFT, right=HELD_RIGHT) > 21
    pairs = [(LEFT, RIGHT), (HELD_LEFT, HELD_RIGHT), (ITEM_LEFT, ITEM_RIGHT), (STAT_LEFT, STAT_RIGHT)]
    ids = np.arange(60) % len(pairs)
    seeds = battle.prepare_seeds(107, len(ids))
    results = play_queue(compile_pool(pairs, ids), seeds, lanes=7)
    assert not results.invalid.any()
    for index, pair in enumerate(pairs):
        chosen = ids == index
        direct = battle.play(compile_matchup(*pair), seeds[chosen])
        np.testing.assert_array_equal(results.winner[chosen], direct.winner)
        np.testing.assert_array_equal(results.steps[chosen], direct.steps)


def test_ability_queue_and_contact_stacking():
    assert verify(23, first=51, left=ABILITY_LEFT, right=ABILITY_RIGHT) > 23
    match = compile_matchup(ABILITY_LEFT, ABILITY_RIGHT)
    start, _ = battle.initial(match, battle.prepare_seeds(0, 1))
    start = start._replace(party=jax.numpy.array([[[3, 1, 2], [4, 3, 2]]], dtype=np.int32))
    # Garchomp's Earthquake fails against Flygon. U-turn into Rough Skin
    # and Rocky Helmet pays two independently rounded damage amounts.
    end = battle.step(match, start, np.array([[2, 0]], np.int32))
    maximum = match.hp[1, 4]
    assert end.pivot_side[0] == 1 and not end.invalid[0]
    assert end.hp[0, 1, 4] == maximum - maximum // 8 - maximum // 6
    assert match.contact_damage[1, 4, 1, 3] == 0
    switched = start._replace(party=jax.numpy.array([[[3, 1, 2], [3, 4, 2]]], dtype=np.int32))
    immune = battle.step(match, switched, np.array([[2, 12]], np.int32))
    np.testing.assert_array_equal(immune.battle_rng, start.battle_rng)
    assert immune.hp[0, 1, 4] == maximum and immune.pp[0, 0, 3, 2] == start.pp[0, 0, 3, 2] - 1

    # The same contact effect must also work in a batch with no item state.
    bare = compile_matchup(
        tuple(m._replace(item="") for m in ABILITY_LEFT), tuple(m._replace(item="") for m in ABILITY_RIGHT)
    )
    solo = battle.step(bare, start._replace(items=None), np.array([[2, 0]], np.int32))
    assert solo.items is None and solo.hp[0, 1, 4] == maximum - maximum // 8


def test_multiscale_uses_current_hp_and_preserves_draws():
    match = compile_matchup(ABILITY_LEFT, ABILITY_RIGHT)
    start, _ = battle.initial(match, battle.prepare_seeds(0, 1))
    start = start._replace(party=jax.numpy.array([[[1, 0, 4], [3, 2, 0]]], dtype=np.int32))
    # Dragonite switches into Surf at full HP, then in a separate replay at -1 HP.
    actions = np.array([[1, 10]], np.int32)
    full = battle.step(match, start, actions)
    chipped = battle.step(match, start._replace(hp=start.hp.at[0, 1, 2].add(-1)), actions)
    maximum = match.hp[1, 2]
    loss = maximum - 1 - chipped.hp[0, 1, 2]
    assert loss > 1 and maximum - full.hp[0, 1, 2] == loss // 2
    np.testing.assert_array_equal(full.battle_rng, chipped.battle_rng)


def test_stage_replay_and_mixed_queue_reset():
    # Includes seed 37, where Incineroar enters before the opposing switch.
    assert verify(25, first=31, left=STAGE_LEFT, right=STAGE_RIGHT) > 25
    pairs = [(LEFT, RIGHT), (STAGE_LEFT, STAGE_RIGHT)]
    ids = np.arange(50) % 2
    seeds = battle.prepare_seeds(130, len(ids))
    result = play_queue(compile_pool(pairs, ids), seeds, lanes=7)
    assert not result.invalid.any()
    for index, pair in enumerate(pairs):
        direct = battle.play(compile_matchup(*pair), seeds[ids == index])
        np.testing.assert_array_equal(result.winner[ids == index], direct.winner)
        np.testing.assert_array_equal(result.steps[ids == index], direct.steps)


def test_swords_dance_caps_without_rng_and_intimidate_respects_switch_order():
    match = compile_matchup(STAGE_LEFT, STAGE_RIGHT)
    start, _ = battle.initial(match, battle.prepare_seeds(0, 1))
    start = start._replace(
        party=jax.numpy.array([[[4, 5, 1], [1, 0, 5]]], dtype=np.int32),
        boosts=jax.numpy.zeros_like(start.boosts),
    )

    def step(state, a, b):
        result = battle.step(match, state, np.array([[a, b]], np.int32))
        assert not result.invalid[0]
        return result

    # Scizor and Lucario use Swords Dance, including a fourth use at the cap.
    state = start
    for stage in (2, 4, 6, 6):
        state = step(state, 3, 2)
        np.testing.assert_array_equal(state.boosts[0], [[stage, 0], [stage, 0]])
    np.testing.assert_array_equal(state.battle_rng, start.battle_rng)
    assert state.pp[0, 0, 4, 3] == start.pp[0, 0, 4, 3] - 4
    # Staraptor replaces Scizor. Lucario's Inner Focus blocks Intimidate.
    state = step(state, 13, 2)
    np.testing.assert_array_equal(state.boosts[0], [[0, 0], [6, 0]])
    # Faster Staraptor leaves first. Incoming Empoleon sees Intimidate and
    # gets a Competitive boost. Switching it out clears both stages.
    state = step(state, 9, 13)
    np.testing.assert_array_equal(state.boosts[0], [[-1, 2], [0, 0]])
    state = step(state, 12, 3)
    np.testing.assert_array_equal(state.boosts[0], [[0, 0], [2, 0]])
    # Faster Lucario leaves first. Its replacement's Intimidate hits the
    # outgoing Scizor and cannot affect the incoming Empoleon.
    reverse = step(start, 9, 13)
    np.testing.assert_array_equal(reverse.boosts, start.boosts)


def test_intimidate_on_pivot_changes_suspended_attack_before_damage():
    match = compile_matchup(STAGE_LEFT, STAGE_RIGHT)
    state, _ = battle.initial(match, battle.prepare_seeds(0, 1))
    state = state._replace(
        party=jax.numpy.array([[[4, 1, 3], [0, 5, 1]]], dtype=np.int32),
        boosts=jax.numpy.zeros_like(state.boosts),
    )
    pending = battle.step(match, state, np.array([[2, 0]], np.int32))
    assert pending.pivot_side[0] == 1 and pending.pending[0, 0] == 2
    actions = np.array([[15, 13]], np.int32)
    dropped = battle.step(match, pending, actions)
    neutral = battle.step(match._replace(entry_boosts=np.zeros_like(match.entry_boosts)), pending, actions)
    assert dropped.boosts[0, 0, 0] == -1 and dropped.hp[0, 1, 5] > neutral.hp[0, 1, 5]
    np.testing.assert_array_equal(dropped.battle_rng, neutral.battle_rng)


def test_critical_hit_ignores_only_negative_attack_stages():
    # Night Slash into a switching Dragonite. Seed 12 is ordinary, 13 is critical.
    match = compile_matchup(STAGE_LEFT, STAGE_RIGHT)
    state, _ = battle.initial(match, battle.prepare_seeds(12, 2))
    party = jax.numpy.array([[[4, 3, 1], [0, 5, 2]]] * 2, dtype=np.int32)
    actions = np.array([[2, 10]] * 2, np.int32)

    def remaining(stage):
        boosts = jax.numpy.zeros_like(state.boosts).at[:, 0, 0].set(stage)
        result = battle.step(match, state._replace(party=party, boosts=boosts), actions)
        assert not result.invalid.any()
        return result.hp[:, 1, 2]

    lowered, neutral, raised = (remaining(stage) for stage in (-6, 0, 2))
    assert lowered[0] > neutral[0] > raised[0]
    assert lowered[1] == neutral[1] > raised[1]


def test_stat_builds_scale_damage_and_speed_without_changing_the_kernel():
    assert verify(17, first=62, left=STAT_LEFT, right=STAT_RIGHT) > 17
    trained = compile_matchup(STAT_LEFT, STAT_RIGHT)
    neutral = compile_matchup(HELD_LEFT, HELD_RIGHT)
    assert trained.hp[0, 0] == 155 and trained.speed[0, 0] == 167
    # Timid Charizard loses attack. Modest Blastoise gains special attack.
    assert trained.base[0, 0, 0, 1] < neutral.base[0, 0, 0, 1]
    assert trained.base[0, 1, 1, 1] > neutral.base[0, 1, 1, 1]
    assert trained.leftovers[1, 3] == trained.hp[1, 3] // 16
    assert trained.contact_damage[0, 4, 0, 4] == trained.hp[0, 4] // 6
    assert trained.contact_damage[0, 4, 0, 0] == 0
    assert jax.tree.structure(trained) == jax.tree.structure(neutral)


@pytest.mark.parametrize("sp", [(1,), (33, 0, 0, 0, 0, 0), (32, 32, 3, 0, 0, 0), (1.5, 0, 0, 0, 0, 0), (0, 0, -1, 0, 0, 0)])
def test_invalid_stat_spreads_are_rejected(sp):
    with pytest.raises(ValueError, match="stat points"):
        compile_matchup((LEFT[0]._replace(sp=sp), *LEFT[1:]), RIGHT)


def test_unknown_nature_rejected_and_invested_speed_ties_replayed():
    with pytest.raises(ValueError, match="nature"):
        compile_matchup((LEFT[0]._replace(nature="unknown"), *LEFT[1:]), RIGHT)
    tie = STAT_LEFT[0]._replace(nature="modest", sp=(0, 0, 0, 0, 0, 17))
    left = (tie, *STAT_LEFT[1:])
    assert compile_matchup(left, STAT_RIGHT).tie_buckets is not None
    assert verify(12, left=left, right=STAT_RIGHT) > 12


def test_independent_team_sampling_and_refill():
    pool = sample_pool([LEFT, RIGHT], 24, seed=123)
    seats = np.random.default_rng(123).integers(2, size=(24, 2))
    assert len(set(pool.ids)) == 4
    np.testing.assert_array_equal(pool.ids, seats[:, 0] * 2 + seats[:, 1])
    seeds = battle.prepare_seeds(23, 24)
    result = play_queue(pool, seeds, lanes=5)
    direct = battle.play(pool, seeds)
    assert not result.invalid.any()
    for field in ("winner", "steps"):
        np.testing.assert_array_equal(getattr(result, field), getattr(direct, field))


def test_mirror_speed_ties_across_pivots_and_boosts():
    assert verify(32, left=STAGE_LEFT, right=STAGE_LEFT) > 32


def test_random_gender_and_struggle_after_exhausting_pp():
    team = tuple(m._replace(moves=("swordsdance",), gender="") for m in
                 (LEFT[0], LEFT[3], LEFT[4], LEFT[5], RIGHT[1], RIGHT[2]))
    match = compile_matchup(team, team)
    state, preview = battle.initial(match, battle.prepare_seeds(43, 1))
    env = pokax.make("champions_singles_regmd")
    env.reset(reference_team(team), reference_team(team), seed=43)
    teams = env.drain_pkai_events()[1]["teams"]
    expected = [[int(mon["gender"] == "F") for mon in side] for side in teams]
    np.testing.assert_array_equal(state.genders[0], expected)
    env.step(tuple(map(int, preview[0])))
    for _ in range(20):
        env.step((0, 0))
        state = battle.step(match, state, np.array([[0, 0]], np.int32))
    assert battle.legal_mask(state)[0, :, 14].all()
    env.step((14, 14))
    state = battle.step(match, state, np.array([[14, 14]], np.int32))
    assert not state.invalid[0]
    for i, side in enumerate(env.state_projection()["sides"]):
        np.testing.assert_array_equal(state.hp[0, i], [mon["hp"] for mon in side["pokemon"]])
        assert not state.pp[0, i, state.party[0, i, 0]].any()
    assert [int(a) | (int(b) << 32) for a,b in state.battle_rng[0]] == list(env.engine._xoshiro_state)


def test_leftovers_runs_after_final_pivot_and_before_ko_replacement():
    match = compile_matchup(HELD_LEFT, HELD_RIGHT)
    start, _ = battle.initial(match, battle.prepare_seeds(0, 1))
    start = start._replace(
        party=jax.numpy.array([[[4, 5, 1], [0, 3, 1]]], dtype=np.int32),
        hp=start.hp.at[0, 0, 5].set(40),
    )
    # Volt Switch, then U-turn on the incoming Excadrill, then Sceptile enters.
    first = battle.step(match, start, np.array([[0, 0]], np.int32))
    second = battle.step(match, first, np.array([[15, 11]], np.int32))
    assert first.pivot_side[0] == 1 and second.pivot_side[0] == 0
    assert second.hp[0, 0, 5] == 40
    end = battle.step(match, second, np.array([[13, 15]], np.int32))
    assert end.turn[0] == 2 and not end.invalid[0]
    assert end.hp[0, 0, 5] == 40 + match.hp[0, 5] // 16
    assert end.hp[0, 1, 3] == second.hp[0, 1, 3] + match.hp[1, 3] // 16

    # Quick Attack KOs Excadrill. Heal before replacing it and never revive it.
    ko = battle.step(match, end._replace(hp=end.hp.at[0, 1, 3].set(1)), np.array([[2, 0]], np.int32))
    assert ko.phase[0] == Phase.FORCE_SWITCH and ko.hp[0, 1, 3] == 0
    assert ko.hp[0, 0, 5] == end.hp[0, 0, 5] + match.hp[0, 5] // 16
    replaced = battle.step(match, ko, np.array([[15, 9]], np.int32))
    assert replaced.turn[0] == 3 and not replaced.invalid[0]
    np.testing.assert_array_equal(replaced.hp, ko.hp)


def test_helmet_precedes_shell_bell_and_can_cancel_pivot():
    match = compile_matchup(HELD_LEFT, HELD_RIGHT)
    start, _ = battle.initial(match, battle.prepare_seeds(0, 1))
    start = start._replace(party=jax.numpy.array([[[4, 5, 1], [0, 4, 1]]], dtype=np.int32))
    # Goodra switches into U-turn. Only 9 HP of damage can count for Shell Bell.
    actions = np.array([[0, 12]], np.int32)
    before = start.hp.at[0, 1, 4].set(9)
    recoil = match.hp[0, 4] // 6
    live = battle.step(match, start._replace(hp=before), actions)
    assert live.pivot_side[0] == 0 and live.hp[0, 1, 4] == 0
    assert live.hp[0, 0, 4] == match.hp[0, 4] - recoil + 1
    both = battle.step(match, start._replace(hp=before.at[0, 0, 4].set(recoil)), actions)
    assert both.phase[0] == Phase.FORCE_SWITCH and both.pivot_side[0] == -1
    np.testing.assert_array_equal(both.hp[0, :, 4], [0, 0])
    replaced = battle.step(match, both, np.array([[13, 9]], np.int32))
    assert replaced.turn[0] == 2 and not replaced.invalid[0]

    # With no reserves, Bullet Punch moves before Goodra. Helmet retaliation
    # knocks Scizor out last and ends the game before Goodra can spend PP.
    final = start._replace(
        party=jax.numpy.array([[[4, 5, 1], [4, 0, 1]]], dtype=np.int32),
        hp=jax.numpy.zeros_like(before).at[0, :, 4].set(1),
    )
    double_ko = battle.step(match, final, np.array([[1, 0]], np.int32))
    assert not double_ko.invalid[0] and double_ko.phase[0] == Phase.TERMINAL
    assert double_ko.winner[0] == 0 and double_ko.pp[0, 1, 4, 0] == start.pp[0, 1, 4, 0]


def test_pivot_order_waits_for_replacement_and_resumes_once():
    match = compile_matchup(PIVOT_LEFT, PIVOT_RIGHT)
    start, _ = battle.initial(match, battle.prepare_seeds(0, 1))
    start = start._replace(party=jax.numpy.array([[[4, 1, 3], [0, 1, 3]]], dtype=np.int32))

    def step(state, a, b):
        result = battle.step(match, state, np.array([[a, b]], np.int32))
        assert not result.invalid[0]
        return result

    # Volt Switch goes first. Scizor waits to use U-turn on the incoming Lucario.
    first = step(start, 0, 0)
    assert first.pivot_side[0] == 1
    np.testing.assert_array_equal(first.pending[0], [0, -1])
    assert first.pp[0, 0, 4, 0] == start.pp[0, 0, 4, 0]
    assert first.pp[0, 1, 0, 0] == start.pp[0, 1, 0, 0] - 1
    second = step(first, 15, 9)
    assert second.pivot_side[0] == 0 and second.turn[0] == 1
    np.testing.assert_array_equal(second.pending[0], [-1, -1])
    assert second.hp[0, 1, 1] < start.hp[0, 1, 1]
    assert second.pp[0, 0, 4, 0] == start.pp[0, 0, 4, 0] - 1
    end = step(second, 9, 15)
    assert end.phase[0] == Phase.TURN and end.turn[0] == 2
    np.testing.assert_array_equal(end.pp, second.pp)

    # A KO removes the pending attack. The attacker replaces before the KO victim.
    ko = step(start._replace(hp=start.hp.at[0, 0, 4].set(1)), 0, 0)
    assert ko.pivot_side[0] == 1
    np.testing.assert_array_equal(ko.pending[0], [-1, -1])
    forced = step(ko, 15, 9)
    assert forced.phase[0] == Phase.FORCE_SWITCH and forced.pivot_side[0] == -1
    assert forced.hp[0, 1, 1] == start.hp[0, 1, 1]
    assert step(forced, 9, 15).turn[0] == 2

    # Immunity or an empty bench suppresses the replacement request.
    ground = start._replace(party=start.party.at[0, 0].set(np.array([3, 1, 4], np.int32)))
    immune = step(ground, 0, 0)
    assert immune.hp[0, 0, 3] == start.hp[0, 0, 3]
    assert immune.pivot_side[0] == -1 and immune.turn[0] == 2
    alone = step(start._replace(hp=start.hp.at[0, 1, 1].set(0).at[0, 1, 3].set(0)), 1, 0)
    assert alone.pivot_side[0] == -1 and alone.turn[0] == 2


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
    net = BattleNetConfig(d_model=32, num_layers=1, critic_d_model=32, critic_num_layers=1, ordered_preview=buffers == 2)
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


def test_guard_blocks_pivot_spends_pp_and_expires():
    lucario = STAGE_RIGHT[1]._replace(moves=("detect", "protect", "swordsdance", "bulletpunch"))
    right = (STAGE_RIGHT[0], lucario, *STAGE_RIGHT[2:])
    match = compile_matchup(STAGE_LEFT, right)
    state, _ = battle.initial(match, battle.prepare_seeds(55, 1))
    state = state._replace(
        party=jax.numpy.array([[[4, 0, 1], [1, 0, 2]]], dtype=np.int32),
        boosts=jax.numpy.zeros_like(state.boosts),
    )
    # Scizor uses U-turn into Detect. The guard consumes PP on both sides and prevents the pivot.
    guarded = battle.step(match, state, np.array([[0, 0]], np.int32))
    np.testing.assert_array_equal(guarded.hp, state.hp)
    assert guarded.phase[0] == Phase.TURN and guarded.pivot_side[0] == -1
    assert guarded.pp[0, 0, 4, 0] == state.pp[0, 0, 4, 0] - 1
    assert guarded.pp[0, 1, 1, 0] == state.pp[0, 1, 1, 0] - 1
    np.testing.assert_array_equal(guarded.guard_chain, [[0, 1]])
    # Protect has no opposing move left if Scizor switches.
    failed = battle.step(match, guarded, np.array([[8, 1]], np.int32))
    np.testing.assert_array_equal(failed.guard_chain, [[0, 0]])
    np.testing.assert_array_equal(failed.battle_rng, guarded.battle_rng)
    pivot = battle.step(match, guarded, np.array([[0, 2]], np.int32))
    assert pivot.phase[0] == Phase.FORCE_SWITCH and pivot.pivot_side[0] == 0
    np.testing.assert_array_equal(pivot.guard_chain, [[0, 0]])


def test_protect_detect_shared_chain_matches_rust():
    team = tuple(m._replace(moves=(*m.moves[:2], "detect" if m.species == "lucario" else m.moves[3], "protect"))
                 for m in STAGE_RIGHT)
    assert verify(32, first=11, left=team, right=team) > 32
