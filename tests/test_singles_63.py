"""End-to-end test suite for pokax 6-choose-3 Singles, PkAI protocol, Team Preview QRE,
JAX batched VecEnv, and pinned Pokémon Showdown integration."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pokax._core import Tracker

import pokax
from pokax.arena import Arena, SplitActor
from pokax.common.constants import ObsFeatureMask, Phase, ViewerIdx
from pokax.common.ps_bridge import ShowdownRefClient, run_pkai_match_on_showdown
from pokax.pkai import (
    PKAI_VERSION,
    ActionCandidate,
    ReplayLoader,
    ShowdownAdapter,
    action_joint,
    action_move,
    action_switch,
    pkai_action_to_showdown,
    read_pkai_jsonl,
    validate_viewer_isolation,
    write_pkai_jsonl,
)
from pokax.singles_63 import (
    BattleAction,
    decode_battle_action,
    decode_preview_index,
    encode_battle_action,
    encode_preview_order,
    expected_best_response,
    solve_zero_sum_nash,
    solve_zero_sum_qre,
)
from pokax.singles_63.action import preview_index_to_pkai
from pokax.singles_63.constants import CANONICAL_60_MASK, MON_FEAT_DIM, PREVIEW_ACTION_DIM
from pokax.singles_63.observation import decode_single_obs, extract_preview_obs
from pokax.singles_63.players import (
    MaxDamageBattleActor,
    RandomBattleActor,
    RandomPreviewActor,
)
from tests.fixtures import (
    TEAM_ABILITIES_1,
    TEAM_ABILITIES_2,
    TEAM_ABILITIES_3,
    TEAM_ABILITIES_4,
    TEAM_ABILITIES_5,
    TEAM_ABILITIES_6,
    TEAM_ABILITIES_7,
    TEAM_ABILITIES_8,
    TEAM_ITEMS_1,
    TEAM_ITEMS_2,
    TEAM_ITEMS_3,
    TEAM_ITEMS_4,
    TEAM_MOVES_1,
    TEAM_MOVES_2,
    TEAM_MOVES_3,
    TEAM_MOVES_4,
    TEAM_MOVES_5,
    TEAM_MOVES_6,
    TEAM_MOVES_7,
    TEAM_MOVES_8,
    TEAM_PARITY_1,
    TEAM_PARITY_2,
    TEAM_PIVOT_1,
    TEAM_PIVOT_2,
    TEAM_REGMD_A,
    TEAM_REGMD_B,
)


def test_factory_and_presets() -> None:
    assert "champions_singles_regmd" in pokax.available_envs()
    assert "champions_singles_regmd_ots" in pokax.available_envs()

    env_cts = pokax.make("champions_singles_regmd")
    env_ots = pokax.make("champions_singles_regmd_ots")
    assert not env_cts.ruleset_config.open_team_sheets
    assert env_ots.ruleset_config.open_team_sheets
    assert env_cts.num_players == 2
    assert env_cts.num_preview_actions == 120
    assert env_cts.num_battle_actions == 16
    assert env_cts.dex.num_species >= 400
    assert env_cts.dex.num_moves >= 500


def test_action_codecs_roundtrip() -> None:
    assert int(CANONICAL_60_MASK.sum()) == 60
    for idx in range(PREVIEW_ACTION_DIM):
        order = decode_preview_index(idx)
        assert len(set(order)) == 3
        assert encode_preview_order(order) == idx

    for idx in range(16):
        pkai_act = decode_battle_action(idx)
        assert encode_battle_action(pkai_act) == idx
    assert BattleAction.NOOP == 15


def test_cts_zero_information_leakage_and_privileged_obs() -> None:
    env = pokax.make("champions_singles_regmd")
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=42, record_log=True)

    # Check PkAI event streams for p1 and p2 have ZERO CTS leaks
    p1_events = env.drain_pkai_events(int(ViewerIdx.P1))
    p2_events = env.drain_pkai_events(int(ViewerIdx.P2))
    assert validate_viewer_isolation(p1_events, "p1") == []
    assert validate_viewer_isolation(p2_events, "p2") == []

    # Public observe() MUST hide opponent unrevealed items, abilities, and moves
    obs0 = env.observe(0)
    priv0 = env.observe_privileged(0)
    # pokemon_ids shape (2, 6, 4): [species_id, ability_id, item_id, last_move_id]
    assert np.all(obs0["pokemon_ids"][1, :, 1] == 0), "CTS leaked opp ability_ids!"
    assert np.all(obs0["pokemon_ids"][1, :, 2] == 0), "CTS leaked opp item_ids!"
    assert np.all(obs0["move_ids"][1] == 0), "CTS leaked opp move_ids!"
    # Privileged observe_privileged() MUST reveal opponent full sets for centralized critics
    assert np.all(priv0["pokemon_ids"][1, :, 1] > 0)
    assert np.all(priv0["pokemon_ids"][1, :, 2] > 0)
    assert np.any(priv0["move_ids"][1] > 0)

    # Preview obs slice for Team Preview head / analysis
    prev_obs = extract_preview_obs(obs0)
    assert prev_obs["pokemon_entities"].shape == (2, 6, MON_FEAT_DIM)
    assert prev_obs["preview_mask"].shape == (120,)
    assert int(prev_obs["preview_mask"].sum()) == 120


def test_arena_split_actor_and_pkai_zst_replay_equivalence(tmp_path: Path) -> None:
    env = pokax.make("champions_singles_regmd")
    arena = Arena(env)
    actor_smart = SplitActor(RandomPreviewActor(), MaxDamageBattleActor())
    actor_rand = SplitActor(RandomPreviewActor(), RandomBattleActor())

    zst_path = tmp_path / "match.pkai.jsonl.zst"
    result = arena.play_match(
        (actor_smart, actor_rand),
        (TEAM_PARITY_1, TEAM_PARITY_2),
        seed=7,
        record_pkai_path=zst_path,
    )
    assert result.terminated
    assert result.turns >= 1
    assert zst_path.exists()

    # Reload compressed replay and verify events round-trip cleanly
    reloaded = list(read_pkai_jsonl(zst_path))
    assert reloaded[0]["type"] == "start_battle"
    assert reloaded[-2]["type"] == "end_battle" or reloaded[-1]["type"] == "end_battle"

    # Also test plain JSONL writer/reader and Tracker equivalence against P1 stream
    env2 = pokax.make("champions_singles_regmd")
    env2.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=11)
    p1_stream = env2.drain_pkai_events(int(ViewerIdx.P1))
    env2.step((0, 0))
    p1_stream.extend(env2.drain_pkai_events(int(ViewerIdx.P1)))
    env2.step((0, 0))
    p1_stream.extend(env2.drain_pkai_events(int(ViewerIdx.P1)))
    assert validate_viewer_isolation(p1_stream, "p1") == []

    jsonl_path = tmp_path / "p1_stream.pkai.jsonl"
    write_pkai_jsonl(jsonl_path, p1_stream)
    tracker = Tracker(env2.dex, 0)
    for ev in read_pkai_jsonl(jsonl_path):
        tracker.update(json.dumps(ev))

    obs_engine = env2.observe(0)
    obs_tracker = decode_single_obs(tracker.observe_raw())
    for key in ("global", "pokemon_entities", "pokemon_ids", "move_entities", "move_ids", "move_physics", "battle_mask"):
        np.testing.assert_allclose(obs_engine[key], obs_tracker[key], atol=1e-6)


def test_vec_env_rayon_and_jax_jit_interop() -> None:
    vec = pokax.make(
        "champions_singles_regmd",
        num_envs=16,
        team_pool=[TEAM_PARITY_1, TEAM_PARITY_2],
        seed=123,
    )
    obs = vec.observe(as_jax=True)
    assert isinstance(obs["pokemon_entities"], jax.Array)
    assert obs["pokemon_entities"].shape == (16, 2, 2, 6, MON_FEAT_DIM)
    assert obs["move_physics"].shape == (16, 2, 4, 12)
    assert obs["preview_mask"].shape == (16, 2, 120)
    assert obs["battle_mask"].shape == (16, 2, 16)

    @jax.jit
    def select_first_legal(preview_mask: jax.Array, battle_mask: jax.Array, phase: jax.Array) -> jax.Array:
        p_act = jnp.argmax(preview_mask.astype(jnp.int32), axis=-1)
        b_act = jnp.argmax(battle_mask.astype(jnp.int32), axis=-1)
        return jnp.where(phase[:, None] == 0, p_act, b_act)

    # Run 30 batched steps through JAX JIT policy + Rayon Rust VecEngine
    for _ in range(30):
        acts = np.asarray(select_first_legal(obs["preview_mask"], obs["battle_mask"], obs["phase"]))
        obs = vec.step(acts, as_jax=True)
    assert obs["global"].shape == (16, 2, 44)


def test_random_rollouts_are_reproducible_and_isolated() -> None:
    vec = pokax.make(
        "champions_singles_regmd", num_envs=4, team_pool=[TEAM_PARITY_1, TEAM_PARITY_2], seed=17
    )
    before = {name: arr.copy() for name, arr in vec.observe().items()}
    whole = vec.simulate_random(257, seed=7)
    left = vec.simulate_random(101, seed=7)
    right = vec.simulate_random(156, seed=7, first_game_id=101)
    assert whole == {key: left[key] + right[key] for key in whole}
    assert whole["p1_wins"] + whole["p2_wins"] + whole["draws"] == whole["games"] == 257
    assert whole["steps"] > whole["turns"] > 0
    assert vec.simulate_random(0) == dict.fromkeys(whole, 0)
    with pytest.raises(ValueError, match="game ID overflow"):
        vec.simulate_random(2, first_game_id=2**64 - 1)
    for name, arr in vec.observe().items():
        np.testing.assert_array_equal(arr, before[name])


def test_vec_env_zero_copy_observe_into_and_aliasing_safety() -> None:
    vec_a = pokax.make(
        "champions_singles_regmd",
        num_envs=8,
        team_pool=[TEAM_PARITY_1, TEAM_PARITY_2],
        seed=321,
        reuse_buffers=False,
    )
    vec_b = pokax.make(
        "champions_singles_regmd",
        num_envs=8,
        team_pool=[TEAM_PARITY_1, TEAM_PARITY_2],
        seed=321,
        reuse_buffers=True,
    )

    # 1. Non-aliasing guarantee when reuse_buffers=False vs in-place reuse when reuse_buffers=True
    obs_a0 = vec_a.observe()
    snap_a0 = obs_a0["global"].copy()
    obs_b0 = vec_b.observe()
    obs_jax0 = vec_b.observe(as_jax=True)
    snap_jax0 = np.asarray(obs_jax0["global"]).copy()

    acts0 = np.zeros((8, 2), dtype=np.int64)
    obs_a1 = vec_a.step(acts0)
    obs_b1 = vec_b.step(acts0)
    assert obs_a1["global"] is not obs_a0["global"]
    np.testing.assert_array_equal(obs_a0["global"], snap_a0)
    assert obs_b1["global"] is obs_b0["global"]
    for k in obs_a1:
        np.testing.assert_array_equal(obs_a1[k], obs_b1[k], err_msg=f"step1 key={k}")
    # JAX arrays must remain immutable even when internal staging buffer is reused
    np.testing.assert_array_equal(np.asarray(obs_jax0["global"]), snap_jax0)

    # 2. Direct zero-copy write into slices of a pre-allocated (T, B, ...) rollout buffer
    horizon = 4
    specs_buf = vec_a.alloc_obs_buffers()
    rollout = {k: np.empty((horizon, *v.shape), dtype=v.dtype) for k, v in specs_buf.items()}
    for t in range(horizon):
        p_act = np.argmax(obs_a1["preview_mask"], axis=-1)
        b_act = np.argmax(obs_a1["battle_mask"], axis=-1)
        acts = np.where(obs_a1["phase"][:, None] == 0, p_act, b_act).astype(np.int64)
        step_slice = {k: v[t] for k, v in rollout.items()}
        vec_a.step_into(acts, step_slice)
        obs_b1 = vec_b.step(acts)
        obs_a1 = step_slice
        for k in obs_b1:
            np.testing.assert_array_equal(rollout[k][t], obs_b1[k], err_msg=f"t={t} key={k}")

    # 3. Auto-reset MUST surface terminated=True on the exact terminal transition step while
    #    simultaneously resetting the env to TeamPreview (phase == 0) with non-zero zero-sum rewards.
    saw_autoreset_terminal = False
    for _ in range(120):
        p_act = np.argmax(obs_b1["preview_mask"], axis=-1)
        b_act = np.argmax(obs_b1["battle_mask"], axis=-1)
        acts = np.where(obs_b1["phase"][:, None] == 0, p_act, b_act).astype(np.int64)
        obs_b1 = vec_b.step(acts)
        term_idx = np.flatnonzero(obs_b1["terminated"])
        if len(term_idx) > 0:
            saw_autoreset_terminal = True
            for i in term_idx:
                assert obs_b1["phase"][i] == int(Phase.TEAM_PREVIEW)
                assert abs(float(obs_b1["rewards"][i, 0] + obs_b1["rewards"][i, 1])) < 1e-6
            break
    assert saw_autoreset_terminal, "Expected at least one auto-reset terminal transition within 120 steps"

    # 4. Rust buffer validation: overlapping, read-only, and wrong-dtype buffers are rejected
    bad_overlap = vec_a.alloc_obs_buffers()
    bad_overlap["terminated"] = bad_overlap["needs_action"][:, 0]  # non-contiguous view
    with pytest.raises(ValueError):
        vec_a.observe_into(bad_overlap)

    bad_overlap2 = vec_a.alloc_obs_buffers()
    bad_overlap2["terminated"] = bad_overlap2["needs_action"].ravel()[:8]  # contiguous overlap!
    with pytest.raises(ValueError):
        vec_a.observe_into(bad_overlap2)

    bad_ro = vec_a.alloc_obs_buffers()
    bad_ro["global"].setflags(write=False)
    with pytest.raises(ValueError):
        vec_a.observe_into(bad_ro)

    bad_dtype = vec_a.alloc_obs_buffers()
    bad_dtype["global"] = bad_dtype["global"].astype(np.float64)
    with pytest.raises(ValueError):
        vec_a.observe_into(bad_dtype)

    # 5. Fused dual CTS+privileged encoding must match separate step_into + observe_into bit-for-bit
    #    across 60 steps (including auto-resets), and reject cross-dict buffer aliasing.
    vec_sep = pokax.make(
        "champions_singles_regmd", num_envs=8, team_pool=[TEAM_PARITY_1, TEAM_PARITY_2], seed=999
    )
    vec_fused = pokax.make(
        "champions_singles_regmd", num_envs=8, team_pool=[TEAM_PARITY_1, TEAM_PARITY_2], seed=999
    )
    cts_s, priv_s = vec_sep.alloc_obs_buffers(), vec_sep.alloc_obs_buffers()
    cts_f, priv_f = vec_fused.alloc_obs_buffers(), vec_fused.alloc_obs_buffers()
    vec_sep.observe_into(cts_s, privileged=False)
    vec_sep.observe_into(priv_s, privileged=True)
    vec_fused.observe_both_into(cts_f, priv_f)
    for k in cts_s:
        np.testing.assert_array_equal(cts_f[k], cts_s[k], err_msg=f"init cts key={k}")
        np.testing.assert_array_equal(priv_f[k], priv_s[k], err_msg=f"init priv key={k}")

    for step_i in range(60):
        p_act = np.argmax(cts_s["preview_mask"], axis=-1)
        b_act = np.argmax(cts_s["battle_mask"], axis=-1)
        acts = np.ascontiguousarray(
            np.where(cts_s["phase"][:, None] == 0, p_act, b_act), dtype=np.int64
        )
        vec_sep.step_into(acts, cts_s, privileged=False)
        vec_sep.observe_into(priv_s, privileged=True)
        vec_fused.step_and_observe_both_into(acts, cts_f, priv_f)
        for k in cts_s:
            np.testing.assert_array_equal(cts_f[k], cts_s[k], err_msg=f"step={step_i} cts key={k}")
            np.testing.assert_array_equal(priv_f[k], priv_s[k], err_msg=f"step={step_i} priv key={k}")

    bad_cross = dict(priv_f)
    bad_cross["global"] = cts_f["global"]
    with pytest.raises(ValueError):
        vec_fused.observe_both_into(cts_f, bad_cross)
    with pytest.raises(ValueError):
        vec_fused.step_and_observe_both_into(acts, cts_f, bad_cross)


def test_team_preview_zero_sum_nash_and_qre_solvers() -> None:
    # Rock-Paper-Scissors payoff matrix: unique Nash & QRE is (1/3, 1/3, 1/3), value = 0
    rps = np.array(
        [
            [0.0, -1.0, 1.0],
            [1.0, 0.0, -1.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    p_nash, q_nash, v_nash = solve_zero_sum_nash(rps, iters=600)
    np.testing.assert_allclose(p_nash, [1 / 3, 1 / 3, 1 / 3], atol=0.03)
    np.testing.assert_allclose(q_nash, [1 / 3, 1 / 3, 1 / 3], atol=0.03)
    assert abs(v_nash) < 0.03

    p_qre, q_qre, v_qre = solve_zero_sum_qre(rps, temperature=0.1, iters=200)
    np.testing.assert_allclose(p_qre, [1 / 3, 1 / 3, 1 / 3], atol=1e-4)
    np.testing.assert_allclose(q_qre, [1 / 3, 1 / 3, 1 / 3], atol=1e-4)
    assert abs(v_qre) < 1e-4

    # Strictly dominant row 0 over a 60x60 win-rate matrix
    rng = np.random.default_rng(0)
    M = rng.uniform(0.2, 0.6, size=(60, 60)).astype(np.float32)
    M[7, :] = 0.95
    pol, ev = expected_best_response(M, np.ones(60) / 60.0)
    assert int(np.argmax(pol)) == 7
    assert ev[7] == pytest.approx(0.95, abs=1e-5)


def test_pkai_actors_run_directly_inside_real_showdown() -> None:
    env = pokax.make("champions_singles_regmd")
    actor0 = SplitActor(RandomPreviewActor(), MaxDamageBattleActor())
    actor1 = SplitActor(RandomPreviewActor(), RandomBattleActor())

    with ShowdownRefClient() as client:
        # First validate our Reg M-D fixture teams with Showdown's official TeamValidator!
        for name, team in (
            ("TEAM_PARITY_1", TEAM_PARITY_1),
            ("TEAM_PARITY_2", TEAM_PARITY_2),
            ("TEAM_REGMD_A", TEAM_REGMD_A),
            ("TEAM_REGMD_B", TEAM_REGMD_B),
        ):
            v = client.call({"cmd": "validate", "format": "gen9championsbssregmd", "team": team})
            assert v["problems"] is None, f"{name} failed official Reg M-D validation: {v['problems']}"

        res = run_pkai_match_on_showdown(
            client,
            env.dex,
            (actor0, actor1),
            (TEAM_REGMD_A, TEAM_REGMD_B),
            battle_id="pytest_ps_match",
            seed=99,
        )
        assert res["ended"] is True
        assert res["winner"] in ("P1", "P2")
        assert res["turns"] >= 1


def test_rust_pkai_mortal_style_bound_checks_action_candidate_and_rayon_replay_loader(
    tmp_path: Path,
) -> None:
    env = pokax.make("champions_singles_regmd")
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=55)

    # 1. Mortal-style ActionCandidate bitmask + strict Rust reaction validation
    cand = env.engine.action_candidate(0)
    assert isinstance(cand, ActionCandidate)
    assert cand.can_act is True
    assert cand.phase == 0
    assert cand.is_legal_preview(0) is True
    cand.validate_action_json('{"type":"team_select","order":[0,1,2]}')
    with pytest.raises(ValueError):
        cand.validate_action_json('{"type":"move","slot":0,"move_slot":0}')

    # 2. Mortal-style deserialization-time bound checks inside Rust serde
    tr = Tracker(env.dex, 0)
    with pytest.raises(ValueError):
        tr.update('{"type":"faint","side":2,"slot":0,"mon_id":0}')
    with pytest.raises(ValueError):
        tr.update('{"type":"faint","side":0,"slot":0,"mon_id":6}')
    with pytest.raises(ValueError):
        tr.update('{"type":"boost","side":0,"slot":0,"mon_id":0,"stat":"atk","delta":9}')

    # 3. Direct Rust `.pkai.jsonl.zst` & `.pkai.jsonl.gz` save + Rayon parallel ReplayLoader
    arena = Arena(env)
    actor = SplitActor(RandomPreviewActor(), MaxDamageBattleActor())
    p_zst = tmp_path / "g1.pkai.jsonl.zst"
    p_gz = tmp_path / "g2.pkai.jsonl.gz"
    arena.play_match((actor, actor), (TEAM_PARITY_1, TEAM_PARITY_2), seed=101, record_pkai_path=p_zst)
    arena.play_match((actor, actor), (TEAM_PARITY_1, TEAM_PARITY_2), seed=102, record_pkai_path=p_gz)

    loader = ReplayLoader(env.dex)
    episodes = loader.load_files([str(p_zst), str(p_gz)], viewer_side=0)
    assert len(episodes) == 2
    for ep in episodes:
        assert ep["total_events"] > 10
        assert len(ep["decision_obs"]) >= 2
        assert len(ep["chosen_actions"]) == len(ep["decision_obs"])
        # Every actionable request must be paired with a valid recorded Choice index (>= 0)!
        assert all(a >= 0 for a in ep["chosen_actions"])
        first_obs = decode_single_obs(ep["decision_obs"][0])
        assert first_obs["pokemon_entities"].shape == (2, 6, MON_FEAT_DIM)
        assert int(first_obs["preview_mask"].sum()) == 120


def test_pkai_v3_multi_mode_doubles_tera_illusion_and_ruleset_header() -> None:
    assert PKAI_VERSION == "3.0"
    env = pokax.make("champions_singles_regmd")
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=1)
    p1_evs = env.drain_pkai_events(int(ViewerIdx.P1))
    assert p1_evs[0]["pkai_version"] == "3.0"
    assert p1_evs[0]["ruleset"]["stat_system"] == "champions_sp"
    assert p1_evs[0]["ruleset"]["gimmick"] == "mega_only"

    # Test Doubles (active_slots=2) + SV Terastallization + Spread Move + Ally Switch + Illusion Replace
    doubles_ruleset = json.dumps(
        {
            "stat_system": "mainline_ev_iv",
            "status_ruleset": "gen9_mainline",
            "gimmick": "tera_only",
            "pp_ruleset": "standard",
            "level_cap": 50,
            "best_of": 3,
            "game_index": 2,
        }
    )
    adapter = ShowdownAdapter(
        0,
        format_id="gen9vgc2026regh",
        open_team_sheets=True,
        bring_size=4,
        active_slots=2,
        ruleset_json=doubles_ruleset,
    )
    tracker = Tracker(env.dex, 0)
    doubles_req = {
        "active": [
            {
                "moves": [
                    {"id": "flamethrower", "target": "normal", "disabled": False},
                    {"id": "heatwave", "target": "allAdjacentFoes", "disabled": False},
                    {"id": "protect", "target": "self", "disabled": False},
                ],
                "canTerastallize": "Fire",
            },
            {
                "moves": [
                    {"id": "surf", "target": "allAdjacent", "disabled": False},
                    {"id": "protect", "target": "self", "disabled": False},
                ],
                "canTerastallize": "Water",
            },
        ],
        "side": {
            "pokemon": [
                {"ident": "p1: Charizard", "details": "Charizard, L50, M", "condition": "155/155", "active": True, "teraType": "Fire", "moves": ["heatwave", "protect"], "stats": {"atk": 93, "def": 98, "spa": 161, "spd": 107, "spe": 167}},
                {"ident": "p1: Blastoise", "details": "Blastoise, L50, F", "condition": "186/186", "active": True, "teraType": "Water", "moves": ["surf", "protect"], "stats": {"atk": 90, "def": 122, "spa": 150, "spd": 125, "spe": 98}},
                {"ident": "p1: Latios", "details": "Latios, L50, M", "condition": "157/157", "active": False, "teraType": "Dragon", "moves": ["psychic"], "stats": {"atk": 90, "def": 100, "spa": 182, "spd": 130, "spe": 178}},
                {"ident": "p1: Scizor", "details": "Scizor, L50, F", "condition": "177/177", "active": False, "teraType": "Steel", "moves": ["bulletpunch"], "stats": {"atk": 200, "def": 122, "spa": 60, "spd": 100, "spe": 85}},
            ]
        },
    }
    doubles_logs = [
        "|poke|p1|Charizard, L50, M",
        "|poke|p1|Blastoise, L50, F",
        "|poke|p1|Latios, L50, M",
        "|poke|p1|Scizor, L50, F",
        "|poke|p2|Heatran, L50, M",
        "|poke|p2|Garchomp, L50, F",
        "|poke|p2|Zoroark-Hisui, L50, M",
        "|poke|p2|Tyranitar, L50, M",
        "|teampreview|4",
        "|switch|p1a: Charizard|Charizard, L50, M|155/155",
        "|switch|p1b: Blastoise|Blastoise, L50, F|186/186",
        "|switch|p2a: Heatran|Heatran, L50, M|100/100",
        "|switch|p2b: Garchomp|Garchomp, L50, F|100/100",
        "|turn|1",
        "|-terastallize|p1a: Charizard|Fire",
        "|move|p1a: Charizard|Heat Wave|p2a: Heatran|[spread] p2a,p2b",
        "|-immune|p2a: Heatran|[from] ability: Flash Fire",
        "|-miss|p1a: Charizard|p2b: Garchomp",
        "|swap|p1a: Charizard|1",
        "|replace|p2b: Zoroark|Zoroark-Hisui, L50, M|100/100",
    ]
    cand = adapter.feed_tracker(tracker, doubles_logs, json.dumps(doubles_req))
    assert cand.active_slots == 2
    assert cand.can_tera is True
    assert cand.can_act is True

    # Valid Doubles Joint action: slot 0 Tera + move 0 targeting opp_1, slot 1 switches to mon 2
    valid_joint = action_joint(
        [
            action_move(0, gimmick="tera", slot=0, target="opp_1"),
            action_switch(2, slot=1),
        ]
    )
    cand.validate_action_json(json.dumps(valid_joint))
    assert pkai_action_to_showdown(valid_joint, adapter.own_party_order) == "move 1 +2 terastallize, switch 3"

    # Invalid Doubles Joint action: double Tera in the same turn MUST be rejected by Rust
    bad_double_tera = action_joint(
        [
            action_move(0, gimmick="tera", slot=0, target="opp_0"),
            action_move(0, gimmick="tera", slot=1, target="opp_1"),
        ]
    )
    with pytest.raises(ValueError):
        cand.validate_action_json(json.dumps(bad_double_tera))


def _assert_showdown_parity_games(
    team1: str, team2: str, num_games: int, seed_base: int, tag: str
) -> None:
    env = pokax.make("champions_singles_regmd")
    with ShowdownRefClient() as client:
        for name, team in (("t1", team1), ("t2", team2)):
            v = client.call({"cmd": "validate", "format": "gen9championsbssregmd", "team": team})
            assert v["problems"] is None, f"{tag} {name} invalid: {v['problems']}"

        for g in range(num_games):
            k = seed_base + g
            seed_hex = f"{k:016x}{k * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF:016x}"
            sodium_seed = f"sodium,{seed_hex}"
            rng = np.random.default_rng(10_000 + k)
            env.reset(team1, team2, sodium_seed=sodium_seed)
            bid = f"{tag}_{g}"
            ps_resp = client.call(
                {
                    "cmd": "start",
                    "id": bid,
                    "format": "gen9championsbssregmd",
                    "seed": sodium_seed,
                    "p1": {"name": "P1", "team": team1},
                    "p2": {"name": "P2", "team": team2},
                }
            )
            ps_obs = ps_resp["obs"]
            ps_state = ps_resp["state"]
            step_i = 0
            while not env.engine.terminated and step_i < 150:
                step_i += 1
                phase = Phase(env.engine.phase)
                obs0, obs1 = env.observe(0), env.observe(1)
                acts = [15, 15]
                ps_choices: list[str | None] = [None, None]
                for s, ob in ((0, obs0), (1, obs1)):
                    if not env.engine.needs_action(s):
                        continue
                    if phase == Phase.TEAM_PREVIEW:
                        act_idx = int(rng.choice(np.flatnonzero(ob["preview_mask"])))
                        pkai_act = preview_index_to_pkai(act_idx)
                    else:
                        act_idx = int(rng.choice(np.flatnonzero(ob["battle_mask"])))
                        pkai_act = decode_battle_action(act_idx)
                    acts[s] = act_idx
                    choice_str = pkai_action_to_showdown(pkai_act, env.engine.party_order(s))
                    if phase != Phase.TEAM_PREVIEW and act_idx < 8:
                        side_key = "p1" if s == 0 else "p2"
                        ps_req = (ps_obs.get("requests") or {}).get(side_key) or {}
                        act_list = ps_req.get("active") or []
                        if act_list and len(act_list[0].get("moves") or []) == 1:
                            choice_str = "move 1"
                    ps_choices[s] = choice_str
                env.step((acts[0], acts[1]))
                for s, side_name in ((0, "p1"), (1, "p2")):
                    if ps_choices[s] is not None:
                        r = client.call({"cmd": "choose", "id": bid, "side": side_name, "choice": ps_choices[s]})
                        ps_obs, ps_state = r["obs"], r["state"]
                        assert not ps_obs["errors"]["p1"] and not ps_obs["errors"]["p2"], ps_obs["errors"]
                pk_state = env.state_projection()
                assert ps_state["seed"] == pk_state["seed"], f"{tag} g={g} step={step_i} PRNG diverged"
                assert ps_state["ended"] == pk_state["ended"]
                for s_idx in range(2):
                    ps_side = ps_state["sides"][s_idx]
                    pk_side = pk_state["sides"][s_idx]
                    assert ps_side["pokemonLeft"] == pk_side["pokemonLeft"]
                    pk_by_id = {m["mon_id"]: m for m in pk_side["pokemon"]}
                    for pos, mon_id in enumerate(pk_side["partyOrder"]):
                        if pos >= len(ps_side["pokemon"]):
                            continue
                        ps_m = ps_side["pokemon"][pos]
                        pk_m = pk_by_id[mon_id]
                        for field in ("species", "hp", "maxhp", "fainted", "status", "boosts"):
                            assert ps_m[field] == pk_m[field], (
                                f"{tag} g={g} step={step_i} side={s_idx} {pk_m['species']} {field}: "
                                f"PS={ps_m[field]} vs PK={pk_m[field]}"
                            )
            client.call({"cmd": "close", "id": bid})


def test_device_held_item_teams_against_showdown() -> None:
    from pokax.accelerator.fixtures import HELD_LEFT, HELD_RIGHT, STAT_LEFT, STAT_RIGHT
    from pokax.accelerator.matchup import reference_team

    _assert_showdown_parity_games(
        reference_team(HELD_LEFT), reference_team(HELD_RIGHT), num_games=25, seed_base=3400, tag="held"
    )
    _assert_showdown_parity_games(
        reference_team(STAT_LEFT), reference_team(STAT_RIGHT), num_games=25, seed_base=3700, tag="stats"
    )


def test_device_ability_teams_against_showdown() -> None:
    from pokax.accelerator.fixtures import ABILITY_LEFT, ABILITY_RIGHT, STAGE_LEFT, STAGE_RIGHT
    from pokax.accelerator.matchup import reference_team

    _assert_showdown_parity_games(
        reference_team(ABILITY_LEFT), reference_team(ABILITY_RIGHT), num_games=25, seed_base=4000, tag="ability"
    )
    _assert_showdown_parity_games(
        reference_team(STAGE_LEFT), reference_team(STAGE_RIGHT), num_games=25, seed_base=4300, tag="stages"
    )


def test_m21_pivot_fang_mega_parity_against_showdown() -> None:
    _assert_showdown_parity_games(TEAM_PIVOT_1, TEAM_PIVOT_2, num_games=40, seed_base=501, tag="m21")


def test_m22_all_items_and_berries_parity_against_showdown() -> None:
    env = pokax.make("champions_singles_regmd")
    rep = env.support_report()
    assert rep["supported_items"] == rep["total_items"]
    assert rep["unsupported_items"] == []
    _assert_showdown_parity_games(TEAM_ITEMS_1, TEAM_ITEMS_2, num_games=35, seed_base=700, tag="m22a")
    _assert_showdown_parity_games(TEAM_ITEMS_3, TEAM_ITEMS_4, num_games=35, seed_base=800, tag="m22b")


def test_m23_abilities_parity_against_showdown() -> None:
    env = pokax.make("champions_singles_regmd")
    rep = env.support_report()
    assert rep["supported_abilities"] == rep["total_abilities"]
    assert rep["unsupported_abilities"] == []
    _assert_showdown_parity_games(TEAM_ABILITIES_1, TEAM_ABILITIES_2, num_games=35, seed_base=900, tag="m23a")
    _assert_showdown_parity_games(TEAM_ABILITIES_3, TEAM_ABILITIES_4, num_games=35, seed_base=1000, tag="m23b")
    _assert_showdown_parity_games(TEAM_ABILITIES_5, TEAM_ABILITIES_6, num_games=30, seed_base=1300, tag="m23c")
    _assert_showdown_parity_games(TEAM_ABILITIES_7, TEAM_ABILITIES_8, num_games=30, seed_base=1400, tag="m23d")


def test_m24_moves_and_volatiles_parity_against_showdown() -> None:
    env = pokax.make("champions_singles_regmd")
    rep = env.support_report()
    assert rep["supported_moves"] == rep["total_moves"] == 520
    assert rep["unsupported_moves"] == []
    assert rep["supported_items"] == rep["total_items"] == 178
    assert rep["supported_abilities"] == rep["total_abilities"] == 236
    _assert_showdown_parity_games(TEAM_MOVES_1, TEAM_MOVES_2, num_games=35, seed_base=1100, tag="m24a")
    _assert_showdown_parity_games(TEAM_MOVES_3, TEAM_MOVES_4, num_games=35, seed_base=1200, tag="m24b")
    _assert_showdown_parity_games(TEAM_MOVES_5, TEAM_MOVES_6, num_games=30, seed_base=1500, tag="m24c")
    _assert_showdown_parity_games(TEAM_MOVES_7, TEAM_MOVES_8, num_games=30, seed_base=1600, tag="m24d")


def test_m25_random_pool_regmd_fuzz_parity() -> None:
    """Full random-pool Reg M-D fuzz parity (318 species, 520/520 moves, 178/178 items, 236/236 abilities)
    verifying 100% legal action mask parity and 100% bit-exact PRNG/state parity vs Showdown."""
    import sys

    scripts_dir = str((Path(__file__).resolve().parent.parent / "scripts"))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fuzz_parity import run_fuzz

    rc = run_fuzz(num_games=25, seed=2000, stop_on_fail=True, max_steps=160)
    assert rc == 0


def test_regmd_showdown_tracker_regressions() -> None:
    from scripts.fuzz_parity import _run_worker_chunk, load_supported_pools

    # Own Tempo, Limber, broken guard, chained Round, capped boost,
    # Smack Down against a charging move, and Mummy breaking Illusion.
    seeds = [2036, 2042, 2048, 2070, 2095, 2158, 2163]
    result = _run_worker_chunk(
        0, seeds, load_supported_pools(), max_steps=160, stop_on_fail=False,
        check_tracker=True, recycle_every=len(seeds), progress_every=0,
    )
    assert not result["failures"], [failure["error"] for failure in result["failures"]]
    assert result["completed"] == len(seeds)


def test_m4_live_websocket_showdown_server_bot_end_to_end() -> None:
    """End-to-end live RFC-6455 WebSocket test of `ShowdownServerBot` playing a real
    Reg M-D 6-choose-3 battle backed by pinned Pokémon Showdown (`refsim/server.js`)."""
    import asyncio
    import base64
    import hashlib
    import struct

    from pokax.common.ps_bridge import (
        ShowdownRefClient,
        ShowdownServerBot,
        pack_showdown_team,
        to_ps_id,
    )

    packed1 = pack_showdown_team(TEAM_PARITY_1)
    assert "]" in packed1 and "charizarditey" in packed1

    ws_magic = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    async def _send_ws(writer: asyncio.StreamWriter, text: str) -> None:
        data = text.encode("utf-8")
        hdr = bytearray([0x81])
        n = len(data)
        if n < 126:
            hdr.append(n)
        elif n < (1 << 16):
            hdr.append(126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(127)
            hdr.extend(struct.pack("!Q", n))
        writer.write(bytes(hdr) + data)
        await writer.drain()

    async def _recv_ws(reader: asyncio.StreamReader) -> str | None:
        try:
            head = await reader.readexactly(2)
        except (asyncio.IncompleteReadError, ConnectionError):
            return None
        opcode = head[0] & 0x0F
        masked = (head[1] & 0x80) != 0
        length = head[1] & 0x7F
        if length == 126:
            length = struct.unpack("!H", await reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await reader.readexactly(8))[0]
        mask = await reader.readexactly(4) if masked else b""
        data = await reader.readexactly(length) if length > 0 else b""
        if masked:
            data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        if opcode == 0x8:
            return None
        return data.decode("utf-8")

    async def _run_match() -> None:
        env = pokax.make("champions_singles_regmd")
        clients: dict[str, asyncio.StreamWriter] = {}
        teams_by_user: dict[str, str] = {}
        room_id = "battle-gen9championsbssregmd-1"

        with ShowdownRefClient(Path(__file__).resolve().parent.parent) as ref:

            async def _push_ps_obs(obs_ps: dict) -> None:
                for side_key, uname in (("p1", "pokaxbot1"), ("p2", "pokaxbot2")):
                    w = clients.get(uname)
                    if w is None:
                        continue
                    lines = [f">{room_id}"]
                    lines.extend(obs_ps["logs"][side_key])
                    req = obs_ps["requests"][side_key]
                    if req is not None:
                        lines.append("|request|" + json.dumps(req, separators=(",", ":")))
                    if len(lines) > 1:
                        await _send_ws(w, "\n".join(lines))

            async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                ws_key = ""
                while True:
                    line = await reader.readline()
                    if line in (b"\r\n", b"\n", b""):
                        break
                    s = line.decode("latin-1").strip()
                    if s.lower().startswith("sec-websocket-key:"):
                        ws_key = s.split(":", 1)[1].strip()
                accept = base64.b64encode(
                    hashlib.sha1((ws_key + ws_magic).encode("ascii")).digest()
                ).decode("ascii")
                writer.write(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                await writer.drain()
                await _send_ws(writer, "|challstr|4|deadbeef")

                uid = ""
                try:
                    while True:
                        msg = await _recv_ws(reader)
                        if msg is None:
                            break
                        if "|" not in msg:
                            continue
                        room, cmd = msg.split("|", 1)
                        if cmd.startswith("/trn "):
                            uname = cmd[5:].split(",", 1)[0].strip()
                            uid = to_ps_id(uname)
                            clients[uid] = writer
                            await _send_ws(writer, f"|updateuser| {uname}|1|1|{{}}")
                        elif cmd.startswith("/utm "):
                            teams_by_user[uid] = cmd[5:].strip()
                        elif cmd.startswith("/challenge "):
                            target, fmt = [x.strip() for x in cmd[11:].split(",", 1)]
                            tw = clients.get(to_ps_id(target))
                            if tw is not None:
                                payload = json.dumps({"challengesFrom": {uid: fmt}, "challengeTo": None})
                                await _send_ws(tw, f"|updatechallenges|{payload}")
                        elif cmd.startswith("/accept "):
                            challenger = to_ps_id(cmd[8:].strip())
                            resp = ref.call(
                                {
                                    "cmd": "start",
                                    "id": room_id,
                                    "format": "gen9championsbssregmd",
                                    "seed": "sodium,112233445566778899aabbccddeeff00",
                                    "p1": {"name": challenger, "team": teams_by_user[challenger]},
                                    "p2": {"name": uid, "team": teams_by_user[uid]},
                                }
                            )
                            await _push_ps_obs(resp["obs"])
                        elif room == room_id and cmd.startswith("/choose "):
                            choice = cmd[8:].split("|", 1)[0].strip()
                            side = "p1" if uid == "pokaxbot1" else "p2"
                            resp = ref.call(
                                {"cmd": "choose", "id": room_id, "side": side, "choice": choice}
                            )
                            await _push_ps_obs(resp["obs"])
                finally:
                    writer.close()

            server = await asyncio.start_server(_handle, "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]
            url = f"ws://127.0.0.1:{port}/showdown/websocket"

            bot1 = ShowdownServerBot(
                "PokaxBot1",
                SplitActor(RandomPreviewActor(), MaxDamageBattleActor()),
                TEAM_PARITY_1,
                server_url=url,
                dex=env.dex,
                seed=11,
            )
            bot2 = ShowdownServerBot(
                "PokaxBot2",
                SplitActor(RandomPreviewActor(), RandomBattleActor()),
                TEAM_PARITY_2,
                server_url=url,
                dex=env.dex,
                seed=22,
            )

            async with server:
                t2 = asyncio.create_task(bot2.run(challenge_user=None, max_games=1, timeout=20.0))
                await asyncio.sleep(0.05)
                r1, r2 = await asyncio.gather(
                    bot1.run(challenge_user="PokaxBot2", max_games=1, timeout=20.0), t2
                )

            ref.call({"cmd": "close", "id": room_id})
            assert len(r1) == 1 and len(r2) == 1
            assert r1[0].room_id == room_id and r2[0].room_id == room_id
            assert r1[0].side == 0 and r2[0].side == 1
            assert r1[0].turns >= 1 and r1[0].steps >= 2
            assert r1[0].winner_name == r2[0].winner_name
            assert r1[0].won != r2[0].won or r1[0].winner_name is None

    asyncio.run(_run_match())


def test_m5_three_way_tracker_obs_parity() -> None:
    """Strict 3-way observation parity gate across ALL M2.1-M2.4 feature team pairs:
    1. `engine.observe(side)` (online RL training),
    2. `tracker_from_engine_pkai.observe()` (offline `.pkai.jsonl.zst` replay),
    3. `tracker_from_showdown_logs.observe()` (live Pokémon Showdown server).
    Asserts EXACT 0-error parity on every decision step across all feature tensors!
    """
    env = pokax.make("champions_singles_regmd")
    team_pairs = [
        ("parity", TEAM_PARITY_1, TEAM_PARITY_2, 3),
        ("pivot", TEAM_PIVOT_1, TEAM_PIVOT_2, 3),
        ("items_a", TEAM_ITEMS_1, TEAM_ITEMS_2, 3),
        ("items_b", TEAM_ITEMS_3, TEAM_ITEMS_4, 3),
        ("abil_a", TEAM_ABILITIES_1, TEAM_ABILITIES_2, 3),
        ("abil_b", TEAM_ABILITIES_3, TEAM_ABILITIES_4, 3),
        ("moves_a", TEAM_MOVES_1, TEAM_MOVES_2, 3),
        ("moves_b", TEAM_MOVES_3, TEAM_MOVES_4, 3),
    ]
    pkai_keys = (
        "global",
        "pokemon_entities",
        "pokemon_ids",
        "move_entities",
        "move_ids",
        "move_physics",
        "event_ids",
        "event_feats",
        "preview_mask",
        "battle_mask",
    )
    ps_keys = (
        "global",
        "pokemon_entities",
        "pokemon_ids",
        "move_entities",
        "move_ids",
        "move_physics",
        "preview_mask",
        "battle_mask",
    )

    total_decision_checks = 0
    with ShowdownRefClient() as client:
        for pair_i, (tag, team1, team2, n_games) in enumerate(team_pairs):
            for g in range(n_games):
                k = 5000 + pair_i * 100 + g
                seed_hex = f"{k:016x}{k * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF:016x}"
                sodium_seed = f"sodium,{seed_hex}"
                rng = np.random.default_rng(70_000 + k)
                bid = f"m5_{tag}_{g}"

                env.reset(team1, team2, sodium_seed=sodium_seed)
                pkai_trackers = [Tracker(env.dex, 0), Tracker(env.dex, 1)]
                ps_adapters = [ShowdownAdapter(0), ShowdownAdapter(1)]
                ps_trackers = [Tracker(env.dex, 0), Tracker(env.dex, 1)]

                ps_resp = client.call(
                    {
                        "cmd": "start",
                        "id": bid,
                        "format": "gen9championsbssregmd",
                        "seed": sodium_seed,
                        "p1": {"name": "P1", "team": team1},
                        "p2": {"name": "P2", "team": team2},
                    }
                )
                ps_obs = ps_resp["obs"]

                def _drain_and_feed_all(cur_ps_obs: dict) -> None:
                    for s, skey in ((0, "p1"), (1, "p2")):
                        for ev_json in env.engine.drain_pkai_json(s):
                            pkai_trackers[s].update(ev_json)
                        req = cur_ps_obs["requests"][skey]
                        req_str = None if req is None else json.dumps(req, separators=(",", ":"))
                        ps_adapters[s].feed_tracker(ps_trackers[s], cur_ps_obs["logs"][skey], req_str)

                _drain_and_feed_all(ps_obs)

                step_i = 0
                while not env.engine.terminated and step_i < 120:
                    step_i += 1
                    phase = Phase(env.engine.phase)
                    acts = [15, 15]
                    ps_choices: list[str | None] = [None, None]

                    for s in (0, 1):
                        obs_eng = env.observe(s)
                        obs_pkai = decode_single_obs(pkai_trackers[s].observe_raw())
                        obs_ps = decode_single_obs(ps_trackers[s].observe_raw())

                        # 1. Online Engine vs Offline PkAI Replay Tracker: 100% exact on ALL tensors!
                        for key in pkai_keys:
                            np.testing.assert_allclose(
                                obs_eng[key],
                                obs_pkai[key],
                                atol=0.0,
                                rtol=0.0,
                                err_msg=f"PkAI replay mismatch {bid} step={step_i} side={s} key={key}",
                            )

                        # 2. Online Engine vs Live Pokémon Showdown Adapter Tracker: exact parity on all actionable sides!
                        if env.engine.needs_action(s):
                            total_decision_checks += 1
                            for key in ps_keys:
                                np.testing.assert_allclose(
                                    obs_eng[key],
                                    obs_ps[key],
                                    atol=1e-6,
                                    rtol=0.0,
                                    err_msg=f"Showdown obs mismatch {bid} step={step_i} side={s} key={key}",
                                )
                            if phase == Phase.TEAM_PREVIEW:
                                act_idx = int(rng.choice(np.flatnonzero(obs_eng["preview_mask"])))
                                pkai_act = preview_index_to_pkai(act_idx)
                            else:
                                act_idx = int(rng.choice(np.flatnonzero(obs_eng["battle_mask"])))
                                pkai_act = decode_battle_action(act_idx)
                            acts[s] = act_idx
                            choice_str = ps_adapters[s].index_to_showdown(int(phase), act_idx)
                            # Verify adapter choice equals engine's Showdown translation
                            eng_choice = pkai_action_to_showdown(pkai_act, env.engine.party_order(s))
                            if choice_str != "move 1":
                                assert choice_str == eng_choice
                            ps_choices[s] = choice_str

                    env.step((acts[0], acts[1]))
                    for s, skey in ((0, "p1"), (1, "p2")):
                        if ps_choices[s] is not None:
                            r = client.call(
                                {"cmd": "choose", "id": bid, "side": skey, "choice": ps_choices[s]}
                            )
                            ps_obs = r["obs"]
                            assert not ps_obs["errors"]["p1"] and not ps_obs["errors"]["p2"], ps_obs["errors"]
                            # Feed each incremental Showdown chunk immediately (as live clients receive it!)
                            for fs, fskey in ((0, "p1"), (1, "p2")):
                                req = ps_obs["requests"][fskey]
                                req_str = None if req is None else json.dumps(req, separators=(",", ":"))
                                ps_adapters[fs].feed_tracker(ps_trackers[fs], ps_obs["logs"][fskey], req_str)
                    for s in (0, 1):
                        for ev_json in env.engine.drain_pkai_json(s):
                            pkai_trackers[s].update(ev_json)

                client.call({"cmd": "close", "id": bid})
    assert total_decision_checks >= 200


def test_three_layer_pp_pipeline_policies_and_orthogonal_encoding():
    """Verify Layer 1 (pure factual adapter) -> Layer 2 (Tracker PpKnowledge/policy) -> Layer 3 (v3 encoder)."""
    dex = pokax.make("champions_singles_regmd").dex
    adapter = ShowdownAdapter(0, "gen9championsbssregmd", False)
    logs = [
        "|poke|p1|Corviknight, L50, M",
        "|poke|p2|Clefable, L50, F",
        "|teampreview|1",
        "|switch|p1a: Corviknight|Corviknight, L50, M|205/205",
        "|-ability|p1a: Corviknight|Pressure",
        "|switch|p2a: Clefable|Clefable, L50, F|100/100",
        "|turn|1",
        "|move|p2a: Clefable|Moonblast|p1a: Corviknight",
        "|move|p2a: Clefable|Moonblast|p1a: Corviknight|[from] lockedmove",
        "|-activate|p2a: Clefable|move: Grudge|Moonblast",
    ]
    req_json = json.dumps(
        {
            "active": [
                {
                    "moves": [
                        {
                            "move": "Roost",
                            "id": "roost",
                            "pp": 8,
                            "maxpp": 8,
                            "target": "self",
                            "disabled": False,
                        }
                    ]
                }
            ],
            "side": {
                "name": "P1",
                "id": "p1",
                "pokemon": [
                    {
                        "ident": "p1: Corviknight",
                        "details": "Corviknight, L50, M",
                        "condition": "205/205",
                        "active": True,
                        "stats": {"atk": 107, "def": 125, "spa": 73, "spd": 105, "spe": 87},
                        "moves": ["roost"],
                        "baseAbility": "pressure",
                        "item": "",
                    }
                ],
            },
        }
    )

    events_json = adapter.parse_protocol_json(logs, req_json)
    events = [json.loads(line) for line in events_json]
    # Layer 1: pure factual free_pp on lockedmove continuation, no fake positive PpChange refund.
    moonblast_moves = [e for e in events if e["type"] == "move" and e["move"] == "moonblast"]
    assert len(moonblast_moves) == 2
    assert moonblast_moves[0].get("free_pp", False) is False
    assert moonblast_moves[1].get("free_pp", False) is True
    assert not any(
        e["type"] == "pp_change" and e["move"] == "moonblast" and e["delta"] > 0 for e in events
    )

    # Layer 2 & 3: RulesetAware tracks exact ChampionsCap20 PP & orthogonally encodes 0 PP vs Unknown.
    t_aware = Tracker(dex, 0, pp_policy="ruleset_aware")
    assert t_aware.pp_policy == "ruleset_aware"
    for line in events_json[:-1]:
        t_aware.update(line)
    # Feed all events including Request & Grudge
    t_aware.update(events_json[-1])

    states_aware = {(s["rel_side"], s["move_id"]): s for s in t_aware.move_pp_states()}
    assert states_aware[(0, "roost")]["kind"] == "exact"
    assert states_aware[(0, "roost")]["cur"] == 8
    assert states_aware[(1, "moonblast")]["kind"] == "exact"
    assert states_aware[(1, "moonblast")]["cur"] == 0
    assert states_aware[(1, "moonblast")]["max"] == 16

    obs_aware = decode_single_obs(t_aware.observe_raw())
    assert obs_aware["move_entities"].shape == (2, 6, 4, 15)
    depleted = obs_aware["move_entities"][1, 0, 0]
    unrevealed = obs_aware["move_entities"][1, 0, 1]
    assert depleted[0] == 1.0 and depleted[1] == 0.0
    assert depleted[12] == 1.0 and depleted[13] == 0.0 and depleted[14] == 1.0
    assert unrevealed[0] == 0.0 and unrevealed[12] == 0.0 and unrevealed[14] == 0.0

    # Layer 2 & 3: ProtocolOnly keeps opponent PP Unknown while keeping own Request PP Exact.
    t_proto = Tracker(dex, 0, pp_policy="protocol_only")
    assert t_proto.pp_policy == "protocol_only"
    for line in events_json:
        t_proto.update(line)
    states_proto = {(s["rel_side"], s["move_id"]): s for s in t_proto.move_pp_states()}
    assert states_proto[(0, "roost")]["kind"] == "exact"
    assert states_proto[(1, "moonblast")]["kind"] == "unknown"
    assert states_proto[(1, "moonblast")]["cur"] is None
    obs_proto = decode_single_obs(t_proto.observe_raw())
    opp_proto = obs_proto["move_entities"][1, 0, 0]
    assert opp_proto[0] == 1.0 and opp_proto[1] == 0.0
    assert opp_proto[12] == 0.0 and opp_proto[13] == 0.0 and opp_proto[14] == 0.0


def test_obs_feature_mask_controls_tensors_and_upper_layer_snapshot():
    """Verify ObsFeatureMask gates both fixed-shape tensors and structured upper-layer snapshots."""
    import pokax._core as core

    assert int(ObsFeatureMask.ALL) == core.OBS_MASK_ALL
    assert int(ObsFeatureMask.PROTOCOL_ONLY) == core.OBS_MASK_PROTOCOL_ONLY
    assert int(ObsFeatureMask.NO_DAMAGE_PRED) == core.OBS_MASK_NO_DAMAGE_PRED
    assert int(ObsFeatureMask.NO_SPEED_PRED) == core.OBS_MASK_NO_SPEED_PRED

    team_dir = Path(__file__).resolve().parent.parent / "pokax" / "data" / "teams" / "regmd_eval"
    t1 = (team_dir / "01_eval_mega_gengar_core.txt").read_text(encoding="utf-8")
    t2 = (team_dir / "02_eval_mega_tyranitar_balance.txt").read_text(encoding="utf-8")

    env = pokax.make("champions_singles_regmd")
    env.reset(t1, t2, seed=42)
    # Advance past Team Preview into Turn 1 so both active mons and damage/speed physics exist.
    env.step((0, 0))

    obs_all = env.observe(0, mask=ObsFeatureMask.ALL)
    obs_no_dmg = env.observe(0, mask=ObsFeatureMask.NO_DAMAGE_PRED)
    obs_no_spe = env.observe(0, mask=ObsFeatureMask.NO_SPEED_PRED)
    obs_proto = env.observe(0, mask=ObsFeatureMask.PROTOCOL_ONLY)
    obs_none = env.observe(0, mask=ObsFeatureMask.NONE)

    # Damage physics masked off while speed columns [10..12] stay intact
    assert np.all(obs_no_dmg["move_physics"][:, :10] == 0.0)
    np.testing.assert_array_equal(obs_no_dmg["move_physics"][:, 10:], obs_all["move_physics"][:, 10:])

    # Speed bounds masked off while damage columns [0..10] stay intact
    assert np.all(obs_no_spe["pokemon_entities"][:, :, 34:36] == 0.0)
    assert np.all(obs_no_spe["move_physics"][:, 10:] == 0.0)
    np.testing.assert_array_equal(obs_no_spe["move_physics"][:, :10], obs_all["move_physics"][:, :10])

    # PROTOCOL_ONLY clears physics + opponent PP while preserving own PP and legal action masks
    assert np.all(obs_proto["move_physics"] == 0.0)
    assert np.all(obs_proto["move_entities"][1, :, :, 1] == 0.0)
    np.testing.assert_array_equal(obs_proto["move_entities"][0], obs_all["move_entities"][0])
    np.testing.assert_array_equal(obs_proto["battle_mask"], obs_all["battle_mask"])

    # NONE still preserves legal action masks & phase
    assert obs_none["phase"] == obs_all["phase"]
    np.testing.assert_array_equal(obs_none["battle_mask"], obs_all["battle_mask"])
    assert np.all(obs_none["global"][8:] == 0.0)
    assert np.all(obs_none["event_ids"] == 0)

    # Structured upper-layer snapshot respects the exact same mask bits
    snap_all = env.upper_layer_snapshot(0, mask=ObsFeatureMask.ALL)
    assert snap_all["global_field"] is not None
    assert snap_all["speed_matchup"] is not None
    assert snap_all["damage_physics"] is not None and len(snap_all["damage_physics"]) > 0
    assert snap_all["teams"]["opp_unrevealed_bring_slots"] == 2
    assert snap_all["teams"]["own"][0]["exact_stats"] is not None

    snap_proto = env.upper_layer_snapshot(0, mask=ObsFeatureMask.PROTOCOL_ONLY)
    assert snap_proto["damage_physics"] is None
    assert snap_proto["speed_matchup"] is None
    assert snap_proto["global_field"] is not None
    assert snap_proto["teams"]["own"][0]["moves"][0]["pp"]["kind"] == "exact"

    snap_no_stats = env.upper_layer_snapshot(0, mask=ObsFeatureMask.ALL & ~ObsFeatureMask.OWN_EXACT_STATS)
    assert snap_no_stats["teams"]["own"][0]["exact_stats"] is None










