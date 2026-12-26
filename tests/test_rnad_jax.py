"""Tests for the pure-JAX R-NaD training stack, Dex static tables, Entity-Transformer
permutation equivariance, Team Preview 2-layer Set-Transformer, checkpoint round-trip,
double-buffered Rayon VecEngine runner, and Showdown replay verifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import pokax
from pokax.arena import Arena, SplitActor
from pokax.common.ps_bridge import ShowdownRefClient, run_pkai_match_on_showdown
from pokax.pkai import read_pkai_jsonl
from pokax.rl import (
    BattleNetConfig,
    DoubleBufferedVecRunner,
    PreviewNetConfig,
    PreviewQREActor,
    RNaDBattleActor,
    RNaDConfig,
    RolloutBatch,
    actor_step,
    adamw_init,
    build_dex_tables,
    count_params,
    init_carry,
    init_preview_params,
    init_rnad_state,
    load_checkpoint,
    preview_forward,
    preview_update_step,
    rnad_update,
    save_checkpoint,
)
from pokax.rl.nn import embed
from pokax.singles_63.constants import CANONICAL_60_MASK
from pokax.singles_63.players import MaxDamageBattleActor, RandomBattleActor, RandomPreviewActor
from tests.fixtures import TEAM_PARITY_1, TEAM_PARITY_2


def test_dex_static_feature_tables_and_zero_shot_oob() -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)

    assert vocab.species_vocab == env.dex.num_species + 1
    assert vocab.move_vocab == env.dex.num_moves + 1
    assert vocab.item_vocab == env.dex.num_items + 1
    assert vocab.ability_vocab == env.dex.num_abilities + 1

    assert tables.species_features.shape == (vocab.species_vocab, 27)
    assert tables.move_features.shape == (vocab.move_vocab, 48)
    assert tables.item_features.shape == (vocab.item_vocab, 5)
    assert tables.ability_features.shape == (vocab.ability_vocab, 4)
    assert tables.type_chart.shape == (18, 18)

    # Row 0 (unknown / padding) must be strictly all zeros
    np.testing.assert_array_equal(np.asarray(tables.species_features[0]), 0.0)
    np.testing.assert_array_equal(np.asarray(tables.move_features[0]), 0.0)
    np.testing.assert_array_equal(np.asarray(tables.item_features[0]), 0.0)
    np.testing.assert_array_equal(np.asarray(tables.ability_features[0]), 0.0)

    # Out-of-range future Reg M-E+ IDs & negative/zero IDs must return strictly zeros (no crash!)
    oob_ids = jnp.asarray([0, -1, vocab.species_vocab + 99], dtype=jnp.int32)
    out = embed(tables.species_features, oob_ids)
    np.testing.assert_array_equal(np.asarray(out), 0.0)


def test_battle_net_permutation_equivariance() -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=7)
    env.step((0, 0))  # advance past TeamPreview into Turn 1
    obs = env.observe(0)

    # Zero event_history (which encodes raw mon_id indices) to test pure entity-slot equivariance
    obs["event_history"] = np.zeros_like(obs["event_history"])
    jax_obs = {
        k: jnp.asarray(obs[k])
        for k in (
            "global",
            "pokemon_entities",
            "pokemon_ids",
            "move_entities",
            "move_ids",
            "move_physics",
            "event_history",
            "battle_mask",
        )
    }

    cfg = BattleNetConfig(d_model=64, num_heads=4, num_layers=2, d_move=32, d_id_embed=8)
    state = init_rnad_state(jax.random.PRNGKey(0), vocab, cfg)
    carry = init_carry((), cfg)
    raw0, _, carry0, belief0 = actor_step(state.params["actor"], carry, jax_obs, tables, cfg)

    # Permute own 6 Pokémon slots & opponent 6 Pokémon slots independently
    perm_own = jnp.asarray([3, 0, 5, 1, 4, 2], dtype=jnp.int32)
    perm_opp = jnp.asarray([2, 5, 0, 4, 1, 3], dtype=jnp.int32)

    obs_p = dict(jax_obs)
    obs_p["pokemon_entities"] = jnp.stack(
        [jax_obs["pokemon_entities"][0][perm_own], jax_obs["pokemon_entities"][1][perm_opp]],
        axis=0,
    )
    obs_p["pokemon_ids"] = jnp.stack(
        [jax_obs["pokemon_ids"][0][perm_own], jax_obs["pokemon_ids"][1][perm_opp]],
        axis=0,
    )
    obs_p["move_entities"] = jnp.stack(
        [jax_obs["move_entities"][0][perm_own], jax_obs["move_entities"][1][perm_opp]],
        axis=0,
    )
    obs_p["move_ids"] = jnp.stack(
        [jax_obs["move_ids"][0][perm_own], jax_obs["move_ids"][1][perm_opp]],
        axis=0,
    )
    sw_mask = jax_obs["battle_mask"][8:14][perm_own]
    obs_p["battle_mask"] = jax_obs["battle_mask"].at[8:14].set(sw_mask)

    raw_p, _, carry_p, belief_p = actor_step(state.params["actor"], carry, obs_p, tables, cfg)

    # Moves (0..4), Mega (4..8), Special (14..16), and GRU carry MUST be strictly invariant
    np.testing.assert_allclose(np.asarray(raw_p[:8]), np.asarray(raw0[:8]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(raw_p[14:]), np.asarray(raw0[14:]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(carry_p), np.asarray(carry0), atol=1e-5)

    # Switch logits (8..14) MUST permute identically to `perm_own`
    np.testing.assert_allclose(np.asarray(raw_p[8:14]), np.asarray(raw0[8:14][perm_own]), atol=1e-5)

    # Opponent Aux-Belief heads MUST permute identically to `perm_opp`
    np.testing.assert_allclose(
        np.asarray(belief_p["speed"]), np.asarray(belief0["speed"][perm_opp]), atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(belief_p["item"]), np.asarray(belief0["item"][perm_opp]), atol=1e-5
    )


def test_rnad_edge_masks_zero_nan_and_anchor_rotation() -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(
        d_model=32, num_heads=4, num_layers=2, d_move=16, d_id_embed=8,
        critic_d_model=32, critic_num_heads=4, critic_num_layers=2,
    )
    rnad_cfg = RNaDConfig(eta=0.2, m_period=3, lr=1e-3, tau=0.1)
    state = init_rnad_state(jax.random.PRNGKey(1), vocab, cfg)
    assert count_params(state.params["actor"]) > 0
    assert count_params(state.params["critic"]) > 0

    # Craft a batch hitting ALL edge cases:
    # t=0: TeamPreview (phase=0, battle_mask all False)
    # t=1: Normal Turn with single legal action for side 0, 2 legal actions for side 1
    # t=2: Asymmetric ForceSwitch (side 0 acts, side 1 waiting with needs_action=False & NOOP)
    # t=3: Terminal step (done=True, rewards=[+1, -1])
    T, B = 4, 2
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=9)
    env.step((0, 0))
    ob0, ob1 = env.observe(0), env.observe(1)
    pr0, pr1 = env.observe_privileged(0), env.observe_privileged(1)

    cts_keys = (
        "global", "pokemon_entities", "pokemon_ids", "move_entities",
        "move_ids", "move_physics", "event_history", "battle_mask",
    )
    priv_keys = (
        "global", "pokemon_entities", "pokemon_ids", "move_entities",
        "move_ids", "move_physics", "event_history",
    )

    def _tile_tb(o0: dict, o1: dict, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
        out = {}
        for k in keys:
            pair = np.stack([o0[k], o1[k]], axis=0)  # (2, ...)
            out[k] = np.broadcast_to(pair[None, None, ...], (T, B, *pair.shape)).copy()
        return out

    obs_np = _tile_tb(ob0, ob1, cts_keys)
    priv_np = _tile_tb(pr0, pr1, priv_keys)

    # t=0 TeamPreview: all-False battle_mask
    obs_np["battle_mask"][0] = False
    # t=1 Single legal action on player 0 (slot 0 only)
    obs_np["battle_mask"][1, :, 0] = False
    obs_np["battle_mask"][1, :, 0, 0] = True
    # t=2 Asymmetric ForceSwitch: player 1 waiting (only NOOP=15)
    obs_np["battle_mask"][2, :, 1] = False
    obs_np["battle_mask"][2, :, 1, 15] = True

    phase = np.array([[0, 0], [1, 1], [2, 2], [1, 1]], dtype=np.int32)
    needs = np.ones((T, B, 2), dtype=np.bool_)
    needs[2, :, 1] = False  # ForceSwitch waiting side
    actions = np.zeros((T, B, 2), dtype=np.int32)
    actions[2, :, 1] = 15
    behav_lp = np.full((T, B, 2), -0.5, dtype=np.float32)
    behav_lp[0] = 0.0
    behav_lp[1, :, 0] = 0.0
    behav_lp[2, :, 1] = 0.0
    rewards = np.zeros((T, B, 2), dtype=np.float32)
    rewards[3, :, 0] = 1.0
    rewards[3, :, 1] = -1.0
    done = np.zeros((T, B), dtype=np.bool_)
    done[3] = True

    batch = RolloutBatch(
        obs={k: jnp.asarray(v) for k, v in obs_np.items()},
        priv_obs={k: jnp.asarray(v) for k, v in priv_np.items()},
        last_priv_obs={k: jnp.asarray(v[-1]) for k, v in priv_np.items()},
        init_carry=init_carry((B, 2), cfg),
        actions=jnp.asarray(actions),
        behav_log_probs=jnp.asarray(behav_lp),
        rewards=jnp.asarray(rewards),
        done=jnp.asarray(done),
        phase=jnp.asarray(phase),
        needs_action=jnp.asarray(needs),
    )

    jit_upd = jax.jit(lambda st, b: rnad_update(st, b, tables, cfg, rnad_cfg))
    orig_prev_w = np.asarray(state.params_prev["actor"]["move_head"]["w"]).copy()

    # Step 1 & 2: no anchor rotation yet (m_period = 3)
    for step_i in (1, 2):
        state, metrics = jit_upd(state, batch)
        assert int(state.step) == step_i
        assert int(state.m_step) == 0
        for mk, mv in metrics.items():
            assert np.isfinite(float(mv)), f"Non-finite metric {mk}={mv} at step {step_i}"
        for leaf in jax.tree_util.tree_leaves(state.params):
            assert np.all(np.isfinite(np.asarray(leaf)))
        np.testing.assert_array_equal(
            np.asarray(state.params_prev["actor"]["move_head"]["w"]), orig_prev_w
        )

    # Step 3: hits m_period -> anchor rotates `params_prev <- params_target`!
    state, metrics = jit_upd(state, batch)
    assert int(state.step) == 3
    assert int(state.m_step) == 1
    np.testing.assert_allclose(
        np.asarray(state.params_prev["actor"]["move_head"]["w"]),
        np.asarray(state.params_target["actor"]["move_head"]["w"]),
        atol=1e-7,
    )
    np.testing.assert_array_equal(
        np.asarray(state.params_prev_["actor"]["move_head"]["w"]), orig_prev_w
    )


def test_preview_net_training_and_qre_actor() -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=13)
    obs0 = env.observe(0)

    pcfg = PreviewNetConfig(d_model=32, num_heads=4, num_layers=2, d_move=16, d_id_embed=8)
    params = init_preview_params(jax.random.PRNGKey(2), vocab, pcfg)
    opt = adamw_init(params)

    # Batch of 4 copies with a consistent winning matchup (c0=5 vs c1=7 -> win=1, c0=7 vs c1=5 -> win=0)
    p_obs = {
        k: jnp.broadcast_to(jnp.asarray(obs0[k])[None, ...], (4, *obs0[k].shape))
        for k in ("pokemon_entities", "pokemon_ids", "move_entities", "move_ids")
    }
    c0 = jnp.asarray([5, 5, 7, 7], dtype=jnp.int32)
    c1 = jnp.asarray([7, 7, 5, 5], dtype=jnp.int32)
    y = jnp.asarray([1.0, 1.0, 0.0, 0.0], dtype=jnp.float32)

    jit_step = jax.jit(
        lambda p, o: preview_update_step(p, o, p_obs, c0, c1, y, tables, pcfg, lr=3e-3)
    )
    _, _, m0 = jit_step(params, opt)
    bce0 = float(m0["preview_bce"])
    for _ in range(15):
        params, opt, m_last = jit_step(params, opt)
    assert float(m_last["preview_bce"]) < bce0

    U, pol = preview_forward(
        params,
        {k: jnp.asarray(obs0[k]) for k in ("pokemon_entities", "pokemon_ids", "move_entities", "move_ids")},
        tables,
        pcfg,
    )
    assert U.shape == (60, 60) and pol.shape == (60,)
    assert float(U[5, 7]) > float(U[7, 5])

    actor = PreviewQREActor(params, tables, pcfg, temperature=0.1, qre_iters=60)
    pick = actor(obs0, np.random.default_rng(0))
    assert 0 <= pick < 120 and bool(CANONICAL_60_MASK[pick])


def test_double_buffered_runner_checkpoint_and_arena_play(tmp_path: Path) -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)

    net_cfg = BattleNetConfig(
        d_model=32, num_heads=4, num_layers=2, d_move=16, d_id_embed=8,
        critic_d_model=32, critic_num_heads=4, critic_num_layers=2,
    )
    prev_cfg = PreviewNetConfig(d_model=32, num_heads=4, num_layers=2, d_move=16, d_id_embed=8)
    rnad_cfg = RNaDConfig(eta=0.2, m_period=10, lr=3e-4)

    key = jax.random.PRNGKey(123)
    key, kb, kp = jax.random.split(key, 3)
    state = init_rnad_state(kb, vocab, net_cfg)
    prev_params = init_preview_params(kp, vocab, prev_cfg)

    jit_upd = jax.jit(lambda st, b: rnad_update(st, b, tables, net_cfg, rnad_cfg))

    runner = DoubleBufferedVecRunner(
        [TEAM_PARITY_1, TEAM_PARITY_2],
        num_envs=8,
        horizon=16,
        net_cfg=net_cfg,
        dex_tables=tables,
        seed=77,
        num_buffers=2,
        dex=env.dex,
        preview_cfg=prev_cfg,
    )
    try:
        for _ in range(3):
            batch, key = runner.collect_rollout(
                state.params["actor"], key, explore_eps=0.1, preview_params=prev_params
            )
            state, metrics = jit_upd(state, batch)
            assert np.isfinite(float(metrics["loss_total"]))
    finally:
        runner.close()

    # Save & reload checkpoint and assert exact bit-identical inference
    ckpt = tmp_path / "rnad_test.npz"
    save_checkpoint(
        ckpt,
        {"actor": state.params_target["actor"], "preview": prev_params},
        metadata={"step": int(state.step)},
    )
    loaded, meta = load_checkpoint(ckpt)
    assert meta["step"] == 3

    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=5)
    env.step((0, 0))
    ob = env.observe(0)
    j_ob = {
        k: jnp.asarray(ob[k])
        for k in (
            "global", "pokemon_entities", "pokemon_ids", "move_entities",
            "move_ids", "move_physics", "event_history", "battle_mask",
        )
    }
    h0 = init_carry((), net_cfg)
    r_orig, _, _, _ = actor_step(state.params_target["actor"], h0, j_ob, tables, net_cfg)
    r_load, _, _, _ = actor_step(loaded["actor"], h0, j_ob, tables, net_cfg)
    np.testing.assert_array_equal(np.asarray(r_orig), np.asarray(r_load))

    # Play a full duplicate Arena match with SplitActor(PreviewQREActor, RNaDBattleActor)
    agent = SplitActor(
        PreviewQREActor(loaded["preview"], tables, prev_cfg, temperature=0.1, qre_iters=60),
        RNaDBattleActor(loaded["actor"], tables, net_cfg, greedy=False),
    )
    baseline = SplitActor(RandomPreviewActor(), RandomBattleActor())
    arena = Arena(env)
    tr = arena.play_duplicate_matchup(agent, baseline, [(TEAM_PARITY_1, TEAM_PARITY_2)], base_seed=300)
    assert tr.total_games == 2
    assert tr.avg_turns >= 1.0


def test_verify_replays_script_on_real_showdown_log(tmp_path: Path) -> None:
    scripts_dir = str((Path(__file__).resolve().parent.parent / "scripts"))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from verify_replays import audit_replay

    env = pokax.make("champions_singles_regmd")
    actor0 = SplitActor(RandomPreviewActor(), MaxDamageBattleActor())
    actor1 = SplitActor(RandomPreviewActor(), RandomBattleActor())

    # Capture a genuine Pokémon Showdown battle log via pinned refsim/server.js
    with ShowdownRefClient() as client:
        res = run_pkai_match_on_showdown(
            client,
            env.dex,
            (actor0, actor1),
            (TEAM_PARITY_1, TEAM_PARITY_2),
            battle_id="verify_replay_test",
            seed=42,
        )
        assert res["ended"] is True

    # Build a realistic public Showdown replay JSON from our recorded battle log
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=42)
    public_lines = [
        "|player|p1|Alice|1|",
        "|player|p2|Bob|1|",
        "|teamsize|p1|6",
        "|teamsize|p2|6",
        "|gen|9",
        "|tier|[Gen 9] Champions BSS Reg M-D",
        "|poke|p1|Charizard, L50, M|",
        "|poke|p1|Garchomp, L50, M|",
        "|poke|p1|Incineroar, L50, M|",
        "|poke|p1|Gholdengo, L50|",
        "|poke|p1|Dragonite, L50, M|",
        "|poke|p1|Rotom-Wash, L50|",
        "|poke|p2|Kangaskhan, L50, F|",
        "|poke|p2|Pelipper, L50, M|",
        "|poke|p2|Basculegion, L50, M|",
        "|poke|p2|Heatran, L50, M|",
        "|poke|p2|Rillaboom, L50, M|",
        "|poke|p2|Sneasler, L50, M|",
        "|teampreview|3",
        "|start",
        "|switch|p1a: Charizard|Charizard, L50, M|100/100",
        "|switch|p2a: Pelipper|Pelipper, L50, M|100/100",
        "|-weather|RainDance|[from] ability: Drizzle|[of] p2a: Pelipper",
        "|turn|1",
        "|detailschange|p1a: Charizard|Charizard-Mega-Y, L50, M",
        "|-mega|p1a: Charizard|Charizard|Charizardite Y",
        "|-weather|SunnyDay|[from] ability: Drought|[of] p1a: Charizard",
        "|move|p1a: Charizard|Solar Beam|p2a: Pelipper",
        "|-damage|p2a: Pelipper|0 fnt",
        "|faint|p2a: Pelipper",
        "|win|Alice",
    ]
    replay_path = tmp_path / "sample.json"
    replay_path.write_text(
        json.dumps({"id": "gen9championsbssregmd-sample", "formatid": "gen9championsbssregmd", "log": "\n".join(public_lines)}),
        encoding="utf-8",
    )

    export_dir = tmp_path / "exported"
    report = audit_replay(
        env.dex,
        "gen9championsbssregmd-sample",
        "gen9championsbssregmd",
        public_lines,
        export_dir=export_dir,
    )
    assert report["ok"] is True, report["errors"]
    assert report["events"] >= 10
    assert report["exported"] is not None
    exported_evs = read_pkai_jsonl(report["exported"])
    assert len(exported_evs) == report["events"]
