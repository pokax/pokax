"""Tests for Batch 0/1/2 of the unified pure-JAX R-NaD stack (Schema v1 before Stage 2)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pokax
from pokax.arena import Arena, SplitActor
from pokax.common.constants import OBS_SCHEMA_VERSION, default_teams_dir
from pokax.common.ps_bridge import (
    ShowdownRefClient,
    ShowdownServerBot,
    _align_deployment_mask,
    run_pkai_match_on_showdown,
)
from pokax.pkai import read_pkai_jsonl
from pokax.rl import (
    CHECKPOINT_VERSION,
    INFERENCE_CHECKPOINT_FORMAT,
    BattleNetConfig,
    DoubleBufferedVecRunner,
    FTTCache,
    RNaDActor,
    RNaDConfig,
    RNaDState,
    RolloutBatch,
    actor_scan,
    actor_step,
    adamw_init,
    build_dex_tables,
    count_params,
    evaluate_agent,
    evaluate_checkpoint_league,
    export_actor_checkpoint,
    init_carry,
    init_critic_carry,
    init_rnad_state,
    load_actor_checkpoint,
    load_rnad_checkpoint,
    load_team_dir,
    make_actor_from_checkpoint,
    reset_carry,
    rnad_update,
    save_rnad_checkpoint,
)
from pokax.rl.nn import embed
from pokax.singles_63.constants import CANONICAL_60_INDICES, CANONICAL_60_MASK, PREVIEW_ORDERS
from pokax.singles_63.players import MaxDamageBattleActor, RandomBattleActor, RandomPreviewActor
from tests.fixtures import TEAM_PARITY_1, TEAM_PARITY_2

# ---------------------------------------------------------------------------
# Helpers for direct `rnad_update` tabular matrix-game verification
# ---------------------------------------------------------------------------


def _tabular_actor_scan(
    actor_params: Dict[str, Any],
    init_h: jnp.ndarray,
    traj_obs: Dict[str, jnp.ndarray],
    traj_done: jnp.ndarray,
    traj_phase: jnp.ndarray,
    traj_needs_action: jnp.ndarray,
    dex: Any,
    net_cfg: BattleNetConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray]:
    """Minimal tabular actor compatible with unified `rnad_update`."""
    T, B, _, A_b = traj_obs["battle_mask"].shape
    A_p = traj_obs["preview_mask_60"].shape[-1]
    bat_logits = jnp.broadcast_to(actor_params["bat_logits"][None, None, :, :], (T, B, 2, A_b))
    prev_logits = jnp.broadcast_to(actor_params["prev_logits"][None, None, :, :], (T, B, 2, A_p))
    carries = jnp.broadcast_to(init_h[None, ...], (T, *init_h.shape))
    return bat_logits, prev_logits, {}, carries, init_h


def _tabular_critic_step(
    critic_params: Dict[str, Any],
    carry_c: jnp.ndarray,
    priv_obs: Dict[str, jnp.ndarray],
    dex: Any,
    net_cfg: BattleNetConfig,
    *,
    actor_carry: Optional[jnp.ndarray] = None,
    update_carry_mask: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    v_table = critic_params["v"]  # (2, 2) indexed by state_idx in {0, 1}
    st_idx = priv_obs["state_idx"]  # (..., 2) int32
    v = jnp.where(st_idx == 0, v_table[0], v_table[1])
    return v, carry_c


def _tabular_critic_scan(
    critic_params: Dict[str, Any],
    init_h_c: jnp.ndarray,
    traj_priv_obs: Dict[str, jnp.ndarray],
    traj_done: jnp.ndarray,
    traj_phase: jnp.ndarray,
    dex: Any,
    net_cfg: BattleNetConfig,
    *,
    traj_actor_carries: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    v, _ = _tabular_critic_step(critic_params, init_h_c, traj_priv_obs, dex, net_cfg)
    return v, init_h_c


def _make_tabular_state(init_bat_logits: np.ndarray, init_prev_logits: Optional[np.ndarray] = None) -> RNaDState:
    bat_l = jnp.asarray(init_bat_logits, dtype=jnp.float32)  # (2, A_b)
    if init_prev_logits is None:
        prev_l = jnp.zeros((2, 60), dtype=jnp.float32)
    else:
        prev_l = jnp.asarray(init_prev_logits, dtype=jnp.float32)
    params = {
        "actor": {"bat_logits": bat_l, "prev_logits": prev_l},
        "critic": {"v": jnp.zeros((2, 2), dtype=jnp.float32)},
    }
    copy_fn = lambda t: jax.tree_util.tree_map(jnp.array, t)  # noqa: E731
    h0 = jnp.zeros((1, 2, 1), dtype=jnp.float32)
    return RNaDState(
        params=params,
        params_target=copy_fn(params),
        params_prev=copy_fn(params),
        params_prev_=copy_fn(params),
        opt_actor=adamw_init(params["actor"]),
        opt_critic=adamw_init(params["critic"]),
        carry_online=jnp.array(h0),
        carry_prev=jnp.array(h0),
        carry_prev_=jnp.array(h0),
        carry_critic=jnp.array(h0),
        carry_critic_target=jnp.array(h0),
        step=jnp.asarray(0, dtype=jnp.int32),
        m_step=jnp.asarray(0, dtype=jnp.int32),
    )


def _run_matrix_game_rnad(
    payoff_p0: np.ndarray,
    init_logits: np.ndarray,
    *,
    steps: int = 2400,
    batch_size: int = 128,
    eta: float = 0.3,
    lr: float = 0.005,
    m_period: int = 200,
    explore_eps: float = 0.2,
    seed: int = 0,
) -> np.ndarray:
    M = jnp.asarray(payoff_p0, dtype=jnp.float32)
    A = M.shape[0]
    cfg = RNaDConfig(
        eta=eta,
        gamma=1.0,
        rho_bar=1.0,
        c_bar=1.0,
        neurd_beta=5.0,
        neurd_clip_adv=100.0,
        critic_coef=1.0,
        belief_coef=0.0,
        tau=0.05,
        m_period=m_period,
        lr=lr,
        critic_lr=0.1,
        weight_decay=0.0,
        max_grad_norm=5.0,
        critic_max_grad_norm=5.0,
        explore_eps=explore_eps,
    )
    dummy_cfg = BattleNetConfig(d_model=1, critic_d_model=1, critic_history_mode="none")
    state = _make_tabular_state(init_logits)
    legal_bat = jnp.ones((1, batch_size, 2, A), dtype=jnp.bool_)
    legal_prev = jnp.zeros((1, batch_size, 2, 60), dtype=jnp.bool_)
    st_idx_t = jnp.zeros((1, batch_size, 2), dtype=jnp.int32)
    st_idx_last = jnp.zeros((batch_size, 2), dtype=jnp.int32)
    done = jnp.ones((1, batch_size), dtype=jnp.bool_)
    phase = jnp.ones((1, batch_size), dtype=jnp.int32)
    needs = jnp.ones((1, batch_size, 2), dtype=jnp.bool_)

    def _step(carry: Tuple[RNaDState, jax.Array], _: Any) -> Tuple[Tuple[RNaDState, jax.Array], None]:
        st, key = carry
        key, k0, k1 = jax.random.split(key, 3)
        pi = jax.nn.softmax(st.params["actor"]["bat_logits"], axis=-1)
        mu = (1.0 - explore_eps) * pi + explore_eps / float(A)
        log_mu = jnp.log(jnp.maximum(mu, 1e-12))

        a0 = jax.random.categorical(k0, log_mu[0], shape=(batch_size,))
        a1 = jax.random.categorical(k1, log_mu[1], shape=(batch_size,))
        acts = jnp.stack([a0, a1], axis=-1)[None, ...]
        behav_lp = jnp.stack([log_mu[0][a0], log_mu[1][a1]], axis=-1)[None, ...]
        r0 = M[a0, a1]
        rewards = jnp.stack([r0, -r0], axis=-1)[None, ...]

        batch = RolloutBatch(
            obs={"battle_mask": legal_bat, "preview_mask_60": legal_prev},
            priv_obs={"state_idx": st_idx_t},
            last_priv_obs={"state_idx": st_idx_last},
            actions=acts.astype(jnp.int32),
            behav_log_probs=behav_lp,
            rewards=rewards,
            done=done,
            phase=phase,
            needs_action=needs,
        )
        new_st, _ = rnad_update(
            st,
            batch,
            None,  # type: ignore[arg-type]
            dummy_cfg,
            cfg,
            actor_scan_fn=_tabular_actor_scan,
            critic_scan_fn=_tabular_critic_scan,
            critic_step_fn=_tabular_critic_step,
        )
        return (new_st, key), None

    (final_state, _), _ = jax.jit(
        lambda st, k: jax.lax.scan(_step, (st, k), None, length=steps)
    )(state, jax.random.PRNGKey(seed))
    return np.asarray(jax.nn.softmax(final_state.params["actor"]["bat_logits"], axis=-1))


# ---------------------------------------------------------------------------
# Batch 0/1/2 Tests
# ---------------------------------------------------------------------------


def test_curated_team_pools_and_eval_baseline(tmp_path: Path) -> None:
    env = pokax.make("champions_singles_regmd")
    train_teams = load_team_dir(default_teams_dir("regmd_train"))
    eval_teams = load_team_dir(default_teams_dir("regmd_eval"))
    assert len(train_teams) >= 28
    assert len(eval_teams) >= 10
    assert set(train_teams).isdisjoint(eval_teams)
    for pool in (train_teams, eval_teams):
        assert any("Ability: Illusion" in tm for tm in pool)

    for tm in train_teams + eval_teams:
        env.reset(tm, tm, seed=0)

    cand = SplitActor(RandomPreviewActor(canonical_60_only=True), MaxDamageBattleActor())
    res1 = evaluate_agent(env, cand, eval_teams, max_pairs=2)
    res2 = evaluate_agent(env, cand, eval_teams, max_pairs=2)
    assert res1 == res2
    assert res1["Random"]["total_games"] == 4
    assert res1["MaxDamage"]["total_games"] == 4

    tables, vocab = build_dex_tables(env.dex)
    ncfg = BattleNetConfig(
        d_model=32, num_heads=4, num_layers=1, d_move=16, d_id_embed=8,
        critic_d_model=32, critic_num_heads=4, critic_num_layers=1, critic_history_mode="gru",
    )
    meta_cfg = {
        "d_model": 32, "num_heads": 4, "num_layers": 1, "d_move": 16, "d_id_embed": 8,
        "critic_d_model": 32, "critic_num_heads": 4, "critic_num_layers": 1,
        "critic_history_mode": "gru",
    }
    ckpts = []
    for i in range(2):
        st = init_rnad_state(jax.random.PRNGKey(50 + i), vocab, ncfg, num_envs=1)
        p = tmp_path / f"ckpt_{i}.npz"
        save_rnad_checkpoint(p, st, metadata={"net_cfg": meta_cfg})
        ckpts.append(p)
    league = evaluate_checkpoint_league(env, ckpts, eval_teams, max_pairs=2)
    assert league["win_rate_matrix"][0][1] + league["win_rate_matrix"][1][0] == 1.0


def test_rnad_update_rps_last_iterate_converges_to_nash() -> None:
    payoff = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=np.float32)
    init_logits = np.array([[1.5, -1.5, 0.0], [-1.2, 1.4, -0.2]], dtype=np.float32)
    final_pi = _run_matrix_game_rnad(
        payoff, init_logits, steps=2400, batch_size=128, eta=0.3, lr=0.005, m_period=200, seed=1
    )
    nash = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
    np.testing.assert_allclose(final_pi[0], nash, atol=0.04)
    np.testing.assert_allclose(final_pi[1], nash, atol=0.04)


def test_rnad_update_biased_rps_last_iterate_converges_to_nash() -> None:
    payoff = np.array([[0.0, -3.0, 1.0], [3.0, 0.0, -2.0], [-1.0, 2.0, 0.0]], dtype=np.float32)
    init_logits = np.array([[1.5, 0.5, -1.5], [-1.0, 1.5, -0.5]], dtype=np.float32)
    final_pi = _run_matrix_game_rnad(
        payoff, init_logits, steps=4800, batch_size=128, eta=0.5, lr=0.005, m_period=400, seed=2
    )
    nash = np.array([1.0 / 3.0, 1.0 / 6.0, 0.5], dtype=np.float32)
    np.testing.assert_allclose(final_pi[0], nash, atol=0.04)
    np.testing.assert_allclose(final_pi[1], nash, atol=0.04)


def test_two_step_preview_to_battle_rnad_converges_to_nash() -> None:
    """Step 0 (`phase=0`, Team Preview 3 legal of 60) -> Step 1 (`phase=1`, single action, terminal reward).

    Verifies V-trace (`gamma=1.0`) propagates battle rewards back through Team Preview step 0 and
    that the Preview head's LAST ITERATE converges to the exact Biased-RPS Nash equilibrium!
    """
    M = jnp.array([[0.0, -3.0, 1.0], [3.0, 0.0, -2.0], [-1.0, 2.0, 0.0]], dtype=jnp.float32)
    nash = np.array([1.0 / 3.0, 1.0 / 6.0, 0.5], dtype=np.float32)
    bs = 128
    explore_eps = 0.2
    cfg = RNaDConfig(
        eta=0.5,
        gamma=1.0,
        rho_bar=1.0,
        c_bar=1.0,
        neurd_beta=5.0,
        neurd_clip_adv=100.0,
        critic_coef=1.0,
        belief_coef=0.0,
        preview_loss_coef=1.0,
        preview_norm_adv=False,
        tau=0.05,
        m_period=400,
        lr=0.005,
        critic_lr=0.1,
        weight_decay=0.0,
        max_grad_norm=5.0,
        critic_max_grad_norm=5.0,
        preview_explore_eps=explore_eps,
    )
    dummy_cfg = BattleNetConfig(d_model=1, critic_d_model=1, critic_history_mode="none")
    prev_init = np.full((2, 60), -10.0, dtype=np.float32)
    prev_init[0, :3] = [1.5, 0.5, -1.5]
    prev_init[1, :3] = [-1.0, 1.5, -0.5]
    state = _make_tabular_state(np.zeros((2, 1), dtype=np.float32), prev_init)

    legal_prev = jnp.zeros((2, bs, 2, 60), dtype=jnp.bool_)
    legal_prev = legal_prev.at[0, :, :, :3].set(True)
    legal_bat = jnp.ones((2, bs, 2, 1), dtype=jnp.bool_)
    st_idx_t = jnp.stack([jnp.zeros((bs, 2), dtype=jnp.int32), jnp.ones((bs, 2), dtype=jnp.int32)], axis=0)
    st_idx_last = jnp.ones((bs, 2), dtype=jnp.int32)
    phase = jnp.stack([jnp.zeros((bs,), dtype=jnp.int32), jnp.ones((bs,), dtype=jnp.int32)], axis=0)
    done = jnp.stack([jnp.zeros((bs,), dtype=jnp.bool_), jnp.ones((bs,), dtype=jnp.bool_)], axis=0)
    needs = jnp.ones((2, bs, 2), dtype=jnp.bool_)

    def _step(carry: Tuple[RNaDState, jax.Array], _: Any) -> Tuple[Tuple[RNaDState, jax.Array], None]:
        st, key = carry
        key, k0, k1 = jax.random.split(key, 3)
        pi = jax.nn.softmax(st.params["actor"]["prev_logits"][:, :3], axis=-1)
        mu = (1.0 - explore_eps) * pi + explore_eps / 3.0
        log_mu = jnp.log(jnp.maximum(mu, 1e-12))

        p0 = jax.random.categorical(k0, log_mu[0], shape=(bs,))
        p1 = jax.random.categorical(k1, log_mu[1], shape=(bs,))
        acts = jnp.stack([jnp.stack([p0, p1], axis=-1), jnp.zeros((bs, 2), dtype=jnp.int32)], axis=0)
        lp_t0 = jnp.stack([log_mu[0][p0], log_mu[1][p1]], axis=-1)
        behav_lp = jnp.stack([lp_t0, jnp.zeros((bs, 2), dtype=jnp.float32)], axis=0)
        r0 = M[p0, p1]
        rewards = jnp.stack([jnp.zeros((bs, 2), dtype=jnp.float32), jnp.stack([r0, -r0], axis=-1)], axis=0)

        batch = RolloutBatch(
            obs={"battle_mask": legal_bat, "preview_mask_60": legal_prev},
            priv_obs={"state_idx": st_idx_t},
            last_priv_obs={"state_idx": st_idx_last},
            actions=acts.astype(jnp.int32),
            behav_log_probs=behav_lp,
            rewards=rewards,
            done=done,
            phase=phase,
            needs_action=needs,
        )
        new_st, _ = rnad_update(
            st, batch, None, dummy_cfg, cfg,  # type: ignore[arg-type]
            actor_scan_fn=_tabular_actor_scan,
            critic_scan_fn=_tabular_critic_scan,
            critic_step_fn=_tabular_critic_step,
        )
        return (new_st, key), None

    (final_st, _), _ = jax.jit(
        lambda s, k: jax.lax.scan(_step, (s, k), None, length=4800)
    )(state, jax.random.PRNGKey(2))
    pi_prev = np.asarray(jax.nn.softmax(final_st.params["actor"]["prev_logits"][:, :3], axis=-1))
    np.testing.assert_allclose(pi_prev[0], nash, atol=0.04)
    np.testing.assert_allclose(pi_prev[1], nash, atol=0.04)


def test_rnad_update_force_switch_and_single_legal_action_zero_grad() -> None:
    state = _make_tabular_state(np.array([[0.4, -0.4, 0.0], [0.2, 0.1, -0.3]], dtype=np.float32))
    orig_p1 = np.asarray(state.params["actor"]["bat_logits"][1]).copy()
    cfg = RNaDConfig(eta=0.2, belief_coef=0.0, weight_decay=0.0, lr=0.1, m_period=100)
    dummy_cfg = BattleNetConfig(d_model=1, critic_d_model=1, critic_history_mode="none")

    batch_fs = RolloutBatch(
        obs={
            "battle_mask": jnp.ones((1, 2, 2, 3), dtype=jnp.bool_),
            "preview_mask_60": jnp.zeros((1, 2, 2, 60), dtype=jnp.bool_),
        },
        priv_obs={"state_idx": jnp.zeros((1, 2, 2), dtype=jnp.int32)},
        last_priv_obs={"state_idx": jnp.zeros((2, 2), dtype=jnp.int32)},
        actions=jnp.array([[[0, 0], [1, 0]]], dtype=jnp.int32),
        behav_log_probs=jnp.full((1, 2, 2), -np.log(3.0), dtype=jnp.float32),
        rewards=jnp.array([[[1.0, -1.0], [-1.0, 1.0]]], dtype=jnp.float32),
        done=jnp.ones((1, 2), dtype=jnp.bool_),
        phase=jnp.full((1, 2), 2, dtype=jnp.int32),
        needs_action=jnp.array([[[True, False], [True, False]]], dtype=jnp.bool_),
    )
    st_fs, _ = rnad_update(
        state, batch_fs, None, dummy_cfg, cfg,  # type: ignore[arg-type]
        actor_scan_fn=_tabular_actor_scan, critic_scan_fn=_tabular_critic_scan, critic_step_fn=_tabular_critic_step,
    )
    assert not np.allclose(
        np.asarray(st_fs.params["actor"]["bat_logits"][0]),
        np.asarray(state.params["actor"]["bat_logits"][0]),
    )
    np.testing.assert_array_equal(np.asarray(st_fs.params["actor"]["bat_logits"][1]), orig_p1)

    single_mask = jnp.array([[[[True, False, False], [False, True, False]]]], dtype=jnp.bool_)
    batch_1 = RolloutBatch(
        obs={
            "battle_mask": single_mask,
            "preview_mask_60": jnp.zeros((1, 1, 2, 60), dtype=jnp.bool_),
        },
        priv_obs={"state_idx": jnp.zeros((1, 1, 2), dtype=jnp.int32)},
        last_priv_obs={"state_idx": jnp.zeros((1, 2), dtype=jnp.int32)},
        actions=jnp.array([[[0, 1]]], dtype=jnp.int32),
        behav_log_probs=jnp.zeros((1, 1, 2), dtype=jnp.float32),
        rewards=jnp.array([[[1.0, -1.0]]], dtype=jnp.float32),
        done=jnp.ones((1, 1), dtype=jnp.bool_),
        phase=jnp.ones((1, 1), dtype=jnp.int32),
        needs_action=jnp.ones((1, 1, 2), dtype=jnp.bool_),
    )
    st_1, m_1 = rnad_update(
        state, batch_1, None, dummy_cfg, cfg,  # type: ignore[arg-type]
        actor_scan_fn=_tabular_actor_scan, critic_scan_fn=_tabular_critic_scan, critic_step_fn=_tabular_critic_step,
    )
    assert float(m_1["loss_neurd"]) == 0.0
    assert float(m_1["actor_grad_norm"]) <= 1.001e-6
    np.testing.assert_array_equal(
        np.asarray(st_1.params["actor"]["bat_logits"]), np.asarray(state.params["actor"]["bat_logits"])
    )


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

    oob_ids = jnp.asarray([0, -1, vocab.species_vocab + 99], dtype=jnp.int32)
    np.testing.assert_array_equal(np.asarray(embed(tables.species_features, oob_ids)), 0.0)


def test_obs_schema_v2_semantics() -> None:
    import pokax._core as core

    assert OBS_SCHEMA_VERSION == core.OBS_SCHEMA_VERSION == 3
    env = pokax.make("champions_singles_regmd")
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=7)
    env.step((0, 0))  # Lead switch-in, Turn 1
    ob0 = env.observe(0)
    assert ob0["pokemon_entities"].shape == (2, 6, 52)
    assert ob0["pokemon_ids"].shape == (2, 6, 4)
    assert ob0["event_ids"].shape == (64, 4) and ob0["event_ids"].dtype == np.int32
    assert ob0["event_feats"].shape == (64, 8) and ob0["event_feats"].dtype == np.float32

    # f[7] = stats_known: 1.0 for own mons, 0.0 for CTS opponent mons (and f[28..34] zeroed for opp!)
    assert np.all(ob0["pokemon_entities"][0, :, 7] == 1.0)
    assert np.all(ob0["pokemon_entities"][1, :, 7] == 0.0)
    assert np.all(ob0["pokemon_entities"][1, :, 28:34] == 0.0)

    # Newest-first event ordering: Turn 1 (type=1) should be at index 0 ahead of Switch (type=2)
    assert int(ob0["event_ids"][0, 0]) == 1
    assert int(ob0["event_ids"][1, 0]) == 2
    assert int(ob0["event_ids"][2, 0]) == 2

    # Step Turn 1 with move 0 on both sides -> last_move_id, turns_on_field, active_move_actions, consecutive_same_move
    # Leads switched in at turn=0, so at turn=2 `turns_on_field = 2`.
    env.step((0, 0))
    ob1 = env.observe(0)
    assert ob1["pokemon_ids"][0, 0, 3] > 0
    assert ob1["pokemon_ids"][1, 0, 3] > 0
    assert ob1["pokemon_entities"][0, 0, 49] == pytest.approx(2.0 / 5.0)
    assert ob1["pokemon_entities"][0, 0, 50] == pytest.approx(1.0 / 4.0)
    assert ob1["pokemon_entities"][0, 0, 51] == pytest.approx(1.0 / 4.0)

    # Regression: self-fainting moves (BattleEngine emits Faint before Move, Showdown emits Move before Faint)
    from pokax.singles_63.observation import decode_single_obs

    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=7)
    tr = core.Tracker(env.dex, 0)
    for ev_json in env.engine.drain_pkai_json(0):
        tr.update(ev_json)
    env.step((0, 0))
    for ev_json in env.engine.drain_pkai_json(0):
        tr.update(ev_json)
    tr.update('{"type":"faint","side":1,"slot":0,"mon_id":0}')
    tr.update(
        '{"type":"move","side":1,"slot":0,"mon_id":0,"move":"explosion","spread":false,"failed":false}'
    )
    ob_faint = decode_single_obs(tr.observe_raw())
    assert int(ob_faint["pokemon_ids"][1, 0, 3]) == 0
    assert np.all(ob_faint["pokemon_entities"][1, 0, 49:52] == 0.0)
    assert int(ob_faint["event_ids"][0, 0]) == 5
    exp_id = int(ob_faint["event_ids"][0, 3])
    assert exp_id > 0 and exp_id in set(ob_faint["move_ids"][1, 0].tolist())


def test_battle_and_preview_permutation_equivariance() -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=7)
    env.step((0, 0))
    env.step((0, 0))  # populate REAL non-empty Move / Damage / Switch events!
    obs = env.observe(0)
    assert int(np.sum(obs["event_ids"][:, 0] > 0)) >= 4

    jax_obs = {
        k: jnp.asarray(obs[k])
        for k in (
            "global", "pokemon_entities", "pokemon_ids", "move_entities",
            "move_ids", "move_physics", "event_ids", "event_feats", "battle_mask",
        )
    }

    cfg = BattleNetConfig(d_model=64, num_heads=4, num_layers=2, d_move=32, d_id_embed=8)
    state = init_rnad_state(jax.random.PRNGKey(0), vocab, cfg, num_envs=1)
    carry = init_carry((), cfg)
    raw0, _, prev0, carry0, belief0 = actor_step(state.params["actor"], carry, jax_obs, tables, cfg)

    perm_own = np.array([3, 0, 5, 1, 4, 2], dtype=np.int32)
    perm_opp = np.array([2, 5, 0, 4, 1, 3], dtype=np.int32)
    inv_own = np.argsort(perm_own)
    inv_opp = np.argsort(perm_opp)

    # Remap event_ids mon_slot (1..6) consistently with perm_own / perm_opp (NON-ZERO event history!)
    ev_ids_p = np.asarray(obs["event_ids"]).copy()
    for k in range(ev_ids_p.shape[0]):
        side = int(ev_ids_p[k, 1])
        slot = int(ev_ids_p[k, 2])
        if side == 1 and slot > 0:
            ev_ids_p[k, 2] = int(inv_own[slot - 1]) + 1
        elif side == 2 and slot > 0:
            ev_ids_p[k, 2] = int(inv_opp[slot - 1]) + 1

    obs_p = dict(jax_obs)
    obs_p["pokemon_entities"] = jnp.stack(
        [jax_obs["pokemon_entities"][0][perm_own], jax_obs["pokemon_entities"][1][perm_opp]], axis=0
    )
    obs_p["pokemon_ids"] = jnp.stack(
        [jax_obs["pokemon_ids"][0][perm_own], jax_obs["pokemon_ids"][1][perm_opp]], axis=0
    )
    obs_p["move_entities"] = jnp.stack(
        [jax_obs["move_entities"][0][perm_own], jax_obs["move_entities"][1][perm_opp]], axis=0
    )
    obs_p["move_ids"] = jnp.stack(
        [jax_obs["move_ids"][0][perm_own], jax_obs["move_ids"][1][perm_opp]], axis=0
    )
    obs_p["event_ids"] = jnp.asarray(ev_ids_p)
    obs_p["battle_mask"] = jax_obs["battle_mask"].at[8:14].set(jax_obs["battle_mask"][8:14][perm_own])

    raw_p, _, prev_p, carry_p, belief_p = actor_step(state.params["actor"], carry, obs_p, tables, cfg)

    np.testing.assert_allclose(np.asarray(raw_p[:8]), np.asarray(raw0[:8]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(raw_p[14:]), np.asarray(raw0[14:]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(carry_p), np.asarray(carry0), atol=1e-5)
    np.testing.assert_allclose(np.asarray(raw_p[8:14]), np.asarray(raw0[8:14][perm_own]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(belief_p["speed"]), np.asarray(belief0["speed"][perm_opp]), atol=1e-5)

    canon_lookup = {
        (PREVIEW_ORDERS[int(fi)][0], tuple(sorted(PREVIEW_ORDERS[int(fi)][1:]))): ci
        for ci, fi in enumerate(CANONICAL_60_INDICES)
    }
    perm_prev_idx = []
    for fi in CANONICAL_60_INDICES:
        lead, b1, b2 = PREVIEW_ORDERS[int(fi)]
        new_lead = int(inv_own[lead])
        new_back = tuple(sorted((int(inv_own[b1]), int(inv_own[b2]))))
        perm_prev_idx.append(canon_lookup[(new_lead, new_back)])
    np.testing.assert_allclose(np.asarray(prev_p)[perm_prev_idx], np.asarray(prev0), atol=1e-5)


def _build_edge_batch(env: Any, T: int = 4, B: int = 2) -> RolloutBatch:
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=9)
    env.step((0, 0))
    ob0, ob1 = env.observe(0), env.observe(1)
    pr0, pr1 = env.observe_privileged(0), env.observe_privileged(1)

    cts_keys = (
        "global", "pokemon_entities", "pokemon_ids", "move_entities",
        "move_ids", "move_physics", "event_ids", "event_feats", "battle_mask",
    )
    priv_keys = (
        "global", "pokemon_entities", "pokemon_ids", "move_entities",
        "move_ids", "move_physics", "event_ids", "event_feats",
    )

    def _tile_tb(o0: dict, o1: dict, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
        out = {}
        for k in keys:
            pair = np.stack([o0[k], o1[k]], axis=0)
            out[k] = np.broadcast_to(pair[None, None, ...], (T, B, *pair.shape)).copy()
        return out

    obs_np = _tile_tb(ob0, ob1, cts_keys)
    priv_np = _tile_tb(pr0, pr1, priv_keys)
    pmask_60 = np.zeros((T, B, 2, 60), dtype=np.bool_)
    pmask_60[0] = True
    obs_np["preview_mask_60"] = pmask_60

    obs_np["battle_mask"][0] = False
    obs_np["battle_mask"][1, :, 0] = False
    obs_np["battle_mask"][1, :, 0, 0] = True
    obs_np["battle_mask"][2, :, 1] = False
    obs_np["battle_mask"][2, :, 1, 15] = True

    phase = np.array([[0, 0], [1, 1], [2, 2], [1, 1]], dtype=np.int32)
    needs = np.ones((T, B, 2), dtype=np.bool_)
    needs[2, :, 1] = False
    actions = np.zeros((T, B, 2), dtype=np.int32)
    actions[0] = 3
    actions[2, :, 1] = 15
    behav_lp = np.full((T, B, 2), -0.5, dtype=np.float32)
    behav_lp[0] = -np.log(60.0)
    behav_lp[1, :, 0] = 0.0
    behav_lp[2, :, 1] = 0.0
    rewards = np.zeros((T, B, 2), dtype=np.float32)
    rewards[3, :, 0] = 1.0
    rewards[3, :, 1] = -1.0
    done = np.zeros((T, B), dtype=np.bool_)
    done[3] = True

    return RolloutBatch(
        obs={k: jnp.asarray(v) for k, v in obs_np.items()},
        priv_obs={k: jnp.asarray(v) for k, v in priv_np.items()},
        last_priv_obs={k: jnp.asarray(v[-1]) for k, v in priv_np.items()},
        actions=jnp.asarray(actions),
        behav_log_probs=jnp.asarray(behav_lp),
        rewards=jnp.asarray(rewards),
        done=jnp.asarray(done),
        phase=jnp.asarray(phase),
        needs_action=jnp.asarray(needs),
    )


@pytest.mark.parametrize("critic_mode", ["none", "gru", "actor_carry"])
def test_critic_history_modes_and_actor_isolation(critic_mode: str) -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(
        d_model=32, num_heads=4, num_layers=1, d_move=16, d_id_embed=8,
        critic_d_model=32, critic_num_heads=4, critic_num_layers=1,
        critic_history_mode=critic_mode,
    )
    state = init_rnad_state(jax.random.PRNGKey(11), vocab, cfg, num_envs=2)
    batch = _build_edge_batch(env, T=4, B=2)

    st_a, met = rnad_update(state, batch, tables, cfg, RNaDConfig(eta=0.2, critic_coef=0.5, m_period=10))
    st_b, _ = rnad_update(state, batch, tables, cfg, RNaDConfig(eta=0.2, critic_coef=1000.0, m_period=10))
    for mk, mv in met.items():
        assert np.isfinite(float(mv)), f"Non-finite metric {mk}={mv} for mode={critic_mode}"

    # Zero critic->actor gradient leakage even in `actor_carry` mode!
    for l1, l2 in zip(
        jax.tree_util.tree_leaves(st_a.params["actor"]),
        jax.tree_util.tree_leaves(st_b.params["actor"]),
    ):
        np.testing.assert_array_equal(np.asarray(l1), np.asarray(l2))

    if critic_mode == "gru":
        # `done=True` at t=3 MUST reset critic carries cleanly to 0.0
        np.testing.assert_array_equal(np.asarray(st_a.carry_critic), 0.0)
        # With `done=False`, critic carry must update non-trivially
        batch_nd = batch._replace(done=jnp.zeros_like(batch.done))
        st_nd, _ = rnad_update(state, batch_nd, tables, cfg, RNaDConfig(eta=0.2, m_period=10))
        assert not np.allclose(np.asarray(st_nd.carry_critic), np.asarray(init_critic_carry((2, 2), cfg)))


def test_rnad_edge_masks_carry_continuation_and_anchor_rotation() -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(
        d_model=32, num_heads=4, num_layers=2, d_move=16, d_id_embed=8,
        critic_d_model=32, critic_num_heads=4, critic_num_layers=2, critic_history_mode="gru",
    )
    rnad_cfg = RNaDConfig(eta=0.2, m_period=3, lr=1e-3, tau=0.1)
    state = init_rnad_state(jax.random.PRNGKey(1), vocab, cfg, num_envs=2)
    assert count_params(state.params["actor"]) > 0
    assert count_params(state.params["critic"]) > 0

    batch = _build_edge_batch(env, T=4, B=2)

    h_init = jnp.ones((2, 2, cfg.d_model), dtype=jnp.float32) * 0.25
    _, _, _, _, h_preview = actor_scan(
        state.params["actor"], h_init,
        {k: v[0:1] for k, v in batch.obs.items()},
        jnp.zeros((1, 2), dtype=jnp.bool_),
        jnp.zeros((1, 2), dtype=jnp.int32),
        jnp.ones((1, 2, 2), dtype=jnp.bool_),
        tables, cfg,
    )
    np.testing.assert_array_equal(np.asarray(h_preview), np.asarray(h_init))

    _, _, _, _, h_wait = actor_scan(
        state.params["actor"], h_init,
        {k: v[2:3] for k, v in batch.obs.items()},
        jnp.zeros((1, 2), dtype=jnp.bool_),
        jnp.full((1, 2), 2, dtype=jnp.int32),
        jnp.array([[[True, False], [True, False]]], dtype=jnp.bool_),
        tables, cfg,
    )
    assert not np.allclose(np.asarray(h_wait[:, 0]), np.asarray(h_init[:, 0]))
    np.testing.assert_array_equal(np.asarray(h_wait[:, 1]), np.asarray(h_init[:, 1]))

    jit_upd = jax.jit(lambda st, b: rnad_update(st, b, tables, cfg, rnad_cfg))
    orig_prev_w = np.asarray(state.params_prev["actor"]["move_head"]["w"]).copy()
    for step_i in (1, 2):
        state, metrics = jit_upd(state, batch)
        assert int(state.step) == step_i and int(state.m_step) == 0
        for mk, mv in metrics.items():
            assert np.isfinite(float(mv)), f"Non-finite metric {mk}={mv}"
    state, metrics = jit_upd(state, batch)
    assert int(state.step) == 3 and int(state.m_step) == 1
    np.testing.assert_allclose(
        np.asarray(state.params_prev["actor"]["move_head"]["w"]),
        np.asarray(state.params_target["actor"]["move_head"]["w"]),
        atol=1e-7,
    )
    np.testing.assert_array_equal(np.asarray(state.params_prev_["actor"]["move_head"]["w"]), orig_prev_w)


def test_full_checkpoint_resume_and_schema_validation(tmp_path: Path) -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(
        d_model=32, num_heads=4, num_layers=1, d_move=16, d_id_embed=8,
        critic_d_model=32, critic_num_heads=4, critic_num_layers=1, critic_history_mode="gru",
    )
    rnad_cfg = RNaDConfig(eta=0.2, m_period=3, lr=1e-3, tau=0.1)
    batch = _build_edge_batch(env, T=4, B=2)
    jit_upd = jax.jit(lambda st, b: rnad_update(st, b, tables, cfg, rnad_cfg))

    st_full = init_rnad_state(jax.random.PRNGKey(7), vocab, cfg, num_envs=2)
    for _ in range(5):
        st_full, _ = jit_upd(st_full, batch)

    st_res = init_rnad_state(jax.random.PRNGKey(7), vocab, cfg, num_envs=2)
    for _ in range(2):
        st_res, _ = jit_upd(st_res, batch)
    ckpt = tmp_path / "full_rnad.npz"
    save_rnad_checkpoint(ckpt, st_res, metadata={"net_cfg": {
        "d_model": 32, "num_heads": 4, "num_layers": 1, "d_move": 16, "d_id_embed": 8,
        "critic_d_model": 32, "critic_num_heads": 4, "critic_num_layers": 1,
        "critic_history_mode": "gru",
    }})
    st_loaded, meta = load_rnad_checkpoint(ckpt, num_envs=2)
    assert meta["checkpoint_version"] == CHECKPOINT_VERSION
    assert meta["obs_schema_version"] == OBS_SCHEMA_VERSION
    with pytest.raises(ValueError, match="obs_schema_version"):
        load_rnad_checkpoint(ckpt, num_envs=2, require_schema_version=OBS_SCHEMA_VERSION + 99)

    for _ in range(3):
        st_loaded, _ = jit_upd(st_loaded, batch)

    for field_name in ("params", "params_target", "params_prev", "params_prev_", "opt_actor", "opt_critic"):
        for a, b in zip(
            jax.tree_util.tree_leaves(getattr(st_full, field_name)),
            jax.tree_util.tree_leaves(getattr(st_loaded, field_name)),
        ):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6, rtol=1e-6)


def test_actor_only_export_and_loading(tmp_path: Path) -> None:
    env = pokax.make("champions_singles_regmd")
    _, vocab = build_dex_tables(env.dex)
    net_cfg_dict = {
        "d_model": 32,
        "num_heads": 4,
        "num_layers": 1,
        "d_move": 16,
        "d_id_embed": 8,
        "critic_d_model": 32,
        "critic_num_heads": 4,
        "critic_num_layers": 1,
        "critic_history_mode": "gru",
    }
    cfg = BattleNetConfig(**net_cfg_dict)
    st = init_rnad_state(jax.random.PRNGKey(13), vocab, cfg, num_envs=1)
    full_ckpt = tmp_path / "full.npz"
    slim_ckpt = tmp_path / "slim.actor.npz"
    save_rnad_checkpoint(full_ckpt, st, metadata={"net_cfg": net_cfg_dict})

    export_actor_checkpoint(full_ckpt, slim_ckpt, use_target=True)
    assert slim_ckpt.stat().st_size < full_ckpt.stat().st_size

    with np.load(slim_ckpt, allow_pickle=False) as z:
        keys = set(z.files)
        assert all(k == "__meta_json__" or k.startswith("actor/") for k in keys)

    actor_params, meta = load_actor_checkpoint(slim_ckpt)
    assert meta["checkpoint_format"] == INFERENCE_CHECKPOINT_FORMAT
    assert meta["obs_schema_version"] == OBS_SCHEMA_VERSION
    for a, b in zip(
        jax.tree_util.tree_leaves(st.params_target["actor"]),
        jax.tree_util.tree_leaves(actor_params),
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    with pytest.raises(ValueError, match="obs_schema_version"):
        load_actor_checkpoint(slim_ckpt, require_schema_version=OBS_SCHEMA_VERSION + 99)

    actor_full = make_actor_from_checkpoint(full_ckpt, env, greedy=True)
    actor_slim = make_actor_from_checkpoint(slim_ckpt, env, greedy=True)
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=5)
    obs = env.observe(0)
    assert actor_slim(obs, np.random.default_rng(0)) == actor_full(obs, np.random.default_rng(0))


@pytest.mark.parametrize("ordered", [False, True])
def test_unified_rnad_actor_isolation_and_runner(ordered) -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    train_teams = load_team_dir(default_teams_dir("regmd_train"))[:4]
    cfg = BattleNetConfig(
        ordered_preview=ordered,
        d_model=32, num_heads=4, num_layers=1, d_move=16, d_id_embed=8,
        critic_d_model=32, critic_num_heads=4, critic_num_layers=1, critic_history_mode="gru",
    )
    rnad_cfg = RNaDConfig(eta=0.2, m_period=10, lr=3e-4)
    st = init_rnad_state(jax.random.PRNGKey(99), vocab, cfg, num_envs=8)

    shared = RNaDActor(st.params["actor"], tables, cfg, greedy=False)
    arena = Arena(env)
    r_shared = arena.play_match((shared, shared), (TEAM_PARITY_1, TEAM_PARITY_2), seed=42)
    r_sep = arena.play_match((shared.clone(), shared.clone()), (TEAM_PARITY_1, TEAM_PARITY_2), seed=42)
    assert r_shared == r_sep

    # An ordered actor can select a reversed bench even when it is the only option.
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=2)
    p_obs = env.observe(0)
    if ordered:
        p_obs["preview_mask"] = np.arange(120) == 119
    pick = shared(p_obs, np.random.default_rng(0))
    assert pick == 119 if ordered else 0 <= pick < 120 and bool(CANONICAL_60_MASK[pick])

    # Double-buffered rollout + unified update
    jit_upd = jax.jit(lambda s, b: rnad_update(s, b, tables, cfg, rnad_cfg))
    runner = DoubleBufferedVecRunner(
        train_teams, num_envs=8, horizon=16, net_cfg=cfg, dex_tables=tables, seed=77, num_buffers=2, dex=env.dex
    )
    key = jax.random.PRNGKey(123)
    try:
        for _ in range(3):
            batch, key = runner.collect_rollout(st.params["actor"], key, explore_eps=0.1)
            st, met = jit_upd(st, batch)
            assert np.isfinite(float(met["loss_total"]))
    finally:
        runner.close()


def test_ps_bridge_imprison_retry_and_shadowtag_alignment() -> None:
    env = pokax.make("champions_singles_regmd")
    team_imprison = """\
Farigiraf @ Leftovers
Ability: Armor Tail
Level: 50
EVs: 32 HP / 32 Def / 2 SpA
Bold Nature
- Imprison
- Shadow Ball
- Hyper Voice
- Protect

Heatran @ Air Balloon
Ability: Flash Fire
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Flamethrower
- Flash Cannon
- Earth Power
- Protect

Garchomp @ Focus Sash
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Rock Slide
- Swords Dance

Dragonite @ Lum Berry
Ability: Multiscale
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Extreme Speed
- Earthquake
- Dragon Claw
- Dragon Dance

Rotom-Wash @ Sitrus Berry
Ability: Levitate
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Bold Nature
- Hydro Pump
- Volt Switch
- Will-O-Wisp
- Protect

Scizor @ Choice Band
Ability: Technician
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Bullet Punch
- U-turn
- Close Combat
- Knock Off
"""
    team_target = """\
Gholdengo @ Life Orb
Ability: Good as Gold
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Shadow Ball
- Make It Rain
- Thunderbolt
- Recover

Garchomp @ Focus Sash
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Rock Slide
- Swords Dance

Dragonite @ Lum Berry
Ability: Multiscale
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Extreme Speed
- Earthquake
- Dragon Claw
- Dragon Dance

Heatran @ Air Balloon
Ability: Flash Fire
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Flamethrower
- Flash Cannon
- Earth Power
- Protect

Rotom-Wash @ Sitrus Berry
Ability: Levitate
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Bold Nature
- Hydro Pump
- Volt Switch
- Will-O-Wisp
- Protect

Scizor @ Choice Band
Ability: Technician
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Bullet Punch
- U-turn
- Close Combat
- Knock Off
"""

    class _ImprisonP1Actor:
        def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
            if obs["phase"] == 0:
                return 0
            mask = np.asarray(obs["battle_mask"], dtype=np.bool_)
            turn = int(round(float(obs["global"][0]) * 50.0))
            if turn == 1 and mask[0]:
                return 0
            return int(np.flatnonzero(mask)[0])

    class _StatefulShadowBallP2Actor:
        def __init__(self) -> None:
            self.step_count = 0
            self.retried_after_mask = False

        def reset(self) -> None:
            self.step_count = 0

        def snapshot_state(self) -> int:
            return self.step_count

        def restore_state(self, state: int) -> None:
            self.step_count = state
            self.retried_after_mask = True

        def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
            if obs["phase"] == 0:
                return 0
            self.step_count += 1
            mask = np.asarray(obs["battle_mask"], dtype=np.bool_)
            if mask[0]:
                return 0
            return int(np.flatnonzero(mask)[0])

    p2_actor = _StatefulShadowBallP2Actor()
    with ShowdownRefClient() as client:
        res = run_pkai_match_on_showdown(
            client, env.dex, (_ImprisonP1Actor(), p2_actor), (team_imprison, team_target),
            battle_id="imprison_retry_test", seed=12,
        )
        assert res["ended"] is True and p2_actor.retried_after_mask is True

    team_gengar = (default_teams_dir("regmd_train") / "05_mega_gengar_trap.txt").read_text(encoding="utf-8")
    team_zard = (default_teams_dir("regmd_train") / "01_sun_zardy_offense.txt").read_text(encoding="utf-8")
    env.reset(team_gengar, team_zard, seed=3)
    env.step((0, 0))
    env.step((4, 0))
    ob_p2 = env.observe(1)
    ob_p2_unmasked = dict(ob_p2)
    m_open = np.asarray(ob_p2["battle_mask"]).copy()
    m_open[8:14] = True
    ob_p2_unmasked["battle_mask"] = m_open
    aligned = _align_deployment_mask(ob_p2_unmasked, "gen9championsbssregmd")
    assert not np.any(aligned["battle_mask"][8:14])
    ob_p2_fs = dict(ob_p2_unmasked)
    ob_p2_fs["phase"] = 2
    assert np.all(_align_deployment_mask(ob_p2_fs, "gen9championsbssregmd")["battle_mask"][8:14])


def test_ps_server_bot_unavailable_choice_retry_and_non_choice_error() -> None:
    env = pokax.make("champions_singles_regmd")
    events_seen = []

    class _TrackingActor:
        def __init__(self) -> None:
            self.counter = 0

        def reset(self) -> None:
            self.counter = 0

        def clone(self) -> "_TrackingActor":
            return _TrackingActor()

        def snapshot_state(self) -> int:
            return self.counter

        def restore_state(self, state: int) -> None:
            self.counter = state
            events_seen.append("restored")

        def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
            self.counter += 1
            mask = np.asarray(obs["battle_mask"], dtype=np.bool_)
            choice = int(np.flatnonzero(mask)[0])
            events_seen.append(("pick", self.counter, choice))
            return choice

    class _FakeWS:
        def __init__(self) -> None:
            self.sent = []

        async def send_text(self, msg: str) -> None:
            self.sent.append(msg)

    async def _run() -> None:
        bot = ShowdownServerBot("BotRetry", _TrackingActor(), TEAM_PARITY_1, dex=env.dex, seed=1)
        ws = _FakeWS()
        rooms: Dict[str, Any] = {}
        completed = []
        req_t1 = {
            "active": [
                {
                    "moves": [
                        {"move": "Flamethrower", "id": "flamethrower", "pp": 24, "maxpp": 24, "target": "normal", "disabled": False},
                        {"move": "Dragon Claw", "id": "dragonclaw", "pp": 24, "maxpp": 24, "target": "normal", "disabled": False},
                    ]
                }
            ],
            "side": {
                "name": "BotRetry", "id": "p1",
                "pokemon": [
                    {"ident": "p1: Charizard", "details": "Charizard, L50, M", "condition": "153/153", "active": True,
                     "stats": {"atk": 90, "def": 98, "spa": 161, "spd": 105, "spe": 167},
                     "moves": ["flamethrower", "dragonclaw"], "baseAbility": "blaze", "item": "charizarditey"},
                ],
            },
            "rqid": 2,
        }
        await bot._handle_battle_chunk(
            ws, "battle-test-1",
            [
                "|player|p1|BotRetry|1|", "|player|p2|Opp|1|",
                "|switch|p1a: Charizard|Charizard, L50, M|153/153",
                "|switch|p2a: Heatran|Heatran, L50, M|100/100",
                "|turn|1", "|error|Non-fatal server notice", f"|request|{json.dumps(req_t1)}",
            ],
            rooms, completed,
        )
        assert len(ws.sent) == 1 and "move 1" in ws.sent[0]
        await bot._handle_battle_chunk(
            ws, "battle-test-1", ["|error|[Unavailable choice] Can't move: Flamethrower is disabled"], rooms, completed
        )
        assert len(ws.sent) == 1
        await bot._handle_battle_chunk(ws, "battle-test-1", [f"|request|{json.dumps(req_t1)}"], rooms, completed)
        assert len(ws.sent) == 2 and "move 2" in ws.sent[1]
        assert events_seen == [("pick", 1, 0), "restored", ("pick", 1, 1)]

    asyncio.run(_run())


def test_verify_replays_script_on_real_showdown_log(tmp_path: Path) -> None:
    scripts_dir = str((Path(__file__).resolve().parent.parent / "scripts"))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from verify_replays import audit_replay

    env = pokax.make("champions_singles_regmd")
    with ShowdownRefClient() as client:
        res = run_pkai_match_on_showdown(
            client, env.dex,
            (SplitActor(RandomPreviewActor(), MaxDamageBattleActor()), SplitActor(RandomPreviewActor(), RandomBattleActor())),
            (TEAM_PARITY_1, TEAM_PARITY_2),
            battle_id="verify_replay_test", seed=42,
        )
        assert res["ended"] is True

    public_lines = [
        "|player|p1|Alice|1|", "|player|p2|Bob|1|", "|teamsize|p1|6", "|teamsize|p2|6",
        "|gen|9", "|tier|[Gen 9] Champions BSS Reg M-D",
        "|poke|p1|Charizard, L50, M|", "|poke|p1|Garchomp, L50, M|", "|poke|p1|Incineroar, L50, M|",
        "|poke|p1|Gholdengo, L50|", "|poke|p1|Dragonite, L50, M|", "|poke|p1|Rotom-Wash, L50|",
        "|poke|p2|Kangaskhan, L50, F|", "|poke|p2|Pelipper, L50, M|", "|poke|p2|Basculegion, L50, M|",
        "|poke|p2|Heatran, L50, M|", "|poke|p2|Rillaboom, L50, M|", "|poke|p2|Sneasler, L50, M|",
        "|teampreview|3", "|start",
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
    report = audit_replay(env.dex, "gen9championsbssregmd-sample", "gen9championsbssregmd", public_lines, export_dir=tmp_path / "exported")
    assert report["ok"] is True and report["events"] >= 10
    assert len(read_pkai_jsonl(report["exported"])) == report["events"]


@pytest.mark.parametrize("species", ["Zoroark", "Zoroark-Hisui"])
def test_ordered_preview_illusion_pool(tmp_path, species):
    from pokax.singles_63.action import encode_preview_order
    from scripts.validate_teams import validate_split

    env = pokax.make("champions_singles_regmd")
    rest = load_team_dir(default_teams_dir("regmd_train"))[0].split("\n\n", 1)[1]
    team = f"{species}\nAbility: Illusion\nEVs: 32 SpA / 32 Spe\nTimid Nature\n- Dark Pulse\n- U-turn\n\n{rest}"
    (tmp_path / "team.txt").write_text(team)
    with ShowdownRefClient() as client:
        _, errors, _ = validate_split(tmp_path, client, env)
    assert not errors
    seen = []
    for reserves in [(1, 2), (2, 1)]:
        env.reset(team, team, official=True)
        env.submit_choice(0, encode_preview_order((0, *reserves)))
        env.submit_choice(1, 0)
        seen.append(next(ev["species"] for ev in env.drain_pkai_events(1)
                         if ev["type"] == "switch" and ev["side"] == 0))
    assert seen == ["incineroar", "garchomp"]


# ---------------------------------------------------------------------------
# Field-Time Transformer (FTT) Architecture Tests
# ---------------------------------------------------------------------------


def _make_synthetic_ftt_traj(env: Any, T: int, B: int, seed: int = 123) -> Dict[str, jnp.ndarray]:
    """Collect a real multi-step `(T, B, 2, ...)` observation trajectory with varied observations."""
    rng = np.random.default_rng(seed)
    cts_keys = (
        "global",
        "pokemon_entities",
        "pokemon_ids",
        "move_entities",
        "move_ids",
        "move_physics",
        "event_ids",
        "event_feats",
        "battle_mask",
        "preview_mask",
    )
    steps = []
    for _ in range(T):
        b_obs = []
        for b in range(B):
            env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=int(rng.integers(1, 100_000)))
            env.step((0, 0))
            for _ in range(int(rng.integers(1, 4))):
                o0, o1 = env.observe(0), env.observe(1)
                m0 = np.flatnonzero(o0["battle_mask"])
                m1 = np.flatnonzero(o1["battle_mask"])
                a0 = int(rng.choice(m0)) if len(m0) else 15
                a1 = int(rng.choice(m1)) if len(m1) else 15
                res = env.step((a0, a1))
                if res.terminated:
                    break
            b_obs.append((env.observe(0), env.observe(1)))
        steps.append(b_obs)

    out: Dict[str, jnp.ndarray] = {}
    for k in cts_keys:
        arr = np.stack(
            [np.stack([np.stack([steps[t][b][0][k], steps[t][b][1][k]], axis=0) for b in range(B)], axis=0) for t in range(T)],
            axis=0,
        )
        out[k] = jnp.asarray(arr)
    return out


@pytest.mark.parametrize(
    ("topology", "event_mode", "window", "kv_dtype", "atol"),
    [
        ("v1", "legacy_xattn", 4, "float32", 1e-5),
        ("v2", "legacy_xattn", 4, "float32", 1e-5),
        ("v2", "delta_route", 4, "float32", 1e-5),
        ("v2", "delta_route+xattn", 4, "float32", 1e-5),
        ("v2", "delta_route", 1, "float32", 1e-5),
        ("v2", "delta_route", 4, "bfloat16", 5e-3),
    ],
)
def test_ftt_step_vs_chunk_exact_equivalence(
    topology: str, event_mode: str, window: int, kv_dtype: str, atol: float
) -> None:
    """Verify time-parallel `actor_scan` matches step-by-step KV-cache `actor_step` exactly."""
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(
        arch="ftt",
        ftt_topology=topology,
        ftt_event_mode=event_mode,
        ordered_preview=True,
        d_model=48,
        num_heads=4,
        num_layers=2,
        d_move=24,
        d_id_embed=8,
        ftt_window=window,
        ftt_attn_dim=32,  # 2*d/3 style projection width
        ftt_kv_dtype=kv_dtype,
        critic_d_model=48,
        critic_num_heads=4,
        critic_num_layers=1,
        critic_history_mode="actor_carry",
    )
    params = init_rnad_state(jax.random.PRNGKey(11), vocab, cfg, num_envs=2).params["actor"]

    # Warm up cache with 3 steps so `init_cache` is non-empty before the chunk!
    warm_obs = _make_synthetic_ftt_traj(env, T=3, B=2, seed=101)
    init_cache = init_carry((2, 2), cfg)
    assert isinstance(init_cache, FTTCache)
    assert init_cache.k.shape[3] == (15 if topology == "v2" else 13)
    for t in range(3):
        ob_t = {k: v[t] for k, v in warm_obs.items()}
        upd_t = jnp.asarray([[True, t != 1], [True, True]], dtype=jnp.bool_)
        _, _, _, init_cache, _ = actor_step(params, init_cache, ob_t, tables, cfg, update_carry_mask=upd_t)

    # Chunk of length T=9 (> window) with preview, asymmetric force-switch, mid-chunk & end done
    T = 9
    traj_obs = _make_synthetic_ftt_traj(env, T=T, B=2, seed=202)
    traj_phase = jnp.asarray(
        [
            [1, 1],
            [2, 1],
            [1, 1],  # env 0 done here
            [0, 1],  # env 0 preview after reset
            [1, 2],
            [1, 1],
            [2, 1],
            [1, 1],  # env 1 done here
            [1, 0],  # env 0 done at final step T-1
        ],
        dtype=jnp.int32,
    )
    traj_needs = jnp.asarray(
        [
            [[True, True], [True, True]],
            [[True, False], [True, True]],
            [[True, True], [True, True]],
            [[True, True], [True, True]],
            [[True, True], [False, True]],
            [[True, True], [True, True]],
            [[False, True], [True, True]],
            [[True, True], [True, True]],
            [[True, True], [True, True]],
        ],
        dtype=jnp.bool_,
    )
    traj_done = jnp.asarray(
        [
            [False, False],
            [False, False],
            [True, False],
            [False, False],
            [False, False],
            [False, False],
            [False, False],
            [False, True],
            [True, False],
        ],
        dtype=jnp.bool_,
    )

    bat_chunk, prev_chunk, bel_chunk, sum_chunk, cache_chunk = actor_scan(
        params, init_cache, traj_obs, traj_done, traj_phase, traj_needs, tables, cfg
    )
    assert isinstance(cache_chunk, FTTCache)
    assert sum_chunk.shape == (T, 2, 2, cfg.d_model)

    # Reference: sequential step-by-step `actor_step` + `reset_carry`
    cur_cache = init_cache
    step_bats, step_prevs, step_bels = [], [], []
    for t in range(T):
        ob_t = {k: v[t] for k, v in traj_obs.items()}
        upd_t = (traj_phase[t] != 0)[:, None] & traj_needs[t]
        b_t, _, p_t, post_cache, bel_t = actor_step(
            params, cur_cache, ob_t, tables, cfg, update_carry_mask=upd_t
        )
        step_bats.append(b_t)
        step_prevs.append(p_t)
        step_bels.append(bel_t)
        cur_cache = reset_carry(post_cache, traj_done[t])

    bat_step = jnp.stack(step_bats, axis=0)
    prev_step = jnp.stack(step_prevs, axis=0)
    np.testing.assert_allclose(np.asarray(bat_chunk), np.asarray(bat_step), atol=atol)
    np.testing.assert_allclose(np.asarray(prev_chunk), np.asarray(prev_step), atol=atol)
    for bk in bel_chunk:
        bel_step_k = jnp.stack([b[bk] for b in step_bels], axis=0)
        np.testing.assert_allclose(np.asarray(bel_chunk[bk]), np.asarray(bel_step_k), atol=atol)

    np.testing.assert_array_equal(np.asarray(cache_chunk.valid), np.asarray(cur_cache.valid))
    np.testing.assert_array_equal(np.asarray(cache_chunk.pos), np.asarray(cur_cache.pos))
    np.testing.assert_array_equal(np.asarray(cache_chunk.step_pos), np.asarray(cur_cache.step_pos))
    np.testing.assert_allclose(
        np.asarray(cache_chunk.k, dtype=np.float32),
        np.asarray(cur_cache.k, dtype=np.float32),
        atol=atol,
    )
    np.testing.assert_allclose(
        np.asarray(cache_chunk.v, dtype=np.float32),
        np.asarray(cur_cache.v, dtype=np.float32),
        atol=atol,
    )


@pytest.mark.parametrize("topology", ["v1", "v2"])
def test_ftt_episode_boundary_isolation(topology: str) -> None:
    """Verify FTT temporal attention never leaks information across `done=True` boundaries."""
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(
        arch="ftt",
        ftt_topology=topology,
        ordered_preview=True,
        d_model=48,
        num_heads=4,
        num_layers=2,
        d_move=24,
        d_id_embed=8,
        ftt_window=8,
        critic_d_model=48,
        critic_num_heads=4,
        critic_num_layers=1,
        critic_history_mode="none",
    )
    params = init_rnad_state(jax.random.PRNGKey(22), vocab, cfg, num_envs=2).params["actor"]
    init_cache = init_carry((2, 2), cfg)

    T = 6
    traj_obs = _make_synthetic_ftt_traj(env, T=T, B=2, seed=303)
    traj_phase = jnp.ones((T, 2), dtype=jnp.int32)
    traj_needs = jnp.ones((T, 2, 2), dtype=jnp.bool_)
    # Env 0 resets after t=2; Env 1 never resets
    traj_done = jnp.zeros((T, 2), dtype=jnp.bool_).at[2, 0].set(True)

    bat0, _, bel0, _, _ = actor_scan(
        params, init_cache, traj_obs, traj_done, traj_phase, traj_needs, tables, cfg
    )

    # Perturb observations on t <= 2 for both envs
    traj_obs_pert = dict(traj_obs)
    traj_obs_pert["global"] = traj_obs["global"].at[:3].add(5.0)
    traj_obs_pert["pokemon_entities"] = traj_obs["pokemon_entities"].at[:3, ..., 6].set(0.123)

    bat1, _, bel1, _, _ = actor_scan(
        params, init_cache, traj_obs_pert, traj_done, traj_phase, traj_needs, tables, cfg
    )

    # Env 0 after reset (t >= 3): STRICTLY zero difference (zero cross-episode leakage)
    np.testing.assert_array_equal(np.asarray(bat1[3:, 0]), np.asarray(bat0[3:, 0]))
    np.testing.assert_array_equal(np.asarray(bel1["speed"][3:, 0]), np.asarray(bel0["speed"][3:, 0]))

    # Env 1 without reset (t >= 3): MUST change (proving temporal attention uses history)
    max_diff_env1 = float(np.max(np.abs(np.asarray(bat1[3:, 1]) - np.asarray(bat0[3:, 1]))))
    assert max_diff_env1 > 1e-4, f"Expected FTT temporal history sensitivity, got {max_diff_env1}"


@pytest.mark.parametrize(
    ("topology", "event_mode"),
    [("v1", "legacy_xattn"), ("v2", "legacy_xattn"), ("v2", "delta_route"), ("v2", "delta_route+xattn")],
)
def test_ftt_multi_step_permutation_equivariance(topology: str, event_mode: str) -> None:
    """Verify FTT preserves strict Pokémon-slot permutation equivariance across multi-turn history."""
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=19)
    env.step((0, 0))

    cts_keys = (
        "global",
        "pokemon_entities",
        "pokemon_ids",
        "move_entities",
        "move_ids",
        "move_physics",
        "event_ids",
        "event_feats",
        "battle_mask",
    )
    obs_seq = []
    for _ in range(3):
        o0, o1 = env.observe(0), env.observe(1)
        m0 = np.flatnonzero(o0["battle_mask"])
        m1 = np.flatnonzero(o1["battle_mask"])
        env.step((int(m0[0]), int(m1[0])))
        obs_seq.append(env.observe(0))

    cfg = BattleNetConfig(
        arch="ftt",
        ftt_topology=topology,
        ftt_event_mode=event_mode,
        ordered_preview=True,
        d_model=48,
        num_heads=4,
        num_layers=2,
        d_move=24,
        d_id_embed=8,
        ftt_window=8,
        critic_d_model=48,
        critic_num_heads=4,
        critic_num_layers=1,
        critic_history_mode="actor_carry",
    )
    params = init_rnad_state(jax.random.PRNGKey(33), vocab, cfg, num_envs=1).params["actor"]

    perm_own = np.array([4, 1, 5, 0, 3, 2], dtype=np.int32)
    perm_opp = np.array([2, 0, 5, 3, 1, 4], dtype=np.int32)
    inv_own = np.argsort(perm_own)
    inv_opp = np.argsort(perm_opp)

    def _permute_obs(ob: Dict[str, Any]) -> Dict[str, jnp.ndarray]:
        jo = {k: jnp.asarray(ob[k]) for k in cts_keys}
        ev_p = np.asarray(ob["event_ids"]).copy()
        for k in range(ev_p.shape[0]):
            side, slot = int(ev_p[k, 1]), int(ev_p[k, 2])
            if side == 1 and slot > 0:
                ev_p[k, 2] = int(inv_own[slot - 1]) + 1
            elif side == 2 and slot > 0:
                ev_p[k, 2] = int(inv_opp[slot - 1]) + 1
        out = dict(jo)
        out["pokemon_entities"] = jnp.stack(
            [jo["pokemon_entities"][0][perm_own], jo["pokemon_entities"][1][perm_opp]], axis=0
        )
        out["pokemon_ids"] = jnp.stack(
            [jo["pokemon_ids"][0][perm_own], jo["pokemon_ids"][1][perm_opp]], axis=0
        )
        out["move_entities"] = jnp.stack(
            [jo["move_entities"][0][perm_own], jo["move_entities"][1][perm_opp]], axis=0
        )
        out["move_ids"] = jnp.stack(
            [jo["move_ids"][0][perm_own], jo["move_ids"][1][perm_opp]], axis=0
        )
        out["event_ids"] = jnp.asarray(ev_p)
        out["battle_mask"] = jo["battle_mask"].at[8:14].set(jo["battle_mask"][8:14][perm_own])
        return out

    c_orig = init_carry((), cfg)
    c_perm = init_carry((), cfg)
    for ob in obs_seq:
        jo = {k: jnp.asarray(ob[k]) for k in cts_keys}
        jp = _permute_obs(ob)
        raw0, _, prev0, c_orig, bel0 = actor_step(params, c_orig, jo, tables, cfg)
        raw_p, _, prev_p, c_perm, bel_p = actor_step(params, c_perm, jp, tables, cfg)

    np.testing.assert_allclose(np.asarray(raw_p[:8]), np.asarray(raw0[:8]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(raw_p[14:]), np.asarray(raw0[14:]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(raw_p[8:14]), np.asarray(raw0[8:14][perm_own]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(bel_p["speed"]), np.asarray(bel0["speed"][perm_opp]), atol=1e-5)

    ordered_lookup = {PREVIEW_ORDERS[i]: i for i in range(len(PREVIEW_ORDERS))}
    perm_prev_idx = [
        ordered_lookup[(int(inv_own[a]), int(inv_own[b]), int(inv_own[c]))]
        for (a, b, c) in PREVIEW_ORDERS
    ]
    np.testing.assert_allclose(np.asarray(prev_p)[perm_prev_idx], np.asarray(prev0), atol=1e-5)


@pytest.mark.parametrize("staging", ["host", "device"])
def test_ftt_rnad_runner_checkpoint_and_snapshot(tmp_path: Path, staging: str) -> None:
    """End-to-end FTT v2 R-NaD rollout + update + anchor rotation + checkpoint export + rollback."""
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(
        arch="ftt",
        ftt_topology="v2",
        ordered_preview=True,
        d_model=48,
        num_heads=4,
        num_layers=2,
        d_move=24,
        d_id_embed=8,
        ftt_window=8,
        ftt_kv_dtype="bfloat16" if staging == "device" else "float32",
        critic_d_model=48,
        critic_num_heads=4,
        critic_num_layers=1,
        critic_history_mode="actor_carry",
    )
    rnad_cfg = RNaDConfig(m_period=2, lr=3e-4)
    state = init_rnad_state(jax.random.PRNGKey(44), vocab, cfg, num_envs=4)
    assert isinstance(state.carry_online, FTTCache)

    runner = DoubleBufferedVecRunner(
        [TEAM_PARITY_1, TEAM_PARITY_2],
        num_envs=4,
        horizon=6,
        net_cfg=cfg,
        dex_tables=tables,
        seed=5,
        num_buffers=2,
        dex=env.dex,
        rollout_staging=staging,
    )
    try:
        key = jax.random.PRNGKey(6)
        for _ in range(2):  # crosses m_period=2 anchor rotation
            batch, key = runner.collect_rollout(state.params["actor"], key)
            state, metrics = rnad_update(state, batch, tables, cfg, rnad_cfg)
            for mk, mv in metrics.items():
                assert np.isfinite(float(mv)), f"Non-finite metric {mk}={mv}"
        assert int(state.m_step) == 1
    finally:
        runner.close()

    # Full checkpoint save/load + slim actor_only export/load
    full_path = save_rnad_checkpoint(
        tmp_path / f"ftt_{staging}.npz",
        state,
        metadata={"net_cfg": cfg.__dict__},
    )
    restored, meta = load_rnad_checkpoint(full_path, num_envs=4)
    assert isinstance(restored.carry_online, FTTCache)
    assert meta["net_cfg"]["arch"] == "ftt"

    slim_path = export_actor_checkpoint(full_path, tmp_path / f"ftt_{staging}_actor.npz")
    actor = make_actor_from_checkpoint(slim_path, env, greedy=True)
    assert isinstance(actor.carry, FTTCache)

    # Test RNaDActor snapshot/restore rollback parity
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=77)
    rng = np.random.default_rng(0)
    a_prev = actor(env.observe(0), rng)
    env.step((a_prev, 0))
    obs_turn = env.observe(0)
    snap = actor.snapshot_state()
    a1 = actor(obs_turn, rng)
    actor.restore_state(snap)
    a2 = actor(obs_turn, rng)
    assert a1 == a2


def test_ftt_v2_no_dead_params_and_side_matchup_sensitivity() -> None:
    """Verify every M1 v2 actor parameter receives gradient and side/matchup fields affect logits."""
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(
        arch="ftt",
        ftt_topology="v2",
        ordered_preview=True,
        d_model=48,
        num_heads=4,
        num_layers=2,
        d_move=24,
        d_id_embed=8,
        ftt_window=4,
        critic_d_model=48,
        critic_num_heads=4,
        critic_num_layers=1,
        critic_history_mode="actor_carry",
    )
    actor_params = init_rnad_state(jax.random.PRNGKey(55), vocab, cfg, num_envs=1).params["actor"]
    assert "global_proj" not in actor_params["trunk"]

    traj_obs = _make_synthetic_ftt_traj(env, T=3, B=1, seed=505)
    traj_phase = jnp.ones((3, 1), dtype=jnp.int32)
    traj_needs = jnp.ones((3, 1, 2), dtype=jnp.bool_)
    traj_done = jnp.zeros((3, 1), dtype=jnp.bool_)
    init_c = init_carry((1, 2), cfg)

    def _loss(p: Dict[str, Any]) -> jnp.ndarray:
        bat, prev, bel, summaries, _ = actor_scan(
            p, init_c, traj_obs, traj_done, traj_phase, traj_needs, tables, cfg
        )
        return (
            jnp.mean(bat * bat)
            + jnp.mean(prev * prev)
            + jnp.mean(summaries * summaries)
            + sum(jnp.mean(v * v) for v in bel.values())
        )

    grads = jax.grad(_loss)(actor_params)
    # Every non-embedding-pad weight matrix and coupling layer must receive non-zero gradient.
    for path, g in jax.tree_util.tree_leaves_with_path(grads):
        key_str = "/".join(str(p) for p in path)
        assert float(jnp.max(jnp.abs(g))) > 0.0, f"Dead parameter in FTT v2: {key_str}"

    # Perturbing own_side [20:32] and opp_side [32:44] must affect battle logits
    bat0, _, _, _, _ = actor_scan(
        actor_params, init_c, traj_obs, traj_done, traj_phase, traj_needs, tables, cfg
    )
    obs_side = dict(traj_obs)
    obs_side["global"] = traj_obs["global"].at[..., 21].set(1.0).at[..., 33].set(1.0)
    bat1, _, _, _, _ = actor_scan(
        actor_params, init_c, obs_side, traj_done, traj_phase, traj_needs, tables, cfg
    )
    assert float(jnp.max(jnp.abs(bat1 - bat0))) > 1e-4


@pytest.mark.parametrize("event_mode", ["delta_route", "delta_route+xattn"])
def test_ftt_m2_delta_event_invariance_order_and_grads(event_mode: str) -> None:
    """Verify M2 stale-event invariance (`delta_route`), intra-turn move-order sensitivity, and zero dead params."""
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(
        arch="ftt",
        ftt_topology="v2",
        ftt_event_mode=event_mode,
        ordered_preview=True,
        d_model=48,
        num_heads=4,
        num_layers=2,
        d_move=24,
        d_id_embed=8,
        ftt_window=4,
        critic_d_model=48,
        critic_num_heads=4,
        critic_num_layers=1,
        critic_history_mode="actor_carry",
    )
    actor_params = init_rnad_state(jax.random.PRNGKey(66), vocab, cfg, num_envs=1).params["actor"]
    if event_mode == "delta_route":
        assert "event_xattn" not in actor_params["trunk"]

    # Build a single battle obs with explicit delta events (idx 0,1 at turn_age=0.1) and stale event (idx 18 at turn_age=0.3)
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=21)
    env.step((0, 0))
    env.step((0, 0))
    raw_obs = env.observe(0)
    cts_keys = (
        "global",
        "pokemon_entities",
        "pokemon_ids",
        "move_entities",
        "move_ids",
        "move_physics",
        "event_ids",
        "event_feats",
        "battle_mask",
    )
    ev_ids = np.zeros((64, 4), dtype=np.int32)
    ev_feats = np.zeros((64, 8), dtype=np.float32)
    # idx 0 (newest delta): opp slot 1 used move 10 at turn_age=0.1
    ev_ids[0] = [5, 2, 1, 10]
    ev_feats[0] = [0.04, 0.10, 0.8, -0.2, 0.0, 0.5, 0.0, 0.0]
    # idx 1 (earlier delta): own slot 1 used move 20 at turn_age=0.1
    ev_ids[1] = [5, 1, 1, 20]
    ev_feats[1] = [0.04, 0.10, 0.9, -0.1, 0.0, 1.0, 0.0, 0.0]
    # idx 18 (stale event, turn_age=0.3 -> >= 2 turns old)
    ev_ids[18] = [6, 2, 2, 15]
    ev_feats[18] = [0.02, 0.30, 0.5, -0.5, 0.0, 0.5, 0.0, 0.0]

    obs0 = {k: jnp.asarray(raw_obs[k]) for k in cts_keys}
    obs0["global"] = obs0["global"].at[21].set(1.0)  # activate a side condition so side_field_proj/w is exercised
    obs0["event_ids"] = jnp.asarray(ev_ids)
    obs0["event_feats"] = jnp.asarray(ev_feats)
    c0 = init_carry((), cfg)

    bat0, _, prev0, _, bel0 = actor_step(actor_params, c0, obs0, tables, cfg)

    # 1. Stale event (turn_age >= 0.2, idx 18) perturbation: STRICTLY 0.0 difference in delta_route (and delta_route+xattn since xattn caps at 16!)
    ev_ids_stale = ev_ids.copy()
    ev_feats_stale = ev_feats.copy()
    ev_ids_stale[18] = [8, 1, 3, 40]
    ev_feats_stale[18] = [0.02, 0.40, 0.0, -1.0, 0.5, 1.0, 1.0, 1.0]
    obs_stale = dict(obs0, event_ids=jnp.asarray(ev_ids_stale), event_feats=jnp.asarray(ev_feats_stale))
    bat_s, _, prev_s, _, bel_s = actor_step(actor_params, c0, obs_stale, tables, cfg)
    np.testing.assert_array_equal(np.asarray(bat_s), np.asarray(bat0))
    np.testing.assert_array_equal(np.asarray(prev_s), np.asarray(prev0))
    np.testing.assert_array_equal(np.asarray(bel_s["speed"]), np.asarray(bel0["speed"]))

    # 2. Swapping intra-turn move order (idx 0 <-> idx 1): MUST change logits & speed belief!
    ev_ids_swap = ev_ids.copy()
    ev_feats_swap = ev_feats.copy()
    ev_ids_swap[0], ev_ids_swap[1] = ev_ids[1].copy(), ev_ids[0].copy()
    ev_feats_swap[0], ev_feats_swap[1] = ev_feats[1].copy(), ev_feats[0].copy()
    obs_swap = dict(obs0, event_ids=jnp.asarray(ev_ids_swap), event_feats=jnp.asarray(ev_feats_swap))
    bat_w, _, _, _, bel_w = actor_step(actor_params, c0, obs_swap, tables, cfg)
    assert float(jnp.max(jnp.abs(bat_w - bat0))) > 1e-4
    assert float(jnp.max(jnp.abs(bel_w["speed"] - bel0["speed"]))) > 1e-4

    # 3. Every actor parameter leaf receives non-zero gradient across 2 steps (populated KV cache)
    def _loss(p: Dict[str, Any]) -> jnp.ndarray:
        _, _, _, c1, _ = actor_step(p, c0, obs0, tables, cfg)
        b, _, pr, _, bel = actor_step(p, c1, obs_swap, tables, cfg)
        return jnp.mean(b * b) + jnp.mean(pr * pr) + sum(jnp.mean(v * v) for v in bel.values())

    grads = jax.grad(_loss)(actor_params)
    for path, g in jax.tree_util.tree_leaves_with_path(grads):
        key_str = "/".join(str(p) for p in path)
        assert float(jnp.max(jnp.abs(g))) > 0.0, f"Dead parameter in M2 ({event_mode}): {key_str}"
