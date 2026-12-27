"""Tests for Batch 0 & 1 of the pure-JAX R-NaD stack:
- Curated Reg M-D train/eval team pools & fixed-seed evaluation baseline
- Direct `rnad_update` convergence tests on RPS & Biased RPS (last iterate -> exact Nash!)
- Asymmetric ForceSwitch gradient isolation & single-legal-action zero-gradient checks
- GRU carry mask `(phase != 0) & needs_action` & learner-side carry continuation
- Separate actor/critic AdamW optimizers
- Full resumable checkpoint save/load exactness
- `RNaDBattleActor` reset & multi-seat isolation
- `ps_bridge` Imprison `[Unavailable choice]` retry, non-choice error tolerance & Mega Gengar Shadow Tag alignment
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

import pokax
from pokax.arena import Arena, SplitActor
from pokax.common.constants import default_teams_dir
from pokax.common.ps_bridge import (
    ShowdownRefClient,
    ShowdownServerBot,
    _align_deployment_mask,
    run_pkai_match_on_showdown,
)
from pokax.pkai import read_pkai_jsonl
from pokax.rl import (
    CHECKPOINT_VERSION,
    BattleNetConfig,
    DoubleBufferedVecRunner,
    PreviewNetConfig,
    PreviewPolicyActor,
    RNaDBattleActor,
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
    init_carry,
    init_preview_params,
    init_rnad_state,
    load_rnad_checkpoint,
    load_team_dir,
    preview_forward,
    preview_update_step,
    rnad_update,
    save_rnad_checkpoint,
)
from pokax.rl.nn import embed
from pokax.singles_63.constants import CANONICAL_60_MASK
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
) -> Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray], jnp.ndarray]:
    """Minimal tabular logits `(2, A)` actor compatible with `rnad_update` directly."""
    logits = actor_params["logits"]  # (2, A)
    T, B, _, A = traj_obs["battle_mask"].shape
    raw = jnp.broadcast_to(logits[None, None, :, :], (T, B, 2, A))
    masked = jnp.where(traj_obs["battle_mask"], raw, -1e9)
    return raw, masked, {}, init_h


def _tabular_critic_forward(
    critic_params: Dict[str, Any],
    priv_obs: Dict[str, jnp.ndarray],
    dex: Any,
    net_cfg: BattleNetConfig,
) -> jnp.ndarray:
    """Minimal tabular state-value `(2,)` critic compatible with `rnad_update` directly."""
    v = critic_params["v"]  # (2,)
    lead = priv_obs["dummy"].shape[:-2]
    return jnp.broadcast_to(v, (*lead, 2))


def _make_tabular_state(init_logits: np.ndarray) -> RNaDState:
    logits = jnp.asarray(init_logits, dtype=jnp.float32)  # (2, A)
    params = {"actor": {"logits": logits}, "critic": {"v": jnp.zeros((2,), dtype=jnp.float32)}}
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
        step=jnp.asarray(0, dtype=jnp.int32),
        m_step=jnp.asarray(0, dtype=jnp.int32),
    )


def _run_matrix_game_rnad(
    payoff_p0: np.ndarray,
    init_logits: np.ndarray,
    *,
    steps: int = 800,
    batch_size: int = 64,
    eta: float = 0.2,
    lr: float = 0.05,
    m_period: int = 200,
    explore_eps: float = 0.2,
    seed: int = 0,
) -> np.ndarray:
    """Run `rnad_update` directly on a 3x3 zero-sum matrix game and return last-iterate `pi`."""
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
    dummy_cfg = BattleNetConfig(d_model=1)
    state = _make_tabular_state(init_logits)
    legal_tb2 = jnp.ones((1, batch_size, 2, A), dtype=jnp.bool_)
    dummy_t = jnp.zeros((1, batch_size, 2, 1), dtype=jnp.float32)
    dummy_last = jnp.zeros((batch_size, 2, 1), dtype=jnp.float32)
    done = jnp.ones((1, batch_size), dtype=jnp.bool_)
    phase = jnp.ones((1, batch_size), dtype=jnp.int32)
    needs = jnp.ones((1, batch_size, 2), dtype=jnp.bool_)

    def _step(carry: Tuple[RNaDState, jax.Array], _: Any) -> Tuple[Tuple[RNaDState, jax.Array], None]:
        st, key = carry
        key, k0, k1 = jax.random.split(key, 3)
        pi = jax.nn.softmax(st.params["actor"]["logits"], axis=-1)  # (2, A)
        mu = (1.0 - explore_eps) * pi + explore_eps / float(A)
        log_mu = jnp.log(jnp.maximum(mu, 1e-12))

        a0 = jax.random.categorical(k0, log_mu[0], shape=(batch_size,))
        a1 = jax.random.categorical(k1, log_mu[1], shape=(batch_size,))
        acts = jnp.stack([a0, a1], axis=-1)[None, ...]  # (1, B, 2)
        lp0 = log_mu[0][a0]
        lp1 = log_mu[1][a1]
        behav_lp = jnp.stack([lp0, lp1], axis=-1)[None, ...]

        r0 = M[a0, a1]
        rewards = jnp.stack([r0, -r0], axis=-1)[None, ...]

        batch = RolloutBatch(
            obs={"battle_mask": legal_tb2},
            priv_obs={"dummy": dummy_t},
            last_priv_obs={"dummy": dummy_last},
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
            critic_forward_fn=_tabular_critic_forward,
        )
        return (new_st, key), None

    (final_state, _), _ = jax.jit(
        lambda st, k: jax.lax.scan(_step, (st, k), None, length=steps)
    )(state, jax.random.PRNGKey(seed))
    return np.asarray(jax.nn.softmax(final_state.params["actor"]["logits"], axis=-1))


# ---------------------------------------------------------------------------
# Batch 0 & 1 Tests
# ---------------------------------------------------------------------------


def test_curated_team_pools_and_eval_baseline(tmp_path: Path) -> None:
    env = pokax.make("champions_singles_regmd")
    train_teams = load_team_dir(default_teams_dir("regmd_train"))
    eval_teams = load_team_dir(default_teams_dir("regmd_eval"))
    assert len(train_teams) >= 20
    assert len(eval_teams) >= 6

    for tm in train_teams + eval_teams:
        assert "zoroark" not in tm.lower(), "Illusion species must be excluded for 60-action Preview"
        env.reset(tm, tm, seed=0)

    # Ensure held-out evaluation runs deterministically on fixed seeds
    cand = SplitActor(RandomPreviewActor(canonical_60_only=True), MaxDamageBattleActor())
    res1 = evaluate_agent(env, cand, eval_teams, max_pairs=2)
    res2 = evaluate_agent(env, cand, eval_teams, max_pairs=2)
    assert res1 == res2
    assert res1["Random"]["total_games"] == 4
    assert res1["MaxDamage"]["total_games"] == 4

    # Checkpoint league evaluation smoke check
    tables, vocab = build_dex_tables(env.dex)
    ncfg = BattleNetConfig(
        d_model=32, num_heads=4, num_layers=1, d_move=16, d_id_embed=8,
        critic_d_model=32, critic_num_heads=4, critic_num_layers=1,
    )
    pcfg = PreviewNetConfig(d_model=32, num_heads=4, num_layers=1, d_move=16, d_id_embed=8)
    ckpts = []
    for i in range(2):
        k1, k2 = jax.random.split(jax.random.PRNGKey(50 + i))
        st = init_rnad_state(k1, vocab, ncfg, num_envs=1)
        pp = init_preview_params(k2, vocab, pcfg)
        p = tmp_path / f"ckpt_{i}.npz"
        save_rnad_checkpoint(
            p,
            st,
            pp,
            adamw_init(pp),
            metadata={
                "net_cfg": {
                    "d_model": 32, "num_heads": 4, "num_layers": 1, "d_move": 16, "d_id_embed": 8,
                    "critic_d_model": 32, "critic_num_heads": 4, "critic_num_layers": 1,
                },
                "preview_cfg": {"d_model": 32, "num_heads": 4, "num_layers": 1, "d_move": 16, "d_id_embed": 8},
            },
        )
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
    # Payoff matrix M = [[0, -3, 1], [3, 0, -2], [-1, 2, 0]]
    # Unique symmetric Nash equilibrium: p* = [1/3, 1/6, 1/2] (since M @ p* = 0)
    payoff = np.array([[0.0, -3.0, 1.0], [3.0, 0.0, -2.0], [-1.0, 2.0, 0.0]], dtype=np.float32)
    init_logits = np.array([[1.5, 0.5, -1.5], [-1.0, 1.5, -0.5]], dtype=np.float32)
    final_pi = _run_matrix_game_rnad(
        payoff, init_logits, steps=4800, batch_size=128, eta=0.5, lr=0.005, m_period=400, seed=2
    )
    nash = np.array([1.0 / 3.0, 1.0 / 6.0, 0.5], dtype=np.float32)
    np.testing.assert_allclose(final_pi[0], nash, atol=0.04)
    np.testing.assert_allclose(final_pi[1], nash, atol=0.04)


def test_rnad_update_force_switch_and_single_legal_action_zero_grad() -> None:
    # 1. Tabular ForceSwitch: player 0 active, player 1 waiting -> ONLY player 0 updates!
    state = _make_tabular_state(np.array([[0.4, -0.4, 0.0], [0.2, 0.1, -0.3]], dtype=np.float32))
    orig_p1 = np.asarray(state.params["actor"]["logits"][1]).copy()
    cfg = RNaDConfig(eta=0.2, belief_coef=0.0, weight_decay=0.0, lr=0.1, m_period=100)
    dummy_cfg = BattleNetConfig(d_model=1)

    batch_fs = RolloutBatch(
        obs={"battle_mask": jnp.ones((1, 2, 2, 3), dtype=jnp.bool_)},
        priv_obs={"dummy": jnp.zeros((1, 2, 2, 1), dtype=jnp.float32)},
        last_priv_obs={"dummy": jnp.zeros((2, 2, 1), dtype=jnp.float32)},
        actions=jnp.array([[[0, 0], [1, 0]]], dtype=jnp.int32),
        behav_log_probs=jnp.full((1, 2, 2), -np.log(3.0), dtype=jnp.float32),
        rewards=jnp.array([[[1.0, -1.0], [-1.0, 1.0]]], dtype=jnp.float32),
        done=jnp.ones((1, 2), dtype=jnp.bool_),
        phase=jnp.full((1, 2), 2, dtype=jnp.int32),
        needs_action=jnp.array([[[True, False], [True, False]]], dtype=jnp.bool_),
    )
    st_fs, _ = rnad_update(
        state, batch_fs, None, dummy_cfg, cfg,  # type: ignore[arg-type]
        actor_scan_fn=_tabular_actor_scan, critic_forward_fn=_tabular_critic_forward,
    )
    assert not np.allclose(
        np.asarray(st_fs.params["actor"]["logits"][0]),
        np.asarray(state.params["actor"]["logits"][0]),
    )
    np.testing.assert_array_equal(np.asarray(st_fs.params["actor"]["logits"][1]), orig_p1)

    # 2. Tabular single legal action -> loss_neurd == 0.0 and ZERO actor gradient!
    single_mask = jnp.array([[[[True, False, False], [False, True, False]]]], dtype=jnp.bool_)
    batch_1 = RolloutBatch(
        obs={"battle_mask": single_mask},
        priv_obs={"dummy": jnp.zeros((1, 1, 2, 1), dtype=jnp.float32)},
        last_priv_obs={"dummy": jnp.zeros((1, 2, 1), dtype=jnp.float32)},
        actions=jnp.array([[[0, 1]]], dtype=jnp.int32),
        behav_log_probs=jnp.zeros((1, 1, 2), dtype=jnp.float32),
        rewards=jnp.array([[[1.0, -1.0]]], dtype=jnp.float32),
        done=jnp.ones((1, 1), dtype=jnp.bool_),
        phase=jnp.ones((1, 1), dtype=jnp.int32),
        needs_action=jnp.ones((1, 1, 2), dtype=jnp.bool_),
    )
    st_1, m_1 = rnad_update(
        state, batch_1, None, dummy_cfg, cfg,  # type: ignore[arg-type]
        actor_scan_fn=_tabular_actor_scan, critic_forward_fn=_tabular_critic_forward,
    )
    assert float(m_1["loss_neurd"]) == 0.0
    # `global_grad_norm` computes `sqrt(sum(g^2) + 1e-12)`, so exact-zero grads report 1e-6.
    assert float(m_1["actor_grad_norm"]) <= 1.001e-6
    np.testing.assert_array_equal(
        np.asarray(st_1.params["actor"]["logits"]), np.asarray(state.params["actor"]["logits"])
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

    np.testing.assert_array_equal(np.asarray(tables.species_features[0]), 0.0)
    np.testing.assert_array_equal(np.asarray(tables.move_features[0]), 0.0)
    np.testing.assert_array_equal(np.asarray(tables.item_features[0]), 0.0)
    np.testing.assert_array_equal(np.asarray(tables.ability_features[0]), 0.0)

    oob_ids = jnp.asarray([0, -1, vocab.species_vocab + 99], dtype=jnp.int32)
    out = embed(tables.species_features, oob_ids)
    np.testing.assert_array_equal(np.asarray(out), 0.0)


def test_battle_net_permutation_equivariance() -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=7)
    env.step((0, 0))
    obs = env.observe(0)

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
    state = init_rnad_state(jax.random.PRNGKey(0), vocab, cfg, num_envs=1)
    carry = init_carry((), cfg)
    raw0, _, carry0, belief0 = actor_step(state.params["actor"], carry, jax_obs, tables, cfg)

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

    np.testing.assert_allclose(np.asarray(raw_p[:8]), np.asarray(raw0[:8]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(raw_p[14:]), np.asarray(raw0[14:]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(carry_p), np.asarray(carry0), atol=1e-5)
    np.testing.assert_allclose(np.asarray(raw_p[8:14]), np.asarray(raw0[8:14][perm_own]), atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(belief_p["speed"]), np.asarray(belief0["speed"][perm_opp]), atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(belief_p["item"]), np.asarray(belief0["item"][perm_opp]), atol=1e-5
    )


def _build_edge_batch(env: Any, T: int = 4, B: int = 2) -> RolloutBatch:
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
            pair = np.stack([o0[k], o1[k]], axis=0)
            out[k] = np.broadcast_to(pair[None, None, ...], (T, B, *pair.shape)).copy()
        return out

    obs_np = _tile_tb(ob0, ob1, cts_keys)
    priv_np = _tile_tb(pr0, pr1, priv_keys)

    obs_np["battle_mask"][0] = False
    obs_np["battle_mask"][1, :, 0] = False
    obs_np["battle_mask"][1, :, 0, 0] = True
    obs_np["battle_mask"][2, :, 1] = False
    obs_np["battle_mask"][2, :, 1, 15] = True

    phase = np.array([[0, 0], [1, 1], [2, 2], [1, 1]], dtype=np.int32)
    needs = np.ones((T, B, 2), dtype=np.bool_)
    needs[2, :, 1] = False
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


def test_rnad_edge_masks_carry_continuation_and_separate_optimizers() -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(
        d_model=32, num_heads=4, num_layers=2, d_move=16, d_id_embed=8,
        critic_d_model=32, critic_num_heads=4, critic_num_layers=2,
    )
    rnad_cfg = RNaDConfig(eta=0.2, m_period=3, lr=1e-3, tau=0.1)
    state = init_rnad_state(jax.random.PRNGKey(1), vocab, cfg, num_envs=2)
    assert count_params(state.params["actor"]) > 0
    assert count_params(state.params["critic"]) > 0

    batch = _build_edge_batch(env, T=4, B=2)

    # 1. Verify actor_scan skips carry update on TeamPreview & waiting ForceSwitch, resets on done
    h_init = jnp.ones((2, 2, cfg.d_model), dtype=jnp.float32) * 0.25
    _, _, _, h_preview = actor_scan(
        state.params["actor"], h_init,
        {k: v[0:1] for k, v in batch.obs.items()},
        jnp.zeros((1, 2), dtype=jnp.bool_),
        jnp.zeros((1, 2), dtype=jnp.int32),
        jnp.ones((1, 2, 2), dtype=jnp.bool_),
        tables, cfg,
    )
    np.testing.assert_array_equal(np.asarray(h_preview), np.asarray(h_init))

    _, _, _, h_wait = actor_scan(
        state.params["actor"], h_init,
        {k: v[2:3] for k, v in batch.obs.items()},
        jnp.zeros((1, 2), dtype=jnp.bool_),
        jnp.full((1, 2), 2, dtype=jnp.int32),
        jnp.array([[[True, False], [True, False]]], dtype=jnp.bool_),
        tables, cfg,
    )
    assert not np.allclose(np.asarray(h_wait[:, 0]), np.asarray(h_init[:, 0]))
    np.testing.assert_array_equal(np.asarray(h_wait[:, 1]), np.asarray(h_init[:, 1]))

    # 2. Separate actor/critic optimizers: huge critic_coef MUST NOT alter actor update at all!
    st_normal, _ = rnad_update(state, batch, tables, cfg, RNaDConfig(eta=0.2, critic_coef=0.5, m_period=10))
    st_huge_c, _ = rnad_update(state, batch, tables, cfg, RNaDConfig(eta=0.2, critic_coef=1000.0, m_period=10))
    for l1, l2 in zip(
        jax.tree_util.tree_leaves(st_normal.params["actor"]),
        jax.tree_util.tree_leaves(st_huge_c.params["actor"]),
    ):
        np.testing.assert_array_equal(np.asarray(l1), np.asarray(l2))

    # 3. Single legal action & zero belief_coef on real BattleNet -> zero actor gradient!
    single_obs = dict(batch.obs)
    m_single = np.zeros_like(np.asarray(batch.obs["battle_mask"]))
    m_single[:, :, :, 0] = True
    single_obs["battle_mask"] = jnp.asarray(m_single)
    batch_s = batch._replace(
        obs=single_obs,
        actions=jnp.zeros_like(batch.actions),
        behav_log_probs=jnp.zeros_like(batch.behav_log_probs),
    )
    st_s, m_s = rnad_update(
        state, batch_s, tables, cfg, RNaDConfig(eta=0.2, belief_coef=0.0, weight_decay=0.0, m_period=10)
    )
    assert float(m_s["loss_neurd"]) == 0.0
    assert float(m_s["actor_grad_norm"]) <= 1.001e-6
    for l_orig, l_after in zip(
        jax.tree_util.tree_leaves(state.params["actor"]),
        jax.tree_util.tree_leaves(st_s.params["actor"]),
    ):
        np.testing.assert_array_equal(np.asarray(l_after), np.asarray(l_orig))

    # 4. Full BattleNet zero-NaN + anchor rotation at m_period=3
    jit_upd = jax.jit(lambda st, b: rnad_update(st, b, tables, cfg, rnad_cfg))
    orig_prev_w = np.asarray(state.params_prev["actor"]["move_head"]["w"]).copy()
    for step_i in (1, 2):
        state, metrics = jit_upd(state, batch)
        assert int(state.step) == step_i
        assert int(state.m_step) == 0
        for mk, mv in metrics.items():
            assert np.isfinite(float(mv)), f"Non-finite metric {mk}={mv} at step {step_i}"
        np.testing.assert_array_equal(
            np.asarray(state.params_prev["actor"]["move_head"]["w"]), orig_prev_w
        )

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


def test_full_checkpoint_resume_equivalence(tmp_path: Path) -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(
        d_model=32, num_heads=4, num_layers=1, d_move=16, d_id_embed=8,
        critic_d_model=32, critic_num_heads=4, critic_num_layers=1,
    )
    rnad_cfg = RNaDConfig(eta=0.2, m_period=3, lr=1e-3, tau=0.1)
    batch = _build_edge_batch(env, T=4, B=2)  # ends with done=True -> carries reset to 0 cleanly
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
    }})
    st_loaded, _, _, meta = load_rnad_checkpoint(ckpt, num_envs=2)
    assert meta["checkpoint_version"] == CHECKPOINT_VERSION
    assert int(st_loaded.step) == 2

    for _ in range(3):
        st_loaded, _ = jit_upd(st_loaded, batch)

    assert int(st_loaded.step) == int(st_full.step) == 5
    assert int(st_loaded.m_step) == int(st_full.m_step) == 1
    for field_name in ("params", "params_target", "params_prev", "params_prev_", "opt_actor", "opt_critic"):
        for a, b in zip(
            jax.tree_util.tree_leaves(getattr(st_full, field_name)),
            jax.tree_util.tree_leaves(getattr(st_loaded, field_name)),
        ):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6, rtol=1e-6)


def test_rnad_battle_actor_reset_and_multi_seat_isolation() -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    cfg = BattleNetConfig(d_model=32, num_heads=4, num_layers=1, d_move=16, d_id_embed=8)
    st = init_rnad_state(jax.random.PRNGKey(99), vocab, cfg, num_envs=1)

    shared = SplitActor(RandomPreviewActor(), RNaDBattleActor(st.params["actor"], tables, cfg, greedy=False))
    sep0 = shared.clone()
    sep1 = shared.clone()
    arena = Arena(env)

    # Playing (shared, shared) MUST match playing two independent clones identically!
    r_shared = arena.play_match((shared, shared), (TEAM_PARITY_1, TEAM_PARITY_2), seed=42)
    r_sep = arena.play_match((sep0, sep1), (TEAM_PARITY_1, TEAM_PARITY_2), seed=42)
    assert r_shared == r_sep

    # Verify Turn-1 auto-reset heuristic resets when a new Turn-1 battle arrives
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=1)
    env.step((0, 0))
    ob_t1 = env.observe(0)
    actor = RNaDBattleActor(st.params["actor"], tables, cfg, greedy=True)
    actor(ob_t1, np.random.default_rng(0))
    c_first = np.asarray(actor.carry).copy()
    # Second consecutive Turn-1 battle (same turn=1, same ev_count) MUST reset carry -> identical carry!
    actor(ob_t1, np.random.default_rng(0))
    np.testing.assert_array_equal(np.asarray(actor.carry), c_first)


def test_preview_net_training_and_policy_actor() -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    env.reset(TEAM_PARITY_1, TEAM_PARITY_2, seed=13)
    obs0 = env.observe(0)

    pcfg = PreviewNetConfig(d_model=32, num_heads=4, num_layers=2, d_move=16, d_id_embed=8)
    params = init_preview_params(jax.random.PRNGKey(2), vocab, pcfg)
    opt = adamw_init(params)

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

    actor = PreviewPolicyActor(params, tables, pcfg, greedy=False)
    pick = actor(obs0, np.random.default_rng(0))
    assert 0 <= pick < 120 and bool(CANONICAL_60_MASK[pick])


def test_double_buffered_runner_and_arena_play() -> None:
    env = pokax.make("champions_singles_regmd")
    tables, vocab = build_dex_tables(env.dex)
    train_teams = load_team_dir(default_teams_dir("regmd_train"))[:4]

    net_cfg = BattleNetConfig(
        d_model=32, num_heads=4, num_layers=2, d_move=16, d_id_embed=8,
        critic_d_model=32, critic_num_heads=4, critic_num_layers=2,
    )
    prev_cfg = PreviewNetConfig(d_model=32, num_heads=4, num_layers=2, d_move=16, d_id_embed=8)
    rnad_cfg = RNaDConfig(eta=0.2, m_period=10, lr=3e-4)

    key = jax.random.PRNGKey(123)
    key, kb, kp = jax.random.split(key, 3)
    state = init_rnad_state(kb, vocab, net_cfg, num_envs=8)
    prev_params = init_preview_params(kp, vocab, prev_cfg)

    jit_upd = jax.jit(lambda st, b: rnad_update(st, b, tables, net_cfg, rnad_cfg))
    runner = DoubleBufferedVecRunner(
        train_teams,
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
                return 0  # lead Farigiraf
            mask = np.asarray(obs["battle_mask"], dtype=np.bool_)
            # Use Imprison (slot 0) on Turn 1, then Shadow Ball (slot 1) / first legal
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
                return 0  # lead Gholdengo (has Shadow Ball in slot 0)
            self.step_count += 1
            mask = np.asarray(obs["battle_mask"], dtype=np.bool_)
            # Always prefer slot 0 (Shadow Ball) if mask allows it; after rejection it picks next legal.
            if mask[0]:
                return 0
            return int(np.flatnonzero(mask)[0])

    p2_actor = _StatefulShadowBallP2Actor()
    with ShowdownRefClient() as client:
        res = run_pkai_match_on_showdown(
            client,
            env.dex,
            (_ImprisonP1Actor(), p2_actor),
            (team_imprison, team_target),
            battle_id="imprison_retry_test",
            seed=12,
        )
        assert res["ended"] is True
        assert p2_actor.retried_after_mask is True

    # Verify Mega Gengar Shadow Tag deployment mask alignment
    team_gengar = (default_teams_dir("regmd_train") / "05_mega_gengar_trap.txt").read_text(encoding="utf-8")
    team_zard = (default_teams_dir("regmd_train") / "01_sun_zardy_offense.txt").read_text(encoding="utf-8")
    env.reset(team_gengar, team_zard, seed=3)
    env.step((0, 0))  # Gengar vs Charizard
    env.step((4, 0))  # Gengar Mega Evolves -> Shadow Tag active!
    ob_p2 = env.observe(1)
    # Simulate PS leaving switches open (before maybeTrapped alignment)
    ob_p2_unmasked = dict(ob_p2)
    m_open = np.asarray(ob_p2["battle_mask"]).copy()
    m_open[8:14] = True
    ob_p2_unmasked["battle_mask"] = m_open
    aligned = _align_deployment_mask(ob_p2_unmasked, "gen9championsbssregmd")
    assert not np.any(aligned["battle_mask"][8:14]), "Switches must be masked against Mega Gengar"

    # During ForceSwitch (phase == 2, e.g. pivot/Eject Button), switches MUST stay legal!
    ob_p2_fs = dict(ob_p2_unmasked)
    ob_p2_fs["phase"] = 2
    aligned_fs = _align_deployment_mask(ob_p2_fs, "gen9championsbssregmd")
    assert np.all(aligned_fs["battle_mask"][8:14]), "ForceSwitch targets must not be masked by Shadow Tag"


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
                "name": "BotRetry",
                "id": "p1",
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
                "|player|p1|BotRetry|1|",
                "|player|p2|Opp|1|",
                "|switch|p1a: Charizard|Charizard, L50, M|153/153",
                "|switch|p2a: Heatran|Heatran, L50, M|100/100",
                "|turn|1",
                "|error|Non-fatal server notice",
                f"|request|{json.dumps(req_t1)}",
            ],
            rooms, completed,
        )
        assert len(ws.sent) == 1
        assert "move 1" in ws.sent[0]

        # Simulate Showdown rejecting move 1 with [Unavailable choice] + updated request (split chunk!)
        await bot._handle_battle_chunk(
            ws, "battle-test-1",
            ["|error|[Unavailable choice] Can't move: Flamethrower is disabled"],
            rooms, completed,
        )
        assert len(ws.sent) == 1  # waits for updated |request|
        await bot._handle_battle_chunk(
            ws, "battle-test-1",
            [f"|request|{json.dumps(req_t1)}"],
            rooms, completed,
        )
        assert len(ws.sent) == 2
        assert "move 2" in ws.sent[1]
        # Carry counter was restored before retry so both picks saw counter==1!
        assert events_seen == [("pick", 1, 0), "restored", ("pick", 1, 1)]

    asyncio.run(_run())


def test_verify_replays_script_on_real_showdown_log(tmp_path: Path) -> None:
    scripts_dir = str((Path(__file__).resolve().parent.parent / "scripts"))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from verify_replays import audit_replay

    env = pokax.make("champions_singles_regmd")
    actor0 = SplitActor(RandomPreviewActor(), MaxDamageBattleActor())
    actor1 = SplitActor(RandomPreviewActor(), RandomBattleActor())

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
