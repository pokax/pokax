"""Unified Regularized Nash Dynamics (R-NaD) in pure JAX for 6-choose-3 Singles Pokémon.

Combines Team Preview (`phase == 0`, 60 canonical or 120 ordered lineups) and In-Battle (`phase != 0`, 16 actions)
inside a single OpenSpiel-style R-NaD game with:

1. **Zero-Sum Regularized Reward Transformation (for V-trace state values)**:
       r_reg[t, p] = r[t, p] - eta * k[t, p] + eta * k[t, 1 - p]
   where `k[t, p]` is `active_preview * kl_preview + active_battle * kl_battle`.
2. **Log-Space Moving Anchor `pi_reg`**:
   Linear interpolation in log-probability space for BOTH the Preview head and the
   16-action Battle head: `log pi_reg = alpha * log pi_prev + (1 - alpha) * log pi_prev_`.
3. **Learner-Side Carry Continuation**:
   `RNaDState` stores independent GRU carries (`carry_online`, `carry_prev`, `carry_prev_`,
   `carry_critic`, `carry_critic_target`) updated by each learner scan and reset on `done`.
4. **Backward V-trace (`rho_bar`, `c_bar`, `gamma = 1.0`)**:
   Propagates terminal ±1 rewards cleanly from Battle steps all the way back to Team Preview
   step 0, breaking strictly at `done` boundaries.
5. **OpenSpiel NeuRD (Per-Action `1/mu` Q_hat + Analytical KL Regularization)**:
   Applied to both the 16-action Battle head and the Preview head (with optional
   positive RMS advantage scaling on Preview to damp sparse multi-way `1/mu` variance without
   moving the Nash fixed point).
6. **History-Aware Asymmetric Privileged Critic + Separate Actor/Critic AdamW**:
   Supports `critic_history_mode` in `{"none", "gru", "actor_carry"}` with stop-gradient
   isolation so critic/belief gradients never corrupt actor optimization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp

from pokax.common.constants import OBS_SCHEMA_VERSION
from pokax.rl.dex_features import DexStaticTables, DexVocabSizes
from pokax.rl.model import (
    ActorCarry,
    BattleNetConfig,
    actor_scan,
    actor_step,
    critic_scan,
    critic_step,
    init_battle_params,
    init_carry,
    init_critic_carry,
)
from pokax.rl.nn import (
    AdamWState,
    adamw_init,
    adamw_update,
    load_checkpoint,
    save_checkpoint,
)
from pokax.singles_63.constants import CANONICAL_60_INDICES

CHECKPOINT_VERSION = 3
INFERENCE_CHECKPOINT_FORMAT = "actor_only"
CANONICAL_60_TO_FULL_120_JNP = jnp.asarray(CANONICAL_60_INDICES, dtype=jnp.int32)


@dataclass(frozen=True)
class RNaDConfig:
    eta: float = 0.2
    gamma: float = 1.0
    rho_bar: float = 1.0
    c_bar: float = 1.0
    neurd_beta: float = 2.0
    neurd_clip_adv: float = 100.0
    critic_coef: float = 0.5
    belief_coef: float = 0.1
    preview_loss_coef: float = 1.0
    preview_norm_adv: bool = True
    tau: float = 0.005
    m_period: int = 1000
    lr: float = 3e-4
    critic_lr: Optional[float] = None
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    critic_max_grad_norm: Optional[float] = None
    explore_eps: float = 0.05
    preview_explore_eps: float = 0.10


class RNaDState(NamedTuple):
    params: Dict[str, Any]
    params_target: Dict[str, Any]
    params_prev: Dict[str, Any]
    params_prev_: Dict[str, Any]
    opt_actor: AdamWState
    opt_critic: AdamWState
    carry_online: ActorCarry  # (B, 2, d_model) or FTTCache
    carry_prev: ActorCarry  # (B, 2, d_model) or FTTCache
    carry_prev_: ActorCarry  # (B, 2, d_model) or FTTCache
    carry_critic: jnp.ndarray  # (B, 2, critic_d_model)
    carry_critic_target: jnp.ndarray  # (B, 2, critic_d_model)
    step: jnp.ndarray  # int32 scalar
    m_step: jnp.ndarray  # int32 scalar (anchor rotation counter)


class RolloutBatch(NamedTuple):
    """Fixed-shape `(T, B, 2, ...)` trajectory batch for unified `@jax.jit` R-NaD updates.

    `obs` includes `"preview_mask"` `(T, B, 2, 120)` and `"battle_mask"` `(T, B, 2, 16)`.
    `actions` holds preview policy index on `phase == 0` and battle index `0..15` on
    `phase != 0`. Carries live strictly on the learner side inside `RNaDState`.
    """

    obs: Dict[str, jnp.ndarray]  # CTS obs at t = 0..T-1
    priv_obs: Dict[str, jnp.ndarray]  # Privileged obs at t = 0..T-1
    last_priv_obs: Dict[str, jnp.ndarray]  # Privileged obs at t = T (for V-trace bootstrap)
    actions: jnp.ndarray  # (T, B, 2) int32
    behav_log_probs: jnp.ndarray  # (T, B, 2) float32 exact behavior log-prob of taken action
    rewards: jnp.ndarray  # (T, B, 2) float32 rewards produced by stepping at t
    done: jnp.ndarray  # (T, B) bool terminated flag produced by stepping at t
    phase: jnp.ndarray  # (T, B) int32 phase before stepping at t
    needs_action: jnp.ndarray  # (T, B, 2) bool needs_action before stepping at t


def init_rnad_state(
    key: jax.Array,
    vocab: DexVocabSizes,
    net_cfg: BattleNetConfig = BattleNetConfig(),
    *,
    num_envs: int = 1,
) -> RNaDState:
    """Initialize all 4 R-NaD parameter trees, separate actor/critic AdamW, and learner carries."""
    params = init_battle_params(key, vocab, net_cfg)

    def copy_fn(tree: Dict[str, Any]) -> Dict[str, Any]:
        return jax.tree_util.tree_map(jnp.array, tree)

    h0 = init_carry((int(num_envs), 2), net_cfg)
    hc0 = init_critic_carry((int(num_envs), 2), net_cfg)
    return RNaDState(
        params=params,
        params_target=copy_fn(params),
        params_prev=copy_fn(params),
        params_prev_=copy_fn(params),
        opt_actor=adamw_init(params["actor"]),
        opt_critic=adamw_init(params["critic"]),
        carry_online=copy_fn(h0),
        carry_prev=copy_fn(h0),
        carry_prev_=copy_fn(h0),
        carry_critic=jnp.array(hc0),
        carry_critic_target=jnp.array(hc0),
        step=jnp.asarray(0, dtype=jnp.int32),
        m_step=jnp.asarray(0, dtype=jnp.int32),
    )


def _safe_masked_log_softmax(
    raw_logits: jnp.ndarray, legal_mask: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Numerically exact masked log-softmax & probs with zero NaN even if mask is all-False."""
    has_legal = jnp.any(legal_mask, axis=-1, keepdims=True)
    safe_mask = jnp.where(has_legal, legal_mask, jnp.zeros_like(legal_mask).at[..., 0].set(True))
    masked = jnp.where(safe_mask, raw_logits, -1e9)
    log_probs = jax.nn.log_softmax(masked, axis=-1)
    probs = jnp.where(safe_mask, jnp.exp(log_probs), 0.0)
    return log_probs, probs


def _mix_log_probs_linear(
    lp_prev: jnp.ndarray, lp_prev2: jnp.ndarray, alpha: jnp.ndarray
) -> jnp.ndarray:
    """OpenSpiel log-space anchor interpolation: `alpha * log pi_prev + (1 - alpha) * log pi_prev_`."""
    return alpha * lp_prev + (1.0 - alpha) * lp_prev2


def _sample_head(
    raw_logits: jnp.ndarray,
    legal: jnp.ndarray,
    key: jax.Array,
    explore_eps: float,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    has_legal = jnp.any(legal, axis=-1, keepdims=True)
    safe_legal = jnp.where(has_legal, legal, jnp.zeros_like(legal).at[..., -1].set(True))
    _, pi_probs = _safe_masked_log_softmax(raw_logits, safe_legal)
    legal_f = safe_legal.astype(jnp.float32)
    legal_cnt = jnp.maximum(jnp.sum(legal_f, axis=-1, keepdims=True), 1.0)
    mu_probs = (1.0 - explore_eps) * pi_probs + explore_eps * (legal_f / legal_cnt)
    mu_log_probs = jnp.where(safe_legal, jnp.log(jnp.maximum(mu_probs, 1e-12)), -1e9)
    actions = jax.random.categorical(key, mu_log_probs, axis=-1).astype(jnp.int32)
    chosen_lp = jnp.take_along_axis(mu_log_probs, actions[..., None], axis=-1)[..., 0]
    chosen_lp = jnp.where(has_legal[..., 0], chosen_lp, 0.0)
    return actions, chosen_lp


def _preview_mask(obs, config):
    if config.ordered_preview:
        return obs["preview_mask"]
    if "preview_mask_60" in obs:
        return obs["preview_mask_60"]
    return obs["preview_mask"][..., CANONICAL_60_TO_FULL_120_JNP]


def sample_step(
    actor_params: Dict[str, Any],
    carry: ActorCarry,
    obs: Dict[str, jnp.ndarray],
    phase: jnp.ndarray,
    needs_action: jnp.ndarray,
    key: jax.Array,
    dex: DexStaticTables,
    net_cfg: BattleNetConfig,
    *,
    explore_eps: float = 0.05,
    preview_explore_eps: float = 0.10,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, ActorCarry]:
    """Unified Team Preview + Battle sampler for `(B, 2)` environments.

    Returns:
        env_actions:     `(B, 2)` int32 — full 120-space preview id on `phase==0`, `0..15` on battle
        policy_actions:  `(B, 2)` int32 — preview policy index on `phase==0`, `0..15` on battle
        behav_log_probs: `(B, 2)` float32 exact `log mu(action)` (0.0 on waiting slots)
        new_carry:       `(B, 2, d_model)` updated GRU carry (updated iff `(phase!=0) & needs_action`)
    """
    is_preview = phase == 0  # (B,)
    upd_mask = (~is_preview)[:, None] & needs_action  # (B, 2)
    battle_raw, _, preview_raw, new_carry, _ = actor_step(
        actor_params, carry, obs, dex, net_cfg, update_carry_mask=upd_mask
    )

    k_bat, k_prev = jax.random.split(key, 2)
    bat_act, bat_lp = _sample_head(battle_raw, obs["battle_mask"], k_bat, explore_eps)
    preview_id, prev_lp = _sample_head(preview_raw, _preview_mask(obs, net_cfg), k_prev, preview_explore_eps)

    is_prev_b2 = is_preview[:, None]
    policy_actions = jnp.where(is_prev_b2, preview_id, bat_act)
    prev_full = preview_id if net_cfg.ordered_preview else CANONICAL_60_TO_FULL_120_JNP[preview_id]
    env_actions = jnp.where(is_prev_b2, prev_full, bat_act)
    behav_log_probs = jnp.where(
        needs_action, jnp.where(is_prev_b2, prev_lp, bat_lp), 0.0
    ).astype(jnp.float32)
    return env_actions, policy_actions, behav_log_probs, new_carry


def _aux_belief_loss(
    belief_preds: Dict[str, jnp.ndarray],
    cts_obs: Dict[str, jnp.ndarray],
    priv_obs: Dict[str, jnp.ndarray],
    active_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Supervised auxiliary belief loss on unrevealed opponent attributes."""
    cts_ids = cts_obs["pokemon_ids"][..., 1, :, :]  # (T, B, 2, 6, 3 or 4)
    priv_ids = priv_obs["pokemon_ids"][..., 1, :, :]
    mon_valid = (cts_obs["pokemon_entities"][..., 1, :, 0] > 0.5) & (active_mask[..., None] > 0.5)

    # 1. Ability CE on currently hidden opponent abilities
    ab_true = priv_ids[..., 1]
    ab_mask = (mon_valid & (cts_ids[..., 1] == 0) & (ab_true > 0)).astype(jnp.float32)
    ab_lp = jax.nn.log_softmax(belief_preds["ability"], axis=-1)
    ab_safe = jnp.clip(ab_true, 0, ab_lp.shape[-1] - 1)
    ab_ce = -jnp.take_along_axis(ab_lp, ab_safe[..., None], axis=-1)[..., 0]
    loss_ab = jnp.sum(ab_ce * ab_mask) / jnp.maximum(jnp.sum(ab_mask), 1.0)

    # 2. Item CE on currently hidden opponent items (excluding consumed items where priv_id == 0)
    it_true = priv_ids[..., 2]
    it_mask = (mon_valid & (cts_ids[..., 2] == 0) & (it_true > 0)).astype(jnp.float32)
    it_lp = jax.nn.log_softmax(belief_preds["item"], axis=-1)
    it_safe = jnp.clip(it_true, 0, it_lp.shape[-1] - 1)
    it_ce = -jnp.take_along_axis(it_lp, it_safe[..., None], axis=-1)[..., 0]
    loss_it = jnp.sum(it_ce * it_mask) / jnp.maximum(jnp.sum(it_mask), 1.0)

    # 3. Moves multi-label BCE (positive-weighted for sparse 4-of-V targets)
    mv_vocab = belief_preds["moves"].shape[-1]
    priv_mv_ids = priv_obs["move_ids"][..., 1, :, :]
    mv_onehot = jax.nn.one_hot(jnp.clip(priv_mv_ids, 0, mv_vocab - 1), mv_vocab, dtype=jnp.float32)
    mv_valid_slot = (priv_mv_ids > 0)[..., None].astype(jnp.float32)
    mv_target = jnp.clip(jnp.sum(mv_onehot * mv_valid_slot, axis=-2), 0.0, 1.0)
    mv_logits = belief_preds["moves"]
    pos_w = 8.0
    bce = pos_w * mv_target * jax.nn.softplus(-mv_logits) + (1.0 - mv_target) * jax.nn.softplus(
        mv_logits
    )
    mv_mask = mon_valid.astype(jnp.float32)
    loss_mv = jnp.sum(jnp.mean(bce, axis=-1) * mv_mask) / jnp.maximum(jnp.sum(mv_mask), 1.0)

    # 4. True opponent Speed regression (`pokemon_entities[..., 33]` = `stats[5] / 250.0`)
    spe_true = priv_obs["pokemon_entities"][..., 1, :, 33]
    spe_pred = belief_preds["speed"]
    spe_err = (spe_pred - spe_true) ** 2
    loss_spe = jnp.sum(spe_err * mv_mask) / jnp.maximum(jnp.sum(mv_mask), 1.0)

    return 0.25 * (loss_ab + loss_it + loss_mv + loss_spe)


def _neurd_head_loss(
    online_raw: jnp.ndarray,
    legal: jnp.ndarray,
    safe_acts: jnp.ndarray,
    active: jnp.ndarray,
    log_ratio: jnp.ndarray,
    pi_on_sg: jnp.ndarray,
    behav_log_probs: jnp.ndarray,
    rewards: jnp.ndarray,
    kl_opp: jnp.ndarray,
    gamma_t: jnp.ndarray,
    vs_next_all: jnp.ndarray,
    v_tgt: jnp.ndarray,
    rho_opp: jnp.ndarray,
    cfg: RNaDConfig,
    *,
    norm_adv: bool = False,
) -> jnp.ndarray:
    """Exact OpenSpiel NeuRD per-action loss for one head (Battle-16 or Preview)."""
    kl_mean = jnp.sum(jnp.where(legal, pi_on_sg * log_ratio, 0.0), axis=-1)
    baseline = v_tgt + cfg.eta * kl_mean
    delta_q = rho_opp * (rewards + cfg.eta * kl_opp + gamma_t * vs_next_all - baseline)
    mu_taken = jnp.maximum(jnp.exp(jnp.clip(behav_log_probs, -20.0, 0.0)), 1e-6)
    act_onehot = jax.nn.one_hot(safe_acts, legal.shape[-1], dtype=jnp.float32)

    q_hat = -cfg.eta * log_ratio + (act_onehot / mu_taken[..., None]) * delta_q[..., None]
    q_hat = jnp.where(legal, q_hat, 0.0)
    pi_dot_q = jnp.sum(jnp.where(legal, pi_on_sg * q_hat, 0.0), axis=-1, keepdims=True)
    adv_a = jnp.where(legal, q_hat - pi_dot_q, 0.0)

    legal_f = legal.astype(jnp.float32)
    if norm_adv:
        # Positive RMS scalar scaling preserves the exact Nash fixed point (`adv_a == 0`).
        w = active[..., None] * legal_f
        rms = jnp.sqrt(jnp.sum(w * adv_a * adv_a) / jnp.maximum(jnp.sum(w), 1.0) + 1e-8)
        adv_a = adv_a / jnp.maximum(rms, 1.0)

    adv_a = jax.lax.stop_gradient(jnp.clip(adv_a, -cfg.neurd_clip_adv, cfg.neurd_clip_adv))

    legal_cnt = jnp.maximum(jnp.sum(legal_f, axis=-1, keepdims=True), 1.0)
    mean_legal = jnp.sum(jnp.where(legal, online_raw, 0.0), axis=-1, keepdims=True) / legal_cnt
    centered = jnp.where(legal, online_raw - mean_legal, 0.0)

    can_update = (
        legal
        & ~((centered >= cfg.neurd_beta) & (adv_a > 0.0))
        & ~((centered <= -cfg.neurd_beta) & (adv_a < 0.0))
    )
    per_step = -jnp.sum(jnp.where(can_update, adv_a, 0.0) * centered, axis=-1)
    denom = jnp.maximum(jnp.sum(active), 1.0)
    return jnp.sum(active * per_step) / denom


def rnad_update(
    state: RNaDState,
    batch: RolloutBatch,
    dex: DexStaticTables,
    net_cfg: BattleNetConfig,
    cfg: RNaDConfig,
    *,
    actor_scan_fn: Callable[..., Any] = actor_scan,
    critic_scan_fn: Callable[..., Any] = critic_scan,
    critic_step_fn: Callable[..., Any] = critic_step,
) -> Tuple[RNaDState, Dict[str, jnp.ndarray]]:
    """Run one unified OpenSpiel-style R-NaD update over Team Preview + In-Battle steps."""
    step_in_period = jnp.mod(state.step, cfg.m_period).astype(jnp.float32)
    alpha = jnp.minimum(1.0, 2.0 * step_in_period / float(max(cfg.m_period, 1)))

    is_preview_tb = batch.phase == 0  # (T, B)
    is_battle_tb = (batch.phase != 0) & (batch.phase != 3)  # (T, B)
    is_valid_tb = batch.phase != 3  # (T, B)

    is_valid = jnp.broadcast_to(is_valid_tb[..., None], batch.actions.shape).astype(jnp.float32)
    active_preview = (is_preview_tb[..., None] & batch.needs_action).astype(jnp.float32)
    active_battle = (is_battle_tb[..., None] & batch.needs_action).astype(jnp.float32)
    active_any = active_preview + active_battle

    legal_bat = batch.obs["battle_mask"]  # (T, B, 2, 16)
    legal_prev = _preview_mask(batch.obs, net_cfg)
    safe_bat_acts = jnp.clip(batch.actions, 0, legal_bat.shape[-1] - 1)
    safe_prev_acts = jnp.clip(batch.actions, 0, legal_prev.shape[-1] - 1)

    # 1. Anchor actor forward passes (outside autodiff tape, learner-side carries)
    prev_bat_raw, prev_prev_raw, _, _, final_carry_prev = actor_scan_fn(
        state.params_prev["actor"],
        state.carry_prev,
        batch.obs,
        batch.done,
        batch.phase,
        batch.needs_action,
        dex,
        net_cfg,
    )
    prev2_bat_raw, prev2_prev_raw, _, _, final_carry_prev2 = actor_scan_fn(
        state.params_prev_["actor"],
        state.carry_prev_,
        batch.obs,
        batch.done,
        batch.phase,
        batch.needs_action,
        dex,
        net_cfg,
    )
    lp_bat_prev, _ = _safe_masked_log_softmax(prev_bat_raw, legal_bat)
    lp_bat_prev2, _ = _safe_masked_log_softmax(prev2_bat_raw, legal_bat)
    lp_bat_reg = _mix_log_probs_linear(lp_bat_prev, lp_bat_prev2, alpha)

    lp_prev_prev, _ = _safe_masked_log_softmax(prev_prev_raw, legal_prev)
    lp_prev_prev2, _ = _safe_masked_log_softmax(prev2_prev_raw, legal_prev)
    lp_prev_reg = _mix_log_probs_linear(lp_prev_prev, lp_prev_prev2, alpha)

    gamma_t = cfg.gamma * (1.0 - batch.done.astype(jnp.float32))[..., None]  # (T, B, 1)

    def _vtrace_body(
        carry: Tuple[jnp.ndarray, jnp.ndarray],
        inputs: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> Tuple[Tuple[jnp.ndarray, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]]:
        vs_next, v_next = carry
        r_t, v_t, g_t, rho_t, c_t, valid_t = inputs
        delta_t = rho_t * (r_t + g_t * v_next - v_t)
        vs_step = v_t + delta_t + g_t * c_t * (vs_next - v_next)
        vs_t = jnp.where(valid_t > 0.5, vs_step, v_t)
        return (vs_t, v_t), (vs_t, vs_next)

    # 2. Online Actor + History-Aware Critic + Aux-Belief differentiable loss
    def _loss_fn(
        p: Dict[str, Any],
    ) -> Tuple[jnp.ndarray, Tuple[Dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        on_bat_raw, on_prev_raw, beliefs, on_carries, final_carry_online = actor_scan_fn(
            p["actor"],
            state.carry_online,
            batch.obs,
            batch.done,
            batch.phase,
            batch.needs_action,
            dex,
            net_cfg,
        )
        carries_sg = jax.lax.stop_gradient(on_carries)
        final_carry_sg = jax.lax.stop_gradient(final_carry_online)
        boot_actor_summary = jnp.where(batch.done[-1, :, None, None], 0.0, carries_sg[-1])

        # Target critic values (no grad into actor OR target critic)
        v_tgt, final_carry_critic_target = critic_scan_fn(
            state.params_target["critic"],
            state.carry_critic_target,
            batch.priv_obs,
            batch.done,
            batch.phase,
            dex,
            net_cfg,
            traj_actor_carries=carries_sg,
        )
        v_boot, _ = critic_step_fn(
            state.params_target["critic"],
            final_carry_critic_target,
            batch.last_priv_obs,
            dex,
            net_cfg,
            actor_carry=boot_actor_summary,
        )
        v_tgt = jax.lax.stop_gradient(v_tgt)
        v_boot = jax.lax.stop_gradient(v_boot)

        # Online critic prediction (stop-grad actor carries prevent critic->actor leakage!)
        v_pred, final_carry_critic = critic_scan_fn(
            p["critic"],
            state.carry_critic,
            batch.priv_obs,
            batch.done,
            batch.phase,
            dex,
            net_cfg,
            traj_actor_carries=carries_sg,
        )

        # Masked log-softmax & stop-grad online policies for BOTH heads
        lp_bat_on, pi_bat_on = _safe_masked_log_softmax(on_bat_raw, legal_bat)
        lp_bat_on_sg = jax.lax.stop_gradient(lp_bat_on)
        pi_bat_on_sg = jax.lax.stop_gradient(pi_bat_on)

        lp_prev_on, pi_prev_on = _safe_masked_log_softmax(on_prev_raw, legal_prev)
        lp_prev_on_sg = jax.lax.stop_gradient(lp_prev_on)
        pi_prev_on_sg = jax.lax.stop_gradient(pi_prev_on)

        # Log-ratios over ALL legal actions for BOTH heads
        log_ratio_bat = jnp.where(legal_bat, jnp.clip(lp_bat_on_sg - lp_bat_reg, -20.0, 20.0), 0.0)
        log_ratio_prev = jnp.where(
            legal_prev, jnp.clip(lp_prev_on_sg - lp_prev_reg, -20.0, 20.0), 0.0
        )

        chosen_lr_bat = jnp.take_along_axis(log_ratio_bat, safe_bat_acts[..., None], axis=-1)[..., 0]
        chosen_lr_prev = jnp.take_along_axis(log_ratio_prev, safe_prev_acts[..., None], axis=-1)[..., 0]
        kl_taken = active_battle * chosen_lr_bat + active_preview * chosen_lr_prev
        kl_opp = kl_taken[..., ::-1]
        r_reg = batch.rewards - cfg.eta * kl_taken + cfg.eta * kl_opp  # exact zero-sum everywhere

        # Unified per-player & joint importance sampling ratios
        chosen_lp_bat = jnp.take_along_axis(lp_bat_on_sg, safe_bat_acts[..., None], axis=-1)[..., 0]
        chosen_lp_prev = jnp.take_along_axis(lp_prev_on_sg, safe_prev_acts[..., None], axis=-1)[..., 0]
        chosen_lp_on = jnp.where(is_preview_tb[..., None], chosen_lp_prev, chosen_lp_bat)
        log_is_player = active_any * jnp.clip(chosen_lp_on - batch.behav_log_probs, -10.0, 10.0)
        is_player = jnp.exp(log_is_player)
        is_joint = is_player[..., 0:1] * is_player[..., 1:2]
        rho_joint = jnp.minimum(cfg.rho_bar, is_joint)
        c_joint = jnp.minimum(cfg.c_bar, is_joint)
        rho_opp = jnp.minimum(cfg.rho_bar, is_player[..., ::-1])

        _, (v_targets, vs_next_all) = jax.lax.scan(
            _vtrace_body,
            (v_boot, v_boot),
            (r_reg, v_tgt, gamma_t, rho_joint, c_joint, is_valid),
            reverse=True,
        )
        v_targets = jax.lax.stop_gradient(v_targets)
        vs_next_all = jax.lax.stop_gradient(vs_next_all)

        # (a) V-trace Critic MSE loss over ALL valid steps (including Preview step 0!)
        v_denom = jnp.maximum(jnp.sum(is_valid), 1.0)
        v_loss = jnp.sum(is_valid * 0.5 * (v_pred - v_targets) ** 2) / v_denom

        # (b) OpenSpiel NeuRD Battle loss (16 actions)
        neurd_battle = _neurd_head_loss(
            on_bat_raw,
            legal_bat,
            safe_bat_acts,
            active_battle,
            log_ratio_bat,
            pi_bat_on_sg,
            batch.behav_log_probs,
            batch.rewards,
            kl_opp,
            gamma_t,
            vs_next_all,
            v_tgt,
            rho_opp,
            cfg,
            norm_adv=False,
        )

        # (c) OpenSpiel NeuRD Team Preview loss (optional positive RMS scaling)
        neurd_preview = _neurd_head_loss(
            on_prev_raw,
            legal_prev,
            safe_prev_acts,
            active_preview,
            log_ratio_prev,
            pi_prev_on_sg,
            batch.behav_log_probs,
            batch.rewards,
            kl_opp,
            gamma_t,
            vs_next_all,
            v_tgt,
            rho_opp,
            cfg,
            norm_adv=cfg.preview_norm_adv,
        )

        # (d) Auxiliary Belief loss on opponent hidden sets (strictly active battle steps)
        if cfg.belief_coef > 0.0:
            belief_loss = _aux_belief_loss(beliefs, batch.obs, batch.priv_obs, active_battle)
        else:
            belief_loss = jnp.asarray(0.0, dtype=jnp.float32)

        bat_denom = jnp.maximum(jnp.sum(active_battle), 1.0)
        prev_denom = jnp.maximum(jnp.sum(active_preview), 1.0)
        ent_bat = -jnp.sum(jnp.where(legal_bat, pi_bat_on_sg * lp_bat_on_sg, 0.0), axis=-1)
        ent_prev = -jnp.sum(jnp.where(legal_prev, pi_prev_on_sg * lp_prev_on_sg, 0.0), axis=-1)
        mean_ent = jnp.sum(active_battle * ent_bat) / bat_denom
        mean_prev_ent = jnp.sum(active_preview * ent_prev) / prev_denom
        mean_kl = jnp.sum(jnp.abs(kl_taken)) / jnp.maximum(jnp.sum(active_any), 1.0)

        total_loss = (
            neurd_battle
            + cfg.preview_loss_coef * neurd_preview
            + cfg.critic_coef * v_loss
            + cfg.belief_coef * belief_loss
        )
        return total_loss, (
            {
                "loss_total": total_loss,
                "loss_neurd": neurd_battle + cfg.preview_loss_coef * neurd_preview,
                "loss_neurd_battle": neurd_battle,
                "loss_neurd_preview": neurd_preview,
                "loss_critic": v_loss,
                "loss_belief": belief_loss,
                "entropy": mean_ent,
                "preview_entropy": mean_prev_ent,
                "preview_steps": jnp.sum(active_preview),
                "mean_abs_kl": mean_kl,
                "alpha": alpha,
                "mean_v": jnp.sum(is_valid * v_pred) / v_denom,
            },
            final_carry_sg,
            jax.lax.stop_gradient(final_carry_critic),
            jax.lax.stop_gradient(final_carry_critic_target),
        )

    (
        _,
        (metrics, final_carry_online, final_carry_critic, final_carry_critic_target),
    ), grads = jax.value_and_grad(_loss_fn, has_aux=True)(state.params)

    # 3. Separate AdamW optimizers & gradient clipping for Actor and Critic
    critic_lr = cfg.lr if cfg.critic_lr is None else cfg.critic_lr
    critic_max_gnorm = (
        cfg.max_grad_norm if cfg.critic_max_grad_norm is None else cfg.critic_max_grad_norm
    )

    new_actor, new_opt_actor, actor_gnorm = adamw_update(
        state.params["actor"],
        grads["actor"],
        state.opt_actor,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
    )
    new_critic, new_opt_critic, critic_gnorm = adamw_update(
        state.params["critic"],
        grads["critic"],
        state.opt_critic,
        lr=critic_lr,
        weight_decay=cfg.weight_decay,
        max_grad_norm=critic_max_gnorm,
    )
    new_params = {"actor": new_actor, "critic": new_critic}
    metrics["actor_grad_norm"] = actor_gnorm
    metrics["critic_grad_norm"] = critic_gnorm
    metrics["grad_norm"] = jnp.sqrt(actor_gnorm * actor_gnorm + critic_gnorm * critic_gnorm)

    # 4. Polyak EMA target update
    new_target = jax.tree_util.tree_map(
        lambda tgt, cur: (1.0 - cfg.tau) * tgt + cfg.tau * cur,
        state.params_target,
        new_params,
    )

    # 5. Moving anchor rotation every `m_period` steps + learner-side carry continuation
    new_step = state.step + 1
    should_rotate = jnp.mod(new_step, cfg.m_period) == 0
    new_prev = jax.tree_util.tree_map(
        lambda cur, tgt: jnp.where(should_rotate, tgt, cur), state.params_prev, new_target
    )
    new_prev_ = jax.tree_util.tree_map(
        lambda cur, prev: jnp.where(should_rotate, prev, cur), state.params_prev_, state.params_prev
    )
    new_carry_online = final_carry_online
    new_carry_prev = jax.tree_util.tree_map(
        lambda a, b: jnp.where(should_rotate, a, b), final_carry_online, final_carry_prev
    )
    new_carry_prev_ = jax.tree_util.tree_map(
        lambda a, b: jnp.where(should_rotate, a, b), final_carry_prev, final_carry_prev2
    )
    new_m_step = state.m_step + should_rotate.astype(jnp.int32)

    new_state = RNaDState(
        params=new_params,
        params_target=new_target,
        params_prev=new_prev,
        params_prev_=new_prev_,
        opt_actor=new_opt_actor,
        opt_critic=new_opt_critic,
        carry_online=new_carry_online,
        carry_prev=new_carry_prev,
        carry_prev_=new_carry_prev_,
        carry_critic=final_carry_critic,
        carry_critic_target=final_carry_critic_target,
        step=new_step,
        m_step=new_m_step,
    )
    return new_state, metrics


# ---------------------------------------------------------------------------
# Full Resumable R-NaD Checkpoint Serialization (zero pickle, schema-validated)
# ---------------------------------------------------------------------------


def _opt_to_dict(opt: AdamWState) -> Dict[str, Any]:
    return {"m": opt.m, "v": opt.v, "step": opt.step}


def _dict_to_opt(d: Dict[str, Any]) -> AdamWState:
    return AdamWState(m=d["m"], v=d["v"], step=jnp.asarray(d["step"], dtype=jnp.int32))


def save_rnad_checkpoint(
    path: str | Path,
    state: RNaDState,
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save full resumable unified R-NaD state with `checkpoint_version` & `obs_schema_version`."""
    payload: Dict[str, Any] = {
        "params": state.params,
        "params_target": state.params_target,
        "params_prev": state.params_prev,
        "params_prev_": state.params_prev_,
        "opt_actor": _opt_to_dict(state.opt_actor),
        "opt_critic": _opt_to_dict(state.opt_critic),
        "step": state.step,
        "m_step": state.m_step,
    }
    meta = dict(metadata or {})
    meta.update(
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "obs_schema_version": OBS_SCHEMA_VERSION,
            "step": int(state.step),
            "m_step": int(state.m_step),
        }
    )
    return save_checkpoint(path, payload, metadata=meta)


def load_rnad_checkpoint(
    path: str | Path,
    *,
    num_envs: int = 1,
    net_cfg: Optional[BattleNetConfig] = None,
    require_schema_version: Optional[int] = OBS_SCHEMA_VERSION,
) -> Tuple[RNaDState, Dict[str, Any]]:
    """Load full resumable unified `RNaDState` and validate `obs_schema_version`."""
    data, meta = load_checkpoint(path)
    if require_schema_version is not None:
        got_schema = meta.get("obs_schema_version")
        if got_schema != require_schema_version:
            raise ValueError(
                f"Checkpoint {path} has obs_schema_version={got_schema!r}, "
                f"expected {require_schema_version!r}"
            )
    cfg = net_cfg
    if cfg is None and "net_cfg" in meta:
        cfg = BattleNetConfig(**meta["net_cfg"])
    if cfg is None:
        raise ValueError("net_cfg must be provided if checkpoint metadata lacks 'net_cfg'")

    h0 = init_carry((int(num_envs), 2), cfg)
    hc0 = init_critic_carry((int(num_envs), 2), cfg)

    def copy_fn(tree: Any) -> Any:
        return jax.tree_util.tree_map(jnp.array, tree)

    state = RNaDState(
        params=data["params"],
        params_target=data["params_target"],
        params_prev=data["params_prev"],
        params_prev_=data["params_prev_"],
        opt_actor=_dict_to_opt(data["opt_actor"]),
        opt_critic=_dict_to_opt(data["opt_critic"]),
        carry_online=copy_fn(h0),
        carry_prev=copy_fn(h0),
        carry_prev_=copy_fn(h0),
        carry_critic=jnp.array(hc0),
        carry_critic_target=jnp.array(hc0),
        step=jnp.asarray(data["step"], dtype=jnp.int32),
        m_step=jnp.asarray(data["m_step"], dtype=jnp.int32),
    )
    return state, meta


def save_actor_checkpoint(
    path: str | Path,
    actor_params: Dict[str, Any],
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save an inference-only checkpoint containing only `actor` weights and metadata."""
    meta = dict(metadata or {})
    meta.setdefault("checkpoint_version", CHECKPOINT_VERSION)
    meta.setdefault("obs_schema_version", OBS_SCHEMA_VERSION)
    meta["checkpoint_format"] = INFERENCE_CHECKPOINT_FORMAT
    return save_checkpoint(path, {"actor": actor_params}, metadata=meta)


def load_actor_checkpoint(
    path: str | Path,
    *,
    use_target: bool = True,
    require_schema_version: Optional[int] = OBS_SCHEMA_VERSION,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load `actor` weights from either an `actor_only` or full R-NaD checkpoint."""
    data, meta = load_checkpoint(path)
    if require_schema_version is not None:
        got_schema = meta.get("obs_schema_version")
        if got_schema != require_schema_version:
            raise ValueError(
                f"Checkpoint {path} has obs_schema_version={got_schema!r}, "
                f"expected {require_schema_version!r}"
            )
    if meta.get("checkpoint_format") == INFERENCE_CHECKPOINT_FORMAT or (
        "actor" in data and "params" not in data and "params_target" not in data
    ):
        if "actor" not in data:
            raise ValueError(f"Inference checkpoint {path} is missing top-level 'actor' params")
        return data["actor"], meta
    key = "params_target" if use_target else "params"
    if key not in data or "actor" not in data[key]:
        raise ValueError(f"Checkpoint {path} is missing '{key}/actor' params")
    return data[key]["actor"], meta


def export_actor_checkpoint(
    src: str | Path,
    dst: str | Path,
    *,
    use_target: bool = True,
    require_schema_version: Optional[int] = OBS_SCHEMA_VERSION,
) -> Path:
    """Extract only inference `actor` weights from a full R-NaD checkpoint into a slim `.npz`."""
    actor_params, meta = load_actor_checkpoint(
        src,
        use_target=use_target,
        require_schema_version=require_schema_version,
    )
    export_meta = dict(meta)
    export_meta["checkpoint_format"] = INFERENCE_CHECKPOINT_FORMAT
    export_meta["exported_from_use_target"] = bool(use_target)
    return save_checkpoint(dst, {"actor": actor_params}, metadata=export_meta)


__all__ = [
    "CANONICAL_60_TO_FULL_120_JNP",
    "CHECKPOINT_VERSION",
    "INFERENCE_CHECKPOINT_FORMAT",
    "RNaDConfig",
    "RNaDState",
    "RolloutBatch",
    "export_actor_checkpoint",
    "init_rnad_state",
    "load_actor_checkpoint",
    "load_rnad_checkpoint",
    "rnad_update",
    "sample_step",
    "save_actor_checkpoint",
    "save_rnad_checkpoint",
]
