"""Regularized Nash Dynamics (R-NaD) in pure JAX for 6-choose-3 Singles Pokémon.

Implements Perolat et al. (DeepMind DeepNash, Science 2022) / OpenSpiel `rnad.py` adapted to
simultaneous + asymmetric (`ForceSwitch`) two-player zero-sum imperfect-information battles:

1. **Zero-Sum Regularized Reward Transformation (for V-trace state values)**:
   For players `p in {0, 1}` with active-decision indicators `a_{t,p} = (phase != 0) & needs_action`:
       r_reg[t, p] = r[t, p] - eta * k[t, p] + eta * k[t, 1 - p]
   where `k[t, p] = a_{t,p} * (log pi_online(act[t,p]) - log pi_reg(act[t,p]))`.
2. **Log-Space Moving Anchor `pi_reg`**:
   Linear interpolation in log-probability space (matching OpenSpiel):
       log pi_reg = alpha * log pi_prev + (1 - alpha) * log pi_prev_
   with `alpha = min(1, 2 * (step % m_period) / m_period)` and anchor rotation
   `(params_prev_, params_prev) <- (params_prev, params_target)` every `m_period`.
3. **Learner-Side Carry Continuation**:
   `RNaDState` stores independent GRU carries `(carry_online, carry_prev, carry_prev_)` updated
   by each learner scan and reset on `done`, avoiding anchor carry mismatch and removing any
   dependency on stale rollout carries.
4. **Backward V-trace (`rho_bar`, `c_bar`, `gamma = 1.0`)**:
   Backward `jax.lax.scan` over `(T, B, 2)` respecting `done` episode boundaries and `TeamPreview`
   pass-throughs, using Asymmetric Privileged Critic targets `V_target(s_priv)`.
5. **OpenSpiel NeuRD (Neural Replicator Dynamics) Per-Action Thresholded Logit Loss**:
   Estimates per-action regularized Q-values with `1 / mu(a_t)` and opponent IS weight `rho_{-p}`,
   adds `-eta * log(pi(a) / pi_reg(a))` analytically to ALL legal actions `a`, centers logits
   over legal actions, and applies saturation threshold `[-beta, +beta]`.
6. **Separate Actor & Critic AdamW Optimizers + Aux-Belief Supervision**:
   Actor and Critic each own independent `AdamWState` and global gradient clipping so large critic
   or belief gradients never shrink policy gradients.
7. **Standalone Preview Payoff + Policy Update** (temporary Batch 0/1 helper until Batch 2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp

from pokax.rl.dex_features import DexStaticTables, DexVocabSizes
from pokax.rl.model import (
    BattleNetConfig,
    PreviewNetConfig,
    actor_scan,
    actor_step,
    critic_forward,
    init_battle_params,
    init_carry,
    preview_forward,
)
from pokax.rl.nn import (
    AdamWState,
    adamw_init,
    adamw_update,
    load_checkpoint,
    save_checkpoint,
)

CHECKPOINT_VERSION = 2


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
    tau: float = 0.005
    m_period: int = 1000
    lr: float = 3e-4
    critic_lr: Optional[float] = None
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    critic_max_grad_norm: Optional[float] = None
    explore_eps: float = 0.05


class RNaDState(NamedTuple):
    params: Dict[str, Any]
    params_target: Dict[str, Any]
    params_prev: Dict[str, Any]
    params_prev_: Dict[str, Any]
    opt_actor: AdamWState
    opt_critic: AdamWState
    carry_online: jnp.ndarray  # (B, 2, d_model)
    carry_prev: jnp.ndarray  # (B, 2, d_model)
    carry_prev_: jnp.ndarray  # (B, 2, d_model)
    step: jnp.ndarray  # int32 scalar
    m_step: jnp.ndarray  # int32 scalar (anchor rotation counter)


class RolloutBatch(NamedTuple):
    """Fixed-shape `(T, B, 2, ...)` trajectory batch for `@jax.jit` R-NaD updates.

    Carries are maintained strictly on the learner side inside `RNaDState`.
    """

    obs: Dict[str, jnp.ndarray]  # CTS obs at t = 0..T-1
    priv_obs: Dict[str, jnp.ndarray]  # Privileged obs at t = 0..T-1
    last_priv_obs: Dict[str, jnp.ndarray]  # Privileged obs at t = T (for V-trace bootstrap)
    actions: jnp.ndarray  # (T, B, 2) int32 battle action indices in 0..15
    behav_log_probs: jnp.ndarray  # (T, B, 2) float32 behavior log-prob of taken action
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


def _safe_masked_log_softmax(
    raw_logits: jnp.ndarray, legal_mask: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Numerically exact masked log-softmax & probs with zero NaN even if mask is all-False."""
    has_legal = jnp.any(legal_mask, axis=-1, keepdims=True)
    # If all-False (e.g. non-battle/waiting slot), fallback to slot 0 to avoid -inf/NaN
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


def sample_battle_step(
    actor_params: Dict[str, Any],
    carry: jnp.ndarray,
    obs: Dict[str, jnp.ndarray],
    key: jax.Array,
    dex: DexStaticTables,
    net_cfg: BattleNetConfig,
    *,
    explore_eps: float = 0.05,
    update_carry_mask: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Sample battle actions `(B, 2)` from `mu = (1 - eps) * pi + eps * Uniform(legal)`.

    Returns:
        actions:         `(B, 2)` int32 in `0..15`
        behav_log_probs: `(B, 2)` float32 exact `log mu(actions)`
        new_carry:       `(B, 2, d_model)` updated GRU carry
    """
    raw_logits, _, new_carry, _ = actor_step(
        actor_params, carry, obs, dex, net_cfg, update_carry_mask=update_carry_mask
    )
    legal = obs["battle_mask"]
    has_legal = jnp.any(legal, axis=-1, keepdims=True)
    safe_legal = jnp.where(has_legal, legal, jnp.zeros_like(legal).at[..., -1].set(True))
    _, pi_probs = _safe_masked_log_softmax(raw_logits, safe_legal)

    legal_f = safe_legal.astype(jnp.float32)
    legal_cnt = jnp.maximum(jnp.sum(legal_f, axis=-1, keepdims=True), 1.0)
    unif = legal_f / legal_cnt
    mu_probs = (1.0 - explore_eps) * pi_probs + explore_eps * unif
    mu_log_probs = jnp.where(safe_legal, jnp.log(jnp.maximum(mu_probs, 1e-12)), -1e9)

    actions = jax.random.categorical(key, mu_log_probs, axis=-1).astype(jnp.int32)
    chosen_lp = jnp.take_along_axis(mu_log_probs, actions[..., None], axis=-1)[..., 0]
    chosen_lp = jnp.where(has_legal[..., 0], chosen_lp, 0.0)
    return actions, chosen_lp, new_carry


def _aux_belief_loss(
    belief_preds: Dict[str, jnp.ndarray],
    cts_obs: Dict[str, jnp.ndarray],
    priv_obs: Dict[str, jnp.ndarray],
    active_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Supervised auxiliary belief loss on unrevealed opponent attributes.

    Args:
        active_mask: `(T, B, 2)` float32 (`1.0` iff `(phase != 0) & needs_action`).
    """
    # Opponent is side index 1 in viewer-relative encoding: shapes (T, B, 2, 6, ...)
    cts_ids = cts_obs["pokemon_ids"][..., 1, :, :]  # (T, B, 2, 6, 3)
    priv_ids = priv_obs["pokemon_ids"][..., 1, :, :]  # (T, B, 2, 6, 3)
    mon_valid = (cts_obs["pokemon_entities"][..., 1, :, 0] > 0.5) & (active_mask[..., None] > 0.5)

    # 1. Ability CE on currently hidden opponent abilities
    ab_true = priv_ids[..., 1]  # (T, B, 2, 6)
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

    # 3. Moves multi-label BCE (positive-weighted for sparse 4-of-521 targets)
    mv_vocab = belief_preds["moves"].shape[-1]
    priv_mv_ids = priv_obs["move_ids"][..., 1, :, :]  # (T, B, 2, 6, 4)
    mv_onehot = jax.nn.one_hot(jnp.clip(priv_mv_ids, 0, mv_vocab - 1), mv_vocab, dtype=jnp.float32)
    mv_valid_slot = (priv_mv_ids > 0)[..., None].astype(jnp.float32)
    mv_target = jnp.clip(jnp.sum(mv_onehot * mv_valid_slot, axis=-2), 0.0, 1.0)  # (..., 6, V)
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


def rnad_update(
    state: RNaDState,
    batch: RolloutBatch,
    dex: DexStaticTables,
    net_cfg: BattleNetConfig,
    cfg: RNaDConfig,
    *,
    actor_scan_fn: Callable[..., Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray], jnp.ndarray]] = actor_scan,
    critic_forward_fn: Callable[..., jnp.ndarray] = critic_forward,
) -> Tuple[RNaDState, Dict[str, jnp.ndarray]]:
    """Run one OpenSpiel-style R-NaD update step.

    Compile with `jax.jit(..., static_argnums=(3, 4))` (or static `actor_scan_fn`/`critic_forward_fn`).
    """
    # 1. Smooth moving anchor interpolation alpha in [0, 1]
    step_in_period = jnp.mod(state.step, cfg.m_period).astype(jnp.float32)
    alpha = jnp.minimum(1.0, 2.0 * step_in_period / float(max(cfg.m_period, 1)))

    is_battle_tb = batch.phase != 0  # (T, B)
    is_battle = jnp.broadcast_to(is_battle_tb[..., None], batch.actions.shape).astype(
        jnp.float32
    )  # (T, B, 2)
    active = (is_battle_tb[..., None] & batch.needs_action).astype(jnp.float32)  # (T, B, 2)
    legal = batch.obs["battle_mask"]  # (T, B, 2, A)
    safe_acts = jnp.clip(batch.actions, 0, legal.shape[-1] - 1)

    # 2. Anchor actors & Target critic forward passes (outside autodiff tape, learner carries!)
    prev_raw, _, _, final_carry_prev = actor_scan_fn(
        state.params_prev["actor"],
        state.carry_prev,
        batch.obs,
        batch.done,
        batch.phase,
        batch.needs_action,
        dex,
        net_cfg,
    )
    prev2_raw, _, _, final_carry_prev2 = actor_scan_fn(
        state.params_prev_["actor"],
        state.carry_prev_,
        batch.obs,
        batch.done,
        batch.phase,
        batch.needs_action,
        dex,
        net_cfg,
    )
    lp_prev, _ = _safe_masked_log_softmax(prev_raw, legal)
    lp_prev2, _ = _safe_masked_log_softmax(prev2_raw, legal)
    lp_reg = _mix_log_probs_linear(lp_prev, lp_prev2, alpha)

    # Target critic values for V-trace (T, B, 2) + final bootstrap (B, 2)
    v_tgt = critic_forward_fn(state.params_target["critic"], batch.priv_obs, dex, net_cfg)
    v_boot = critic_forward_fn(state.params_target["critic"], batch.last_priv_obs, dex, net_cfg)
    gamma_t = cfg.gamma * (1.0 - batch.done.astype(jnp.float32))[..., None]  # (T, B, 1)

    def _vtrace_body(
        carry: Tuple[jnp.ndarray, jnp.ndarray],
        inputs: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> Tuple[Tuple[jnp.ndarray, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]]:
        vs_next, v_next = carry
        r_t, v_t, g_t, rho_t, c_t, battle_t = inputs
        delta_t = rho_t * (r_t + g_t * v_next - v_t)
        vs_battle = v_t + delta_t + g_t * c_t * (vs_next - v_next)
        vs_t = jnp.where(battle_t > 0.5, vs_battle, v_t)
        return (vs_t, v_t), (vs_t, vs_next)

    # 3. Online Actor + Critic + Aux-Belief differentiable loss
    def _loss_fn(p: Dict[str, Any]) -> Tuple[jnp.ndarray, Tuple[Dict[str, jnp.ndarray], jnp.ndarray]]:
        online_raw, _, beliefs, final_carry_online = actor_scan_fn(
            p["actor"],
            state.carry_online,
            batch.obs,
            batch.done,
            batch.phase,
            batch.needs_action,
            dex,
            net_cfg,
        )
        v_pred = critic_forward_fn(p["critic"], batch.priv_obs, dex, net_cfg)

        lp_on, pi_on = _safe_masked_log_softmax(online_raw, legal)
        lp_on_sg = jax.lax.stop_gradient(lp_on)
        pi_on_sg = jax.lax.stop_gradient(pi_on)

        # Log-ratio over ALL legal actions (T, B, 2, A)
        log_ratio = jnp.where(legal, jnp.clip(lp_on_sg - lp_reg, -20.0, 20.0), 0.0)
        kl_taken = active * jnp.take_along_axis(log_ratio, safe_acts[..., None], axis=-1)[..., 0]
        kl_opp = kl_taken[..., ::-1]
        r_reg = batch.rewards - cfg.eta * kl_taken + cfg.eta * kl_opp  # exact zero-sum

        # Per-player and joint importance sampling ratios
        chosen_lp_on = jnp.take_along_axis(lp_on_sg, safe_acts[..., None], axis=-1)[..., 0]
        log_is_player = active * jnp.clip(chosen_lp_on - batch.behav_log_probs, -10.0, 10.0)
        is_player = jnp.exp(log_is_player)  # 1.0 when active == 0
        is_joint = is_player[..., 0:1] * is_player[..., 1:2]  # (T, B, 1)
        rho_joint = jnp.minimum(cfg.rho_bar, is_joint)
        c_joint = jnp.minimum(cfg.c_bar, is_joint)
        rho_opp = jnp.minimum(cfg.rho_bar, is_player[..., ::-1])  # (T, B, 2); 1.0 when opp waiting

        _, (v_targets, vs_next_all) = jax.lax.scan(
            _vtrace_body,
            (v_boot, v_boot),
            (r_reg, v_tgt, gamma_t, rho_joint, c_joint, is_battle),
            reverse=True,
        )
        v_targets = jax.lax.stop_gradient(v_targets)
        vs_next_all = jax.lax.stop_gradient(vs_next_all)

        # (a) V-trace Critic MSE loss (strictly masked to battle steps)
        v_denom = jnp.maximum(jnp.sum(is_battle), 1.0)
        v_loss = jnp.sum(is_battle * 0.5 * (v_pred - v_targets) ** 2) / v_denom

        # (b) Exact OpenSpiel NeuRD per-action Q_hat & thresholded zero-centered logit loss
        kl_mean = jnp.sum(jnp.where(legal, pi_on_sg * log_ratio, 0.0), axis=-1)  # (T, B, 2)
        baseline = v_tgt + cfg.eta * kl_mean
        delta_q = rho_opp * (batch.rewards + cfg.eta * kl_opp + gamma_t * vs_next_all - baseline)
        mu_taken = jnp.maximum(jnp.exp(jnp.clip(batch.behav_log_probs, -20.0, 0.0)), 1e-6)
        act_onehot = jax.nn.one_hot(safe_acts, legal.shape[-1], dtype=jnp.float32)

        q_hat = -cfg.eta * log_ratio + (act_onehot / mu_taken[..., None]) * delta_q[..., None]
        q_hat = jnp.where(legal, q_hat, 0.0)
        pi_dot_q = jnp.sum(jnp.where(legal, pi_on_sg * q_hat, 0.0), axis=-1, keepdims=True)
        adv_a = jnp.where(legal, q_hat - pi_dot_q, 0.0)
        adv_a = jax.lax.stop_gradient(jnp.clip(adv_a, -cfg.neurd_clip_adv, cfg.neurd_clip_adv))

        legal_f = legal.astype(jnp.float32)
        legal_cnt = jnp.maximum(jnp.sum(legal_f, axis=-1, keepdims=True), 1.0)
        mean_legal = jnp.sum(jnp.where(legal, online_raw, 0.0), axis=-1, keepdims=True) / legal_cnt
        centered = jnp.where(legal, online_raw - mean_legal, 0.0)

        can_update = (
            legal
            & ~((centered >= cfg.neurd_beta) & (adv_a > 0.0))
            & ~((centered <= -cfg.neurd_beta) & (adv_a < 0.0))
        )
        neurd_per_step = -jnp.sum(jnp.where(can_update, adv_a, 0.0) * centered, axis=-1)
        act_denom = jnp.maximum(jnp.sum(active), 1.0)
        neurd_loss = jnp.sum(active * neurd_per_step) / act_denom

        # (c) Auxiliary Belief loss on opponent hidden sets (strictly active player steps!)
        if cfg.belief_coef > 0.0:
            belief_loss = _aux_belief_loss(beliefs, batch.obs, batch.priv_obs, active)
        else:
            belief_loss = jnp.asarray(0.0, dtype=jnp.float32)

        # Diagnostics (policy entropy & mean KL to moving anchor)
        ent = -jnp.sum(jnp.where(legal, pi_on_sg * lp_on_sg, 0.0), axis=-1)
        mean_ent = jnp.sum(active * ent) / act_denom
        mean_kl = jnp.sum(jnp.abs(kl_taken)) / act_denom

        total_loss = neurd_loss + cfg.critic_coef * v_loss + cfg.belief_coef * belief_loss
        return total_loss, (
            {
                "loss_total": total_loss,
                "loss_neurd": neurd_loss,
                "loss_critic": v_loss,
                "loss_belief": belief_loss,
                "entropy": mean_ent,
                "mean_abs_kl": mean_kl,
                "alpha": alpha,
                "mean_v": jnp.sum(is_battle * v_pred) / v_denom,
            },
            jax.lax.stop_gradient(final_carry_online),
        )

    (_, (metrics, final_carry_online)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(state.params)

    # 4. Separate AdamW optimizers & gradient clipping for Actor and Critic
    critic_lr = cfg.lr if cfg.critic_lr is None else cfg.critic_lr
    critic_max_gnorm = cfg.max_grad_norm if cfg.critic_max_grad_norm is None else cfg.critic_max_grad_norm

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

    # 5. Polyak EMA target update
    new_target = jax.tree_util.tree_map(
        lambda tgt, cur: (1.0 - cfg.tau) * tgt + cfg.tau * cur,
        state.params_target,
        new_params,
    )

    # 6. Moving anchor rotation every `m_period` steps + learner-side carry continuation
    new_step = state.step + 1
    should_rotate = jnp.mod(new_step, cfg.m_period) == 0
    new_prev = jax.tree_util.tree_map(
        lambda cur, tgt: jnp.where(should_rotate, tgt, cur), state.params_prev, new_target
    )
    new_prev_ = jax.tree_util.tree_map(
        lambda cur, prev: jnp.where(should_rotate, prev, cur), state.params_prev_, state.params_prev
    )
    new_carry_online = final_carry_online
    new_carry_prev = jnp.where(should_rotate, final_carry_online, final_carry_prev)
    new_carry_prev_ = jnp.where(should_rotate, final_carry_prev, final_carry_prev2)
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
        step=new_step,
        m_step=new_m_step,
    )
    return new_state, metrics


# ---------------------------------------------------------------------------
# Full Resumable R-NaD Checkpoint Serialization (zero pickle)
# ---------------------------------------------------------------------------


def _opt_to_dict(opt: AdamWState) -> Dict[str, Any]:
    return {"m": opt.m, "v": opt.v, "step": opt.step}


def _dict_to_opt(d: Dict[str, Any]) -> AdamWState:
    return AdamWState(m=d["m"], v=d["v"], step=jnp.asarray(d["step"], dtype=jnp.int32))


def save_rnad_checkpoint(
    path: str | Path,
    state: RNaDState,
    preview_params: Optional[Dict[str, Any]] = None,
    preview_opt: Optional[AdamWState] = None,
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save full resumable R-NaD training state (`params`, `target`, `prev`, `prev_`, optimizers, step)."""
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
    if preview_params is not None:
        payload["preview_params"] = preview_params
    if preview_opt is not None:
        payload["preview_opt"] = _opt_to_dict(preview_opt)

    meta = dict(metadata or {})
    meta.update(
        {
            "checkpoint_version": CHECKPOINT_VERSION,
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
) -> Tuple[RNaDState, Optional[Dict[str, Any]], Optional[AdamWState], Dict[str, Any]]:
    """Load full resumable `RNaDState`, optional PreviewNet params/opt, and metadata.

    Learner carries are initialized to zeros of shape `(num_envs, 2, d_model)` for a fresh runner.
    """
    data, meta = load_checkpoint(path)
    cfg = net_cfg
    if cfg is None and "net_cfg" in meta:
        cfg = BattleNetConfig(**meta["net_cfg"])
    if cfg is None:
        raise ValueError("net_cfg must be provided if checkpoint metadata lacks 'net_cfg'")

    h0 = init_carry((int(num_envs), 2), cfg)
    state = RNaDState(
        params=data["params"],
        params_target=data["params_target"],
        params_prev=data["params_prev"],
        params_prev_=data["params_prev_"],
        opt_actor=_dict_to_opt(data["opt_actor"]),
        opt_critic=_dict_to_opt(data["opt_critic"]),
        carry_online=jnp.array(h0),
        carry_prev=jnp.array(h0),
        carry_prev_=jnp.array(h0),
        step=jnp.asarray(data["step"], dtype=jnp.int32),
        m_step=jnp.asarray(data["m_step"], dtype=jnp.int32),
    )
    preview_params = data.get("preview_params")
    preview_opt = _dict_to_opt(data["preview_opt"]) if "preview_opt" in data else None
    return state, preview_params, preview_opt, meta


# ---------------------------------------------------------------------------
# Standalone 2-Layer Team Preview Payoff + Policy Update
# ---------------------------------------------------------------------------


def preview_update_step(
    params: Dict[str, Any],
    opt_state: AdamWState,
    preview_obs: Dict[str, jnp.ndarray],
    own_pick_c60: jnp.ndarray,
    opp_pick_c60: jnp.ndarray,
    outcomes: jnp.ndarray,
    dex: DexStaticTables,
    preview_cfg: PreviewNetConfig,
    *,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Tuple[Dict[str, Any], AdamWState, Dict[str, jnp.ndarray]]:
    """Train the standalone 2-layer Team Preview network on `(preview_obs, own_c60, opp_c60, win)`.

    Jointly trains:
    1. Pairwise `60x60` win-probability payoff matrix `U` via BCE on `(own_c60, opp_c60) -> win`.
    2. Direct `60`-way policy head via outcome-weighted bandit cross-entropy (for fast sampling).
    """

    def _loss_fn(p: Dict[str, Any]) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
        U, pol_logits = preview_forward(p, preview_obs, dex, preview_cfg)
        b_idx = jnp.arange(outcomes.shape[0])
        pred_win = jnp.clip(U[b_idx, own_pick_c60, opp_pick_c60], 1e-6, 1.0 - 1e-6)
        bce = -jnp.mean(outcomes * jnp.log(pred_win) + (1.0 - outcomes) * jnp.log(1.0 - pred_win))

        # Policy head distills row-expected win advantage against empirical opponent picks
        lp = jax.nn.log_softmax(pol_logits, axis=-1)
        chosen_lp = lp[b_idx, own_pick_c60]
        adv = jax.lax.stop_gradient(outcomes - 0.5)
        pol_loss = -jnp.mean(adv * chosen_lp)
        ent = -jnp.mean(jnp.sum(jnp.exp(lp) * lp, axis=-1))

        total = bce + 0.1 * pol_loss - 0.01 * ent
        return total, {"preview_bce": bce, "preview_entropy": ent}

    (_, metrics), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params)
    new_params, new_opt, g_norm = adamw_update(
        params, grads, opt_state, lr=lr, weight_decay=weight_decay, max_grad_norm=1.0
    )
    metrics["preview_grad_norm"] = g_norm
    return new_params, new_opt, metrics


__all__ = [
    "CHECKPOINT_VERSION",
    "RNaDConfig",
    "RNaDState",
    "RolloutBatch",
    "init_rnad_state",
    "load_rnad_checkpoint",
    "preview_update_step",
    "rnad_update",
    "sample_battle_step",
    "save_rnad_checkpoint",
]
