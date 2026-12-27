"""Hierarchical Entity-Transformer + GRU Battle Network & Thin 2-Layer Team Preview Network.

Architecture Overview:
1. **BattleNet (`Actor` + decoupled `Asymmetric Privileged Critic`)**:
   - **Level 1 — Intra-Mon Move Encoder**: concatenates per-slot dynamic move features (`12`),
     static Dex move features (`48`), and zero-initialized residual `move_id` embeddings;
     runs lightweight attention pooling over each Pokémon's 4 moves.
   - **Level 2 — Battle Entity Transformer (Pre-LN RMSNorm + QK-Norm + SwiGLU)**:
     processes `17` entity tokens (`6` own mons + `6` opp mons + `1` global + `4` active moves
     fused with `move_physics`). Strictly permutation-equivariant across Pokémon slots (only
     side embeddings, zero slot-index positional encoding).
   - **Level 3 — Event Cross-Attention + Single-Layer GRU**:
     the `17` entities cross-attend `event_history (32, 10)` (with recency embeddings); a single
     GRU maintains cross-turn recurrent belief state `carry (..., d_model)` fused back into all
     entities before action & belief readouts.
   - **Entity Pointer Action Head (`16`)**:
     moves `0..3` & Mega `4..7` from active move tokens, switches `8..13` directly from own 6
     Pokémon tokens (`mon_id 0..5`), struggle `14` & noop `15` from global token.
   - **Aux-Belief Head** (Actor opponent tokens): predicts unrevealed opponent `(ability, item,
     moves multi-hot, speed)` supervised by `observe_privileged()`.
   - **Asymmetric Privileged Critic**: separate Entity Transformer consuming `observe_privileged()`
     with zero shared weights into the CTS Actor (zero hidden-info leakage).
2. **PreviewNet (Standalone Thin 2-Layer Cross-Team Set-Transformer)**:
   - Encodes all `12` preview Pokémon (`6` own full sets + `6` opp preview species), applies
     2 layers of Cross-Team Set-Attention, builds all `60` canonical `(lead, unordered bench pair)`
     lineup embeddings, and predicts both the `60x60` pairwise win-probability payoff matrix `U`
     (for `solve_zero_sum_qre`) and direct `60`-way canonical policy logits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp

from pokax.rl.dex_features import DexStaticTables, DexVocabSizes
from pokax.rl.nn import (
    cross_attn_block,
    embed,
    gru_cell,
    init_cross_attn_block,
    init_embedding,
    init_gru_cell,
    init_linear,
    init_rmsnorm,
    init_transformer_block,
    linear,
    rmsnorm,
    transformer_block,
)
from pokax.singles_63.constants import (
    CANONICAL_60_INDICES,
    EVENT_FEAT_DIM,
    EVENT_HISTORY_LEN,
    GLOBAL_DIM,
    MON_FEAT_DIM,
    MOVE_FEAT_DIM,
    MOVE_PHYSICS_DIM,
    PREVIEW_ORDERS,
)

# Static Dex feature dims (must match Rust `dex.rs`)
_SPECIES_STATIC_DIM = 27
_MOVE_STATIC_DIM = 48
_ITEM_STATIC_DIM = 5
_ABILITY_STATIC_DIM = 4

# Precomputed (60, 3) index table mapping canonical preview ID 0..59 -> (lead, back1, back2)
CANONICAL_ORDERS_JNP = jnp.asarray(
    [PREVIEW_ORDERS[int(i)] for i in CANONICAL_60_INDICES], dtype=jnp.int32
)


def _round_ff(d_model: int, ratio: float) -> int:
    raw = int(round(d_model * ratio))
    return max(32, ((raw + 15) // 16) * 16)


@dataclass(frozen=True)
class BattleNetConfig:
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 3
    d_move: int = 48
    d_id_embed: int = 16
    mlp_ratio: float = 8.0 / 3.0
    critic_d_model: int = 128
    critic_num_heads: int = 4
    critic_num_layers: int = 3


def _init_entity_trunk(
    key: jax.Array,
    vocab: DexVocabSizes,
    *,
    d_model: int,
    num_heads: int,
    num_layers: int,
    d_move: int,
    d_id_embed: int,
    mlp_ratio: float,
) -> Dict[str, Any]:
    """Shared structural constructor for both the CTS Actor trunk and Privileged Critic trunk."""
    d_ff = _round_ff(d_model, mlp_ratio)
    keys = jax.random.split(key, 14 + num_layers)
    ki = 0

    def next_k() -> jax.Array:
        nonlocal ki
        k = keys[ki]
        ki += 1
        return k

    # Zero-initialized residual ID embeddings so unseen entities in Reg M-E+ default cleanly to 0.
    move_in = MOVE_FEAT_DIM + _MOVE_STATIC_DIM + d_id_embed
    mon_in = (
        MON_FEAT_DIM
        + _SPECIES_STATIC_DIM
        + _ABILITY_STATIC_DIM
        + _ITEM_STATIC_DIM
        + 3 * d_id_embed
        + d_move
    )
    active_mv_in = d_move + MOVE_PHYSICS_DIM

    return {
        # Zero-init ID residual embeddings
        "sp_emb": init_embedding(next_k(), vocab.species_vocab, d_id_embed, scale=0.0),
        "ab_emb": init_embedding(next_k(), vocab.ability_vocab, d_id_embed, scale=0.0),
        "it_emb": init_embedding(next_k(), vocab.item_vocab, d_id_embed, scale=0.0),
        "mv_emb": init_embedding(next_k(), vocab.move_vocab, d_id_embed, scale=0.0),
        # Level 1: Intra-Mon 4-move encoder + attention pooling
        "move_proj": init_linear(next_k(), move_in, d_move),
        "move_pool_q": init_linear(next_k(), d_move, 1, bias=False),
        # Pokémon entity encoder (no slot positional encoding -> permutation equivariant!)
        "mon_fc1": init_linear(next_k(), mon_in, d_model),
        "mon_fc2": init_linear(next_k(), d_model, d_model),
        "side_emb": jax.random.normal(next_k(), (2, d_model), dtype=jnp.float32) * 0.02,
        # Global + Active-4-Move token projections
        "global_proj": init_linear(next_k(), GLOBAL_DIM, d_model),
        "active_mv_proj": init_linear(next_k(), active_mv_in, d_model),
        "active_mv_pos": jax.random.normal(next_k(), (4, d_model), dtype=jnp.float32) * 0.02,
        # Level 2: Entity Transformer blocks over 17 tokens
        "blocks": [
            init_transformer_block(next_k(), d_model, num_heads, d_ff) for _ in range(num_layers)
        ],
        # Level 3a: Event History Cross-Attention (17 entities attending 32 events)
        "event_proj": init_linear(next_k(), EVENT_FEAT_DIM, d_model),
        "event_pos": jax.random.normal(next_k(), (EVENT_HISTORY_LEN, d_model), dtype=jnp.float32)
        * 0.02,
        "event_xattn": init_cross_attn_block(next_k(), d_model, num_heads, d_ff),
        "out_norm": init_rmsnorm(d_model),
    }


def _encode_entities(
    p: Dict[str, Any],
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    num_heads: int,
) -> jnp.ndarray:
    """Encode structured observation into `17` contextualized entity tokens `(..., 17, d_model)`.

    Token order:
        `0..6`   : own 6 Pokémon (aligned with `SWITCH_0..5`)
        `6..12`  : opponent 6 Pokémon
        `12`     : global field/turn/side-conditions token
        `13..17` : own active Pokémon's 4 moves fused with `move_physics` (`MOVE_0..3` / `MEGA_0..3`)
    """
    mon_e = obs["pokemon_entities"]  # (..., 2, 6, 49)
    mon_ids = obs["pokemon_ids"]  # (..., 2, 6, 3)
    mov_e = obs["move_entities"]  # (..., 2, 6, 4, 12)
    mov_ids = obs["move_ids"]  # (..., 2, 6, 4)
    phys = obs["move_physics"]  # (..., 4, 12)
    glb = obs["global"]  # (..., 44)
    hist = obs["event_history"]  # (..., 32, 10)

    lead = glb.shape[:-1]

    # --- Level 1: Intra-Mon 4-Move Encoder & Attention Pooling ---
    mv_static = embed(dex.move_features, mov_ids)  # (..., 2, 6, 4, 48)
    mv_res = embed(p["mv_emb"], mov_ids)  # (..., 2, 6, 4, d_id)
    mv_in = jnp.concatenate([mov_e, mv_static, mv_res], axis=-1)
    mv_h = jax.nn.silu(linear(p["move_proj"], mv_in))  # (..., 2, 6, 4, d_move)

    mv_known = mov_e[..., 0] > 0.5  # (..., 2, 6, 4)
    mv_scores = linear(p["move_pool_q"], mv_h)[..., 0]  # (..., 2, 6, 4)
    has_mv = jnp.any(mv_known, axis=-1, keepdims=True)
    mv_weights = jax.nn.softmax(jnp.where(mv_known, mv_scores, -1e9), axis=-1)
    mv_weights = jnp.where(has_mv & mv_known, mv_weights, 0.0)
    mon_mv_pool = jnp.einsum("...k,...kd->...d", mv_weights, mv_h)  # (..., 2, 6, d_move)

    # --- Pokémon Tokens (2, 6, d_model) — NO slot positional encoding! ---
    sp_ids = mon_ids[..., 0]
    ab_ids = mon_ids[..., 1]
    it_ids = mon_ids[..., 2]
    mon_in = jnp.concatenate(
        [
            mon_e,
            embed(dex.species_features, sp_ids),
            embed(dex.ability_features, ab_ids),
            embed(dex.item_features, it_ids),
            embed(p["sp_emb"], sp_ids),
            embed(p["ab_emb"], ab_ids),
            embed(p["it_emb"], it_ids),
            mon_mv_pool,
        ],
        axis=-1,
    )
    mon_tok = linear(p["mon_fc2"], jax.nn.silu(linear(p["mon_fc1"], mon_in)))  # (..., 2, 6, D)
    side_e = p["side_emb"].reshape((1,) * len(lead) + (2, 1, -1))
    mon_tok = mon_tok + side_e
    own_tok = mon_tok[..., 0, :, :]  # (..., 6, D)
    opp_tok = mon_tok[..., 1, :, :]  # (..., 6, D)

    # --- Active 4 Move Tokens (permutation-invariant gather via own `is_active` indicator!) ---
    own_is_active = mon_e[..., 0, :, 1]  # (..., 6)
    active_mv_h = jnp.einsum("...m,...mkd->...kd", own_is_active, mv_h[..., 0, :, :, :])  # (..., 4, d_move)
    active_mv_tok = linear(p["active_mv_proj"], jnp.concatenate([active_mv_h, phys], axis=-1))
    active_mv_tok = active_mv_tok + p["active_mv_pos"].reshape((1,) * len(lead) + (4, -1))

    # --- Global Token (..., 1, D) ---
    glb_tok = linear(p["global_proj"], glb)[..., None, :]

    # Concatenate into 17 entity tokens
    tokens = jnp.concatenate([own_tok, opp_tok, glb_tok, active_mv_tok], axis=-2)  # (..., 17, D)

    # Entity validity mask (mons valid iff slot occupied; global & active moves always valid)
    mon_valid = (mon_e[..., 0] > 0.5).reshape(*lead, 12)
    tail_valid = jnp.ones((*lead, 5), dtype=jnp.bool_)
    token_mask = jnp.concatenate([mon_valid, tail_valid], axis=-1)  # (..., 17)

    # --- Level 2: Entity Transformer ---
    for blk in p["blocks"]:
        tokens = transformer_block(blk, tokens, num_heads, token_mask=token_mask)

    # --- Level 3a: Event History Cross-Attention ---
    ev_mask = hist[..., 0] > 0.0  # (..., 32)
    ev_tok = linear(p["event_proj"], hist) + p["event_pos"].reshape(
        (1,) * len(lead) + (EVENT_HISTORY_LEN, -1)
    )
    tokens = cross_attn_block(p["event_xattn"], tokens, ev_tok, num_heads, kv_mask=ev_mask)
    return rmsnorm(p["out_norm"], tokens)


def init_battle_params(
    key: jax.Array,
    vocab: DexVocabSizes,
    config: BattleNetConfig = BattleNetConfig(),
) -> Dict[str, Any]:
    """Initialize completely decoupled CTS Actor + Asymmetric Privileged Critic parameters."""
    k_act_trunk, k_gru, k_carry_proj, k_heads, k_belief, k_crit_trunk, k_v = jax.random.split(
        key, 7
    )
    kh1, kh2, kh3, kh4 = jax.random.split(k_heads, 4)
    kb1, kb2, kb3, kb4 = jax.random.split(k_belief, 4)
    d = config.d_model

    actor = {
        "trunk": _init_entity_trunk(
            k_act_trunk,
            vocab,
            d_model=d,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            d_move=config.d_move,
            d_id_embed=config.d_id_embed,
            mlp_ratio=config.mlp_ratio,
        ),
        # Level 3b: Single-layer GRU carrying cross-turn belief memory
        "gru": init_gru_cell(k_gru, d, d),
        "carry_proj": init_linear(k_carry_proj, d, d, scale=0.5, bias=False),
        "post_gru_norm": init_rmsnorm(d),
        # Entity Pointer Action Heads (near-zero init for uniform initial policy)
        "move_head": init_linear(kh1, d, 1, scale=0.01),
        "mega_head": init_linear(kh2, d, 1, scale=0.01),
        "switch_head": init_linear(kh3, d, 1, scale=0.01),
        "special_head": init_linear(kh4, d, 2, scale=0.01),
        # Aux-Belief Heads on Opponent Entity Tokens (supervised by observe_privileged)
        "belief_ability": init_linear(kb1, d, vocab.ability_vocab, scale=0.1),
        "belief_item": init_linear(kb2, d, vocab.item_vocab, scale=0.1),
        "belief_moves": init_linear(kb3, d, vocab.move_vocab, scale=0.1),
        "belief_speed": init_linear(kb4, d, 1, scale=0.1),
    }

    critic = {
        "trunk": _init_entity_trunk(
            k_crit_trunk,
            vocab,
            d_model=config.critic_d_model,
            num_heads=config.critic_num_heads,
            num_layers=config.critic_num_layers,
            d_move=config.d_move,
            d_id_embed=config.d_id_embed,
            mlp_ratio=config.mlp_ratio,
        ),
        # Unbounded scalar value head (zero-init for smooth R-NaD start)
        "value_head": init_linear(k_v, config.critic_d_model, 1, scale=0.0),
    }

    return {"actor": actor, "critic": critic}


def init_carry(batch_shape: Tuple[int, ...], config: BattleNetConfig) -> jnp.ndarray:
    """Create a zero-initialized GRU carry tensor of shape `(*batch_shape, d_model)`."""
    return jnp.zeros((*batch_shape, config.d_model), dtype=jnp.float32)


def actor_step(
    actor_params: Dict[str, Any],
    carry: jnp.ndarray,
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    config: BattleNetConfig,
    *,
    update_carry_mask: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Single-step CTS Actor forward pass over arbitrary leading batch shape.

    Returns:
        raw_logits:    `(..., 16)` unmasked entity-pointer logits
        masked_logits: `(..., 16)` with illegal actions set to `-1e9`
        new_carry:     `(..., d_model)` updated GRU belief state
        belief_preds:  dict of opponent belief predictions (`ability`, `item`, `moves`, `speed`)
    """
    entities = _encode_entities(actor_params["trunk"], obs, dex, config.num_heads)  # (..., 17, D)
    global_ctx = entities[..., 12, :]  # (..., D)

    cand_carry = gru_cell(actor_params["gru"], carry, global_ctx)
    if update_carry_mask is not None:
        new_carry = jnp.where(update_carry_mask[..., None], cand_carry, carry)
    else:
        new_carry = cand_carry

    # Fuse recurrent memory back into all 17 entities (permutation-equivariant!)
    carry_delta = linear(actor_params["carry_proj"], new_carry)[..., None, :]
    fused = rmsnorm(actor_params["post_gru_norm"], entities + carry_delta)

    own_tokens = fused[..., 0:6, :]  # (..., 6, D)
    opp_tokens = fused[..., 6:12, :]  # (..., 6, D)
    glb_token = fused[..., 12, :]  # (..., D)
    act_mv_tokens = fused[..., 13:17, :]  # (..., 4, D)

    move_logits = linear(actor_params["move_head"], act_mv_tokens)[..., 0]  # (..., 4)
    mega_logits = linear(actor_params["mega_head"], act_mv_tokens)[..., 0]  # (..., 4)
    switch_logits = linear(actor_params["switch_head"], own_tokens)[..., 0]  # (..., 6)
    special_logits = linear(actor_params["special_head"], glb_token)  # (..., 2)

    raw_logits = jnp.concatenate(
        [move_logits, mega_logits, switch_logits, special_logits], axis=-1
    )  # (..., 16)
    battle_mask = obs["battle_mask"]
    masked_logits = jnp.where(battle_mask, raw_logits, -1e9)

    belief_preds = {
        "ability": linear(actor_params["belief_ability"], opp_tokens),  # (..., 6, ab_vocab)
        "item": linear(actor_params["belief_item"], opp_tokens),  # (..., 6, it_vocab)
        "moves": linear(actor_params["belief_moves"], opp_tokens),  # (..., 6, mv_vocab)
        "speed": linear(actor_params["belief_speed"], opp_tokens)[..., 0],  # (..., 6)
    }
    return raw_logits, masked_logits, new_carry, belief_preds


def actor_scan(
    actor_params: Dict[str, Any],
    init_h: jnp.ndarray,
    traj_obs: Dict[str, jnp.ndarray],
    traj_done: jnp.ndarray,
    traj_phase: jnp.ndarray,
    traj_needs_action: jnp.ndarray,
    dex: DexStaticTables,
    config: BattleNetConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray], jnp.ndarray]:
    """Scan the recurrent CTS Actor over trajectory horizon `T` with exact episode carry resets.

    Updates the GRU carry strictly when `(phase != 0) & needs_action` (matching deployment),
    and resets carry to `0.0` for any environment whose episode ended on transition `t -> t+1`.

    Args:
        init_h:            `(B, 2, d_model)` GRU state entering step `t = 0`.
        traj_obs:          dict of `(T, B, 2, ...)` observations.
        traj_done:         `(T, B)` bool — `True` if stepping at `t` terminated the episode.
        traj_phase:        `(T, B)` int32 — phase at step `t` (`0` = TeamPreview).
        traj_needs_action: `(T, B, 2)` bool — `True` if player `p` acts at step `t`.
    """

    def _scan_body(
        carry: jnp.ndarray,
        inputs: Tuple[Dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray]]]:
        obs_t, done_t, phase_t, needs_t = inputs
        update_mask = (phase_t != 0)[:, None] & needs_t  # (B, 2)
        raw_logits, masked_logits, next_carry, belief = actor_step(
            actor_params,
            carry,
            obs_t,
            dex,
            config,
            update_carry_mask=update_mask,
        )
        # Reset GRU carry to 0.0 for any environment whose episode ended on transition t -> t+1
        reset_mask = done_t[:, None, None]  # (B, 1, 1)
        next_carry = jnp.where(reset_mask, 0.0, next_carry)
        return next_carry, (raw_logits, masked_logits, belief)

    final_carry, (raw_logits, masked_logits, beliefs) = jax.lax.scan(
        _scan_body,
        init_h,
        (traj_obs, traj_done, traj_phase, traj_needs_action),
    )
    return raw_logits, masked_logits, beliefs, final_carry


def critic_forward(
    critic_params: Dict[str, Any],
    priv_obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    config: BattleNetConfig,
) -> jnp.ndarray:
    """Asymmetric Privileged Critic forward pass over arbitrary leading shape `(...,)`.

    Consumes `observe_privileged()` (full omniscient sets of both teams) with zero shared
    weights with the CTS Actor. Returns scalar value estimate `(...,)`.
    """
    entities = _encode_entities(
        critic_params["trunk"], priv_obs, dex, config.critic_num_heads
    )  # (..., 17, D_c)
    glb = entities[..., 12, :]
    return linear(critic_params["value_head"], glb)[..., 0]


# ---------------------------------------------------------------------------
# Standalone Thin 2-Layer Team Preview Cross-Team Set-Transformer (6-choose-3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreviewNetConfig:
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 2
    d_move: int = 32
    d_id_embed: int = 16
    mlp_ratio: float = 2.0


def init_preview_params(
    key: jax.Array,
    vocab: DexVocabSizes,
    config: PreviewNetConfig = PreviewNetConfig(),
) -> Dict[str, Any]:
    """Initialize the standalone lightweight 2-layer Cross-Team Set-Transformer for 6-choose-3."""
    d = config.d_model
    d_ff = _round_ff(d, config.mlp_ratio)
    keys = jax.random.split(key, 15 + config.num_layers)
    ki = 0

    def next_k() -> jax.Array:
        nonlocal ki
        k = keys[ki]
        ki += 1
        return k

    move_in = MOVE_FEAT_DIM + _MOVE_STATIC_DIM + config.d_id_embed
    mon_in = (
        MON_FEAT_DIM
        + _SPECIES_STATIC_DIM
        + _ABILITY_STATIC_DIM
        + _ITEM_STATIC_DIM
        + 3 * config.d_id_embed
        + config.d_move
    )
    return {
        "sp_emb": init_embedding(next_k(), vocab.species_vocab, config.d_id_embed, scale=0.0),
        "ab_emb": init_embedding(next_k(), vocab.ability_vocab, config.d_id_embed, scale=0.0),
        "it_emb": init_embedding(next_k(), vocab.item_vocab, config.d_id_embed, scale=0.0),
        "mv_emb": init_embedding(next_k(), vocab.move_vocab, config.d_id_embed, scale=0.0),
        "move_proj": init_linear(next_k(), move_in, config.d_move),
        "move_pool_q": init_linear(next_k(), config.d_move, 1, bias=False),
        "mon_fc": init_linear(next_k(), mon_in, d),
        "side_emb": jax.random.normal(next_k(), (2, d), dtype=jnp.float32) * 0.02,
        "blocks": [
            init_transformer_block(next_k(), d, config.num_heads, d_ff)
            for _ in range(config.num_layers)
        ],
        "out_norm": init_rmsnorm(d),
        # Symmetric lineup encoder: [lead, 0.5*(b1+b2), max(b1,b2)] -> d
        "lineup_fc": init_linear(next_k(), 3 * d, d),
        # Bilinear 60x60 win-probability head + direct 60-way policy head
        "bilin_w": init_linear(next_k(), d, d, scale=0.2, bias=False),
        "payoff_bias": jnp.zeros((1,), dtype=jnp.float32),
        "policy_head": init_linear(next_k(), d, 1, scale=0.01),
    }


def preview_forward(
    params: Dict[str, Any],
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    config: PreviewNetConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Forward pass for Team Preview over arbitrary leading batch shape `(...,)`.

    Returns:
        payoff_matrix: `(..., 60, 60)` win probabilities `U[i, j] in (0, 1)` for QRE/Nash solving.
        policy_logits: `(..., 60)` direct canonical-60 selection logits.
    """
    mon_e = obs["pokemon_entities"]  # (..., 2, 6, 49)
    mon_ids = obs["pokemon_ids"]  # (..., 2, 6, 3)
    mov_e = obs["move_entities"]  # (..., 2, 6, 4, 12)
    mov_ids = obs["move_ids"]  # (..., 2, 6, 4)
    lead = mon_e.shape[:-3]

    mv_in = jnp.concatenate(
        [mov_e, embed(dex.move_features, mov_ids), embed(params["mv_emb"], mov_ids)], axis=-1
    )
    mv_h = jax.nn.silu(linear(params["move_proj"], mv_in))
    mv_known = mov_e[..., 0] > 0.5
    mv_scores = linear(params["move_pool_q"], mv_h)[..., 0]
    has_mv = jnp.any(mv_known, axis=-1, keepdims=True)
    mv_w = jnp.where(has_mv & mv_known, jax.nn.softmax(jnp.where(mv_known, mv_scores, -1e9), axis=-1), 0.0)
    mon_mv_pool = jnp.einsum("...k,...kd->...d", mv_w, mv_h)

    sp_ids, ab_ids, it_ids = mon_ids[..., 0], mon_ids[..., 1], mon_ids[..., 2]
    mon_in = jnp.concatenate(
        [
            mon_e,
            embed(dex.species_features, sp_ids),
            embed(dex.ability_features, ab_ids),
            embed(dex.item_features, it_ids),
            embed(params["sp_emb"], sp_ids),
            embed(params["ab_emb"], ab_ids),
            embed(params["it_emb"], it_ids),
            mon_mv_pool,
        ],
        axis=-1,
    )
    tok = jax.nn.silu(linear(params["mon_fc"], mon_in))
    tok = tok + params["side_emb"].reshape((1,) * len(lead) + (2, 1, -1))
    flat_tok = tok.reshape(*lead, 12, config.d_model)
    valid = (mon_e[..., 0] > 0.5).reshape(*lead, 12)

    for blk in params["blocks"]:
        flat_tok = transformer_block(blk, flat_tok, config.num_heads, token_mask=valid)
    flat_tok = rmsnorm(params["out_norm"], flat_tok)

    own_tok = flat_tok[..., 0:6, :]  # (..., 6, D)
    opp_tok = flat_tok[..., 6:12, :]  # (..., 6, D)

    def _encode_60(team_tok: jnp.ndarray) -> jnp.ndarray:
        leads = jnp.take(team_tok, CANONICAL_ORDERS_JNP[:, 0], axis=-2)  # (..., 60, D)
        b1 = jnp.take(team_tok, CANONICAL_ORDERS_JNP[:, 1], axis=-2)
        b2 = jnp.take(team_tok, CANONICAL_ORDERS_JNP[:, 2], axis=-2)
        b_mean = 0.5 * (b1 + b2)
        b_max = jnp.maximum(b1, b2)
        return jax.nn.silu(
            linear(params["lineup_fc"], jnp.concatenate([leads, b_mean, b_max], axis=-1))
        )

    e_own = _encode_60(own_tok)  # (..., 60, D)
    e_opp = _encode_60(opp_tok)  # (..., 60, D)

    payoff_logits = (
        jnp.einsum("...id,...jd->...ij", linear(params["bilin_w"], e_own), e_opp)
        + params["payoff_bias"]
    )
    payoff_matrix = jax.nn.sigmoid(payoff_logits)  # (..., 60, 60)
    policy_logits = linear(params["policy_head"], e_own)[..., 0]  # (..., 60)
    return payoff_matrix, policy_logits


__all__ = [
    "BattleNetConfig",
    "CANONICAL_ORDERS_JNP",
    "PreviewNetConfig",
    "actor_scan",
    "actor_step",
    "critic_forward",
    "init_battle_params",
    "init_carry",
    "init_preview_params",
    "preview_forward",
]
