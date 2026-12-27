"""Hierarchical Entity-Transformer + GRU Battle Network (Unified Team Preview + In-Battle).

Architecture Overview:
1. **Level 1 — Intra-Mon Move Encoder**: concatenates per-slot dynamic move features (`12`),
   static Dex move features (`48`), and zero-initialized residual `move_id` embeddings;
   runs lightweight attention pooling over each Pokémon's 4 moves.
2. **Level 2 — Battle Entity Transformer (Pre-LN RMSNorm + QK-Norm + SwiGLU)**:
   processes `17` entity tokens (`6` own mons + `6` opp mons + `1` global + `4` active moves
   fused with `move_physics`). Strictly permutation-equivariant across Pokémon slots (only
   side embeddings, zero slot-index positional encoding).
3. **Level 3 — Structured Event Cross-Attention + Single-Layer GRU**:
   the `17` entities cross-attend newest-first `event_ids (64, 4)` + `event_feats (64, 8)` with
   categorical event-type/side/move embeddings, entity-token gather (preserving full Pokémon-slot
   permutation equivariance even with non-empty event history), and true relative recency positions;
   a single GRU maintains cross-turn recurrent belief state `carry (..., d_model)` fused back into
   all entities before action & belief readouts.
4. **Unified Action Heads (Team Preview `60/120` + In-Battle `16`)**:
   - **Team Preview Lineup Head** scores ordered triples or pools the two reserves symmetrically
     for checkpoints trained on canonical lineups.
   - **Entity Pointer Battle Head (`16`)**: moves `0..3` & Mega `4..7` from active move tokens,
     switches `8..13` directly from own 6 Pokémon tokens (`mon_id 0..5`), struggle `14` & noop `15`
     from global token.
5. **Aux-Belief Head** (Actor opponent tokens): predicts unrevealed opponent `(ability, item,
   moves multi-hot, speed)` supervised by `observe_privileged()`.
6. **Asymmetric Privileged Critic** (`critic_history_mode` in `{"none", "gru", "actor_carry"}`):
   separate Entity Transformer consuming `observe_privileged()` with zero shared weights into
   the CTS Actor (zero hidden-info leakage).
   - `"none"`: pure-state critic baseline.
   - `"gru"`: dedicated critic GRU updated on non-terminal steps and reset on `done`.
   - `"actor_carry"`: consumes stop-gradiented `(h_own, h_opp)` actor carries concatenated to
     the global critic context.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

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
    EVENT_TYPE_VOCAB,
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

ORDERED_LINEUPS = jnp.asarray(PREVIEW_ORDERS, dtype=jnp.int32)

VALID_CRITIC_HISTORY_MODES = ("none", "gru", "actor_carry")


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
    critic_history_mode: str = "gru"
    ordered_preview: bool = False  # Missing in legacy checkpoint metadata.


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
    keys = jax.random.split(key, 17 + num_layers)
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
        + _MOVE_STATIC_DIM
        + 4 * d_id_embed
        + d_move
    )
    active_mv_in = d_move + MOVE_PHYSICS_DIM
    event_in = EVENT_FEAT_DIM + 2 * d_id_embed + _MOVE_STATIC_DIM + d_id_embed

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
        # Level 3a: Structured Event Cross-Attention (17 entities attending 64 newest-first events)
        "ev_type_emb": init_embedding(next_k(), EVENT_TYPE_VOCAB, d_id_embed, scale=0.02),
        "ev_side_emb": init_embedding(next_k(), 3, d_id_embed, scale=0.02),
        "event_proj": init_linear(next_k(), event_in, d_model),
        "event_mon_proj": init_linear(next_k(), d_model, d_model, scale=0.5, bias=False),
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
    mon_e = obs["pokemon_entities"]  # (..., 2, 6, 52)
    mon_ids = obs["pokemon_ids"]  # (..., 2, 6, 4) [species, ability, item, last_move]
    mov_e = obs["move_entities"]  # (..., 2, 6, 4, 12)
    mov_ids = obs["move_ids"]  # (..., 2, 6, 4)
    phys = obs["move_physics"]  # (..., 4, 12)
    glb = obs["global"]  # (..., 44)
    ev_ids = obs["event_ids"]  # (..., 64, 4) [type, rel_side, mon_slot, move_id]
    ev_feats = obs["event_feats"]  # (..., 64, 8)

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
    last_mv_ids = mon_ids[..., 3]
    mon_in = jnp.concatenate(
        [
            mon_e,
            embed(dex.species_features, sp_ids),
            embed(dex.ability_features, ab_ids),
            embed(dex.item_features, it_ids),
            embed(dex.move_features, last_mv_ids),
            embed(p["sp_emb"], sp_ids),
            embed(p["ab_emb"], ab_ids),
            embed(p["it_emb"], it_ids),
            embed(p["mv_emb"], last_mv_ids),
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
    active_mv_h = jnp.einsum("...m,...mkd->...kd", own_is_active, mv_h[..., 0, :, :, :])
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

    # --- Level 3a: Permutation-Equivariant Structured Event Cross-Attention ---
    ev_type = ev_ids[..., 0]
    ev_side = ev_ids[..., 1]
    ev_mon_slot = ev_ids[..., 2]
    ev_mv = ev_ids[..., 3]
    ev_mask = ev_type > 0  # (..., 64)

    # Gather referenced Pokémon entity token directly from `tokens[..., 0:12, :]` (no raw slot index!)
    has_mon = (ev_side > 0) & (ev_mon_slot > 0)
    flat_mon_idx = jnp.clip((ev_side - 1) * 6 + (ev_mon_slot - 1), 0, 11)
    safe_mon_idx = jnp.where(has_mon, flat_mon_idx, 0)
    mon_pool = tokens[..., 0:12, :]  # (..., 12, D)
    mon_idx_exp = jnp.broadcast_to(safe_mon_idx[..., None], (*ev_type.shape, mon_pool.shape[-1]))
    ev_mon_ctx = jnp.take_along_axis(mon_pool, mon_idx_exp, axis=-2)
    ev_mon_ctx = jnp.where(has_mon[..., None], ev_mon_ctx, 0.0)

    ev_in = jnp.concatenate(
        [
            ev_feats,
            embed(p["ev_type_emb"], ev_type),
            embed(p["ev_side_emb"], ev_side),
            embed(dex.move_features, ev_mv),
            embed(p["mv_emb"], ev_mv),
        ],
        axis=-1,
    )
    ev_tok = (
        linear(p["event_proj"], ev_in)
        + linear(p["event_mon_proj"], ev_mon_ctx)
        + p["event_pos"].reshape((1,) * len(lead) + (EVENT_HISTORY_LEN, -1))
    )
    tokens = cross_attn_block(p["event_xattn"], tokens, ev_tok, num_heads, kv_mask=ev_mask)
    return rmsnorm(p["out_norm"], tokens)


def init_battle_params(
    key: jax.Array,
    vocab: DexVocabSizes,
    config: BattleNetConfig = BattleNetConfig(),
) -> Dict[str, Any]:
    """Initialize decoupled CTS Actor (unified Preview+Battle) + Asymmetric Privileged Critic."""
    if config.critic_history_mode not in VALID_CRITIC_HISTORY_MODES:
        raise ValueError(
            f"critic_history_mode must be one of {VALID_CRITIC_HISTORY_MODES}, "
            f"got {config.critic_history_mode!r}"
        )

    k_act_trunk, k_gru, k_carry_proj, k_heads, k_prev, k_belief, k_crit_trunk, k_crit_h, k_v = (
        jax.random.split(key, 9)
    )
    kh1, kh2, kh3, kh4 = jax.random.split(k_heads, 4)
    kp1, kp2 = jax.random.split(k_prev, 2)
    kb1, kb2, kb3, kb4 = jax.random.split(k_belief, 4)
    d = config.d_model
    d_c = config.critic_d_model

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
        # Entity Pointer Battle Action Heads (near-zero init for uniform initial policy)
        "move_head": init_linear(kh1, d, 1, scale=0.01),
        "mega_head": init_linear(kh2, d, 1, scale=0.01),
        "switch_head": init_linear(kh3, d, 1, scale=0.01),
        "special_head": init_linear(kh4, d, 2, scale=0.01),
        # Shared lineup scorer (three member-width vectors)
        "preview_lineup_fc": init_linear(kp1, 3 * d, d),
        "preview_head": init_linear(kp2, d, 1, scale=0.01),
        # Aux-Belief Heads on Opponent Entity Tokens (supervised by observe_privileged)
        "belief_ability": init_linear(kb1, d, vocab.ability_vocab, scale=0.1),
        "belief_item": init_linear(kb2, d, vocab.item_vocab, scale=0.1),
        "belief_moves": init_linear(kb3, d, vocab.move_vocab, scale=0.1),
        "belief_speed": init_linear(kb4, d, 1, scale=0.1),
    }

    critic: Dict[str, Any] = {
        "trunk": _init_entity_trunk(
            k_crit_trunk,
            vocab,
            d_model=d_c,
            num_heads=config.critic_num_heads,
            num_layers=config.critic_num_layers,
            d_move=config.d_move,
            d_id_embed=config.d_id_embed,
            mlp_ratio=config.mlp_ratio,
        ),
        # Unbounded scalar value head (zero-init for smooth R-NaD start)
        "value_head": init_linear(k_v, d_c, 1, scale=0.0),
    }
    if config.critic_history_mode == "gru":
        critic["gru"] = init_gru_cell(k_crit_h, d_c, d_c)
        critic["post_gru_norm"] = init_rmsnorm(d_c)
    elif config.critic_history_mode == "actor_carry":
        critic["hist_proj"] = init_linear(k_crit_h, 2 * d, d_c, scale=0.5, bias=False)
        critic["post_hist_norm"] = init_rmsnorm(d_c)

    return {"actor": actor, "critic": critic}


def init_carry(batch_shape: Tuple[int, ...], config: BattleNetConfig) -> jnp.ndarray:
    """Create a zero-initialized Actor GRU carry tensor of shape `(*batch_shape, d_model)`."""
    return jnp.zeros((*batch_shape, config.d_model), dtype=jnp.float32)


def init_critic_carry(batch_shape: Tuple[int, ...], config: BattleNetConfig) -> jnp.ndarray:
    """Create a zero-initialized Critic GRU carry tensor of shape `(*batch_shape, critic_d_model)`."""
    return jnp.zeros((*batch_shape, config.critic_d_model), dtype=jnp.float32)


def actor_step(
    actor_params: Dict[str, Any],
    carry: jnp.ndarray,
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    config: BattleNetConfig,
    *,
    update_carry_mask: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Single-step unified CTS Actor forward pass over arbitrary leading batch shape.

    Returns:
        battle_raw:    `(..., 16)` unmasked entity-pointer battle logits
        battle_masked: `(..., 16)` with illegal battle actions set to `-1e9`
        preview_raw:   `(..., 60 or 120)` unmasked Team Preview logits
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

    battle_raw = jnp.concatenate(
        [move_logits, mega_logits, switch_logits, special_logits], axis=-1
    )  # (..., 16)
    battle_mask = obs["battle_mask"]
    battle_masked = jnp.where(battle_mask, battle_raw, -1e9)

    orders = ORDERED_LINEUPS if config.ordered_preview else CANONICAL_ORDERS_JNP
    leads, b1, b2 = (jnp.take(own_tokens, orders[:, i], axis=-2) for i in range(3))
    # Illusion depends on the last live reserve. Preserve the original pooling for old weights.
    bench = [b1, b2] if config.ordered_preview else [0.5 * (b1 + b2), jnp.maximum(b1, b2)]
    lineup_in = jnp.concatenate([leads, *bench], axis=-1)
    lineup_h = jax.nn.silu(linear(actor_params["preview_lineup_fc"], lineup_in))
    preview_raw = linear(actor_params["preview_head"], lineup_h)[..., 0]

    belief_preds = {
        "ability": linear(actor_params["belief_ability"], opp_tokens),  # (..., 6, ab_vocab)
        "item": linear(actor_params["belief_item"], opp_tokens),  # (..., 6, it_vocab)
        "moves": linear(actor_params["belief_moves"], opp_tokens),  # (..., 6, mv_vocab)
        "speed": linear(actor_params["belief_speed"], opp_tokens)[..., 0],  # (..., 6)
    }
    return battle_raw, battle_masked, preview_raw, new_carry, belief_preds


def actor_scan(
    actor_params: Dict[str, Any],
    init_h: jnp.ndarray,
    traj_obs: Dict[str, jnp.ndarray],
    traj_done: jnp.ndarray,
    traj_phase: jnp.ndarray,
    traj_needs_action: jnp.ndarray,
    dex: DexStaticTables,
    config: BattleNetConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray]:
    """Scan the unified CTS Actor over trajectory horizon `T` with exact episode carry resets.

    Updates the GRU carry strictly when `(phase != 0) & needs_action` (matching deployment),
    and resets carry to `0.0` for any environment whose episode ended on transition `t -> t+1`.

    Returns:
        battle_raw:  `(T, B, 2, 16)`
        preview_raw: `(T, B, 2, 60 or 120)`
        beliefs:     dict of `(T, B, 2, 6, ...)`
        all_carries: `(T, B, 2, d_model)` post-step carries (pre-done-reset) for `"actor_carry"` critic
        final_carry: `(B, 2, d_model)` carry entering next chunk (post-done-reset)
    """

    def _scan_body(
        carry: jnp.ndarray,
        inputs: Tuple[Dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray], jnp.ndarray]]:
        obs_t, done_t, phase_t, needs_t = inputs
        update_mask = (phase_t != 0)[:, None] & needs_t  # (B, 2)
        battle_raw, _, preview_raw, post_carry, belief = actor_step(
            actor_params,
            carry,
            obs_t,
            dex,
            config,
            update_carry_mask=update_mask,
        )
        reset_mask = done_t[:, None, None]  # (B, 1, 1)
        next_carry = jnp.where(reset_mask, 0.0, post_carry)
        return next_carry, (battle_raw, preview_raw, belief, post_carry)

    final_carry, (battle_raw, preview_raw, beliefs, all_carries) = jax.lax.scan(
        _scan_body,
        init_h,
        (traj_obs, traj_done, traj_phase, traj_needs_action),
    )
    return battle_raw, preview_raw, beliefs, all_carries, final_carry


def critic_step(
    critic_params: Dict[str, Any],
    carry_c: jnp.ndarray,
    priv_obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    config: BattleNetConfig,
    *,
    actor_carry: Optional[jnp.ndarray] = None,
    update_carry_mask: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Single-step (or vectorized) Asymmetric Privileged Critic forward pass.

    Args:
        carry_c:           `(..., critic_d_model)` critic GRU carry (used only in `"gru"` mode).
        actor_carry:       `(..., 2, d_model)` stop-gradiented actor carries for `"actor_carry"` mode.
        update_carry_mask: optional `(...,)` bool mask gating critic GRU updates.
    """
    entities = _encode_entities(
        critic_params["trunk"], priv_obs, dex, config.critic_num_heads
    )  # (..., 17, D_c)
    glb = entities[..., 12, :]

    mode = config.critic_history_mode
    if mode == "none":
        v = linear(critic_params["value_head"], glb)[..., 0]
        return v, carry_c
    if mode == "gru":
        cand = gru_cell(critic_params["gru"], carry_c, glb)
        if update_carry_mask is not None:
            new_carry_c = jnp.where(update_carry_mask[..., None], cand, carry_c)
        else:
            new_carry_c = cand
        h = rmsnorm(critic_params["post_gru_norm"], glb + new_carry_c)
        v = linear(critic_params["value_head"], h)[..., 0]
        return v, new_carry_c
    if mode == "actor_carry":
        if actor_carry is None:
            raise ValueError("actor_carry must be provided when critic_history_mode='actor_carry'")
        # Pair own + opponent actor carries `(..., 2, 2 * d_model)` for two-sided information sets
        pair_h = jnp.concatenate([actor_carry, actor_carry[..., ::-1, :]], axis=-1)
        h = rmsnorm(critic_params["post_hist_norm"], glb + linear(critic_params["hist_proj"], pair_h))
        v = linear(critic_params["value_head"], h)[..., 0]
        return v, carry_c
    raise ValueError(f"Unsupported critic_history_mode={mode!r}")


def critic_scan(
    critic_params: Dict[str, Any],
    init_h_c: jnp.ndarray,
    traj_priv_obs: Dict[str, jnp.ndarray],
    traj_done: jnp.ndarray,
    traj_phase: jnp.ndarray,
    dex: DexStaticTables,
    config: BattleNetConfig,
    *,
    traj_actor_carries: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate Asymmetric Privileged Critic over `(T, B, 2)` trajectory with exact resets."""
    mode = config.critic_history_mode
    if mode in ("none", "actor_carry"):
        v_all, _ = critic_step(
            critic_params,
            init_h_c,
            traj_priv_obs,
            dex,
            config,
            actor_carry=traj_actor_carries,
        )
        return v_all, init_h_c

    def _scan_body(
        carry_c: jnp.ndarray,
        inputs: Tuple[Dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray],
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        priv_t, done_t, phase_t = inputs
        update_mask = jnp.broadcast_to((phase_t != 3)[:, None], carry_c.shape[:-1])
        v_t, post_carry_c = critic_step(
            critic_params,
            carry_c,
            priv_t,
            dex,
            config,
            update_carry_mask=update_mask,
        )
        next_carry_c = jnp.where(done_t[:, None, None], 0.0, post_carry_c)
        return next_carry_c, v_t

    final_carry_c, v_all = jax.lax.scan(
        _scan_body,
        init_h_c,
        (traj_priv_obs, traj_done, traj_phase),
    )
    return v_all, final_carry_c


def critic_forward(
    critic_params: Dict[str, Any],
    priv_obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    config: BattleNetConfig,
) -> jnp.ndarray:
    """Stateless convenience wrapper for pure-state (`critic_history_mode='none'`) critics."""
    dummy_c = init_critic_carry(priv_obs["global"].shape[:-1], config)
    v, _ = critic_step(critic_params, dummy_c, priv_obs, dex, config)
    return v


__all__ = [
    "BattleNetConfig",
    "CANONICAL_ORDERS_JNP",
    "VALID_CRITIC_HISTORY_MODES",
    "actor_scan",
    "actor_step",
    "critic_forward",
    "critic_scan",
    "critic_step",
    "init_battle_params",
    "init_carry",
    "init_critic_carry",
]
