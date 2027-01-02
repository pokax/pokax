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
from typing import Any, Dict, NamedTuple, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

from pokax.rl.dex_features import DexStaticTables, DexVocabSizes
from pokax.rl.nn import (
    apply_rope,
    cross_attn_block,
    embed,
    gru_cell,
    init_cross_attn_block,
    init_embedding,
    init_ftt_block,
    init_gru_cell,
    init_linear,
    init_mha,
    init_rmsnorm,
    init_transformer_block,
    linear,
    mha,
    rmsnorm,
    swiglu,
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
VALID_ARCHS = ("gru", "ftt")
VALID_KV_DTYPES = ("float32", "bfloat16")
VALID_FTT_TOPOLOGIES = ("v1", "v2")
VALID_FTT_EVENT_MODES = ("legacy_xattn", "delta_route", "delta_route+xattn")
FTT_PERSIST_TOKENS = 13  # v1 legacy: 6 own + 6 opp + 1 global
FTT_PERSIST_TOKENS_V2 = 15  # M1 v2: 6 own + 6 opp + own_side + opp_side + global_field
_GLOBAL_FIELD_DIM = 20  # global[0..20]: turn, phase, weather, terrain, TR, gravity
_SIDE_FIELD_DIM = 12  # global[20..32] (own) & global[32..44] (opp) symmetric side conditions
_RECENT_XATTN_LEN = 16  # M2 delta_route+xattn lightweight recent event window
_DELTA_TURN_AGE_MAX = 0.15  # event_feats[..., 1] = turn_age / 10 -> covers turn_age in {0, 1}


class FTTCache(NamedTuple):
    """Per-layer causal sliding-window KV cache for the 13 persistent FTT field streams."""

    k: jnp.ndarray  # (L, *batch, 13, W, H, D_h)
    v: jnp.ndarray  # (L, *batch, 13, W, H, D_h)
    valid: jnp.ndarray  # (*batch, W) bool
    pos: jnp.ndarray  # (*batch, W) int32
    step_pos: jnp.ndarray  # (*batch,) int32


ActorCarry = Union[jnp.ndarray, FTTCache]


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
    arch: str = "gru"  # "gru" | "ftt"
    ftt_window: int = 32
    ftt_attn_dim: Optional[int] = None  # None -> d_model; paper uses ~2*d_model/3
    ftt_kv_dtype: str = "float32"  # "float32" | "bfloat16"
    ftt_topology: str = "v1"  # "v1" (M0 17-tok) | "v2" (M1 20-tok linked)
    ftt_event_mode: str = "legacy_xattn"  # "legacy_xattn" | "delta_route" | "delta_route+xattn"


def _ftt_kv_jnp_dtype(config: BattleNetConfig) -> Any:
    if config.ftt_kv_dtype == "bfloat16":
        return jnp.bfloat16
    if config.ftt_kv_dtype == "float32":
        return jnp.float32
    raise ValueError(
        f"ftt_kv_dtype must be one of {VALID_KV_DTYPES}, got {config.ftt_kv_dtype!r}"
    )


def _ftt_attn_dim(config: BattleNetConfig) -> int:
    return config.d_model if config.ftt_attn_dim is None else int(config.ftt_attn_dim)


def _ftt_persist_tokens(config: BattleNetConfig) -> int:
    return FTT_PERSIST_TOKENS_V2 if config.ftt_topology == "v2" else FTT_PERSIST_TOKENS


def _validate_config(config: BattleNetConfig) -> None:
    if config.critic_history_mode not in VALID_CRITIC_HISTORY_MODES:
        raise ValueError(
            f"critic_history_mode must be one of {VALID_CRITIC_HISTORY_MODES}, "
            f"got {config.critic_history_mode!r}"
        )
    if config.arch not in VALID_ARCHS:
        raise ValueError(f"arch must be one of {VALID_ARCHS}, got {config.arch!r}")
    if config.arch == "ftt":
        if config.ftt_topology not in VALID_FTT_TOPOLOGIES:
            raise ValueError(
                f"ftt_topology must be one of {VALID_FTT_TOPOLOGIES}, got {config.ftt_topology!r}"
            )
        if config.ftt_event_mode not in VALID_FTT_EVENT_MODES:
            raise ValueError(
                f"ftt_event_mode must be one of {VALID_FTT_EVENT_MODES}, "
                f"got {config.ftt_event_mode!r}"
            )
        if config.ftt_window < 1:
            raise ValueError(f"ftt_window must be >= 1, got {config.ftt_window!r}")
        _ftt_kv_jnp_dtype(config)
        attn_dim = _ftt_attn_dim(config)
        if attn_dim % config.num_heads != 0 or (attn_dim // config.num_heads) % 2 != 0:
            raise ValueError(
                f"FTT requires ftt_attn_dim ({attn_dim}) divisible by num_heads "
                f"({config.num_heads}) with even head_dim for RoPE"
            )


def _init_entity_frontend(
    key: jax.Array,
    vocab: DexVocabSizes,
    *,
    d_model: int,
    num_heads: int,
    d_move: int,
    d_id_embed: int,
    d_ff: int,
    include_legacy_global: bool = True,
    event_mode: str = "legacy_xattn",
) -> Dict[str, Any]:
    """Shared Level-1 entity encoder + structured event frontend parameters."""
    keys = jax.random.split(key, 21)
    ki = 0

    def next_k() -> jax.Array:
        nonlocal ki
        k = keys[ki]
        ki += 1
        return k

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

    p: Dict[str, Any] = {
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
        # Active-4-Move token projections
        "active_mv_proj": init_linear(next_k(), active_mv_in, d_model),
        "active_mv_pos": jax.random.normal(next_k(), (4, d_model), dtype=jnp.float32) * 0.02,
        # Shared categorical event embeddings
        "ev_type_emb": init_embedding(next_k(), EVENT_TYPE_VOCAB, d_id_embed, scale=0.02),
        "ev_side_emb": init_embedding(next_k(), 3, d_id_embed, scale=0.02),
        "out_norm": init_rmsnorm(d_model),
    }
    if event_mode in ("legacy_xattn", "delta_route+xattn"):
        ev_len = EVENT_HISTORY_LEN if event_mode == "legacy_xattn" else _RECENT_XATTN_LEN
        p["event_proj"] = init_linear(next_k(), event_in, d_model)
        p["event_mon_proj"] = init_linear(next_k(), d_model, d_model, scale=0.5, bias=False)
        p["event_pos"] = jax.random.normal(next_k(), (ev_len, d_model), dtype=jnp.float32) * 0.02
        p["event_xattn"] = init_cross_attn_block(next_k(), d_model, num_heads, d_ff)
    if event_mode in ("delta_route", "delta_route+xattn"):
        # Turn-delta per-field routing (extra 2 features: intra-turn recency & chrono rank)
        p["delta_event_proj"] = init_linear(next_k(), event_in + 2, d_model)
        p["delta_event_mon_proj"] = init_linear(next_k(), d_model, d_model, scale=0.5, bias=False)
        p["delta_norm_q"] = init_rmsnorm(d_model)
        p["delta_norm_kv"] = init_rmsnorm(d_model)
        p["delta_attn"] = init_mha(next_k(), d_model, num_heads, qk_norm=True)
    if include_legacy_global:
        p["global_proj"] = init_linear(next_k(), GLOBAL_DIM, d_model)
    return p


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
    """Shared structural constructor for GRU Actor trunk and Privileged Critic trunk."""
    d_ff = _round_ff(d_model, mlp_ratio)
    k_fe, *k_blks = jax.random.split(key, 1 + num_layers)
    p = _init_entity_frontend(
        k_fe,
        vocab,
        d_model=d_model,
        num_heads=num_heads,
        d_move=d_move,
        d_id_embed=d_id_embed,
        d_ff=d_ff,
    )
    p["blocks"] = [
        init_transformer_block(k_blks[i], d_model, num_heads, d_ff) for i in range(num_layers)
    ]
    return p


def _init_ftt_trunk(
    key: jax.Array,
    vocab: DexVocabSizes,
    *,
    d_model: int,
    num_heads: int,
    num_layers: int,
    d_move: int,
    d_id_embed: int,
    mlp_ratio: float,
    d_attn: Optional[int],
    topology: str = "v1",
    event_mode: str = "legacy_xattn",
) -> Dict[str, Any]:
    """Initialize Field-Time Transformer trunk (v1: 17-tok, v2/M1: 20-tok, M2: delta event routing)."""
    d_ff = _round_ff(d_model, mlp_ratio)
    k_fe, k_v2, *k_blks = jax.random.split(key, 2 + num_layers)
    is_v2 = topology == "v2"
    p = _init_entity_frontend(
        k_fe,
        vocab,
        d_model=d_model,
        num_heads=num_heads,
        d_move=d_move,
        d_id_embed=d_id_embed,
        d_ff=d_ff,
        include_legacy_global=not is_v2,
        event_mode=event_mode,
    )
    if is_v2:
        kv1, kv2, kv3, kv4, kv5 = jax.random.split(k_v2, 5)
        mon_base_dim = (
            MON_FEAT_DIM
            + _SPECIES_STATIC_DIM
            + _ABILITY_STATIC_DIM
            + _ITEM_STATIC_DIM
            + _MOVE_STATIC_DIM
            + 4 * d_id_embed
        )
        # Matchup-conditioned intra-mon move attention pooling query: (mon_base, opp_active_base) -> d_move
        p["move_pool_ctx"] = init_linear(kv1, 2 * mon_base_dim, d_move, scale=0.5)
        # Symmetric side-field encoder (shared weights for own_side[20..32] & opp_side[32..44])
        p["side_field_proj"] = init_linear(kv2, _SIDE_FIELD_DIM, d_model)
        p["side_role_emb"] = jax.random.normal(kv3, (d_model,), dtype=jnp.float32) * 0.02
        # True global field encoder (global[0..20]) + initial matchup hub projection
        p["global_field_proj"] = init_linear(kv4, _GLOBAL_FIELD_DIM, d_model)
        p["matchup_init_proj"] = init_linear(kv5, 5 * d_model, d_model, scale=0.5)
    p["blocks"] = [
        init_ftt_block(
            k_blks[i], d_model, num_heads, d_ff, d_attn=d_attn, with_v2_coupling=is_v2
        )
        for i in range(num_layers)
    ]
    return p


def _encode_initial_tokens(
    p: Dict[str, Any],
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Encode Level-1 entity tokens `(..., 17, d_model)` and validity mask `(..., 17)`.

    Token order:
        `0..6`   : own 6 Pokémon (aligned with `SWITCH_0..5`)
        `6..12`  : opponent 6 Pokémon
        `12`     : global field/turn/side-conditions token
        `13..17` : own active Pokémon's 4 moves fused with `move_physics` (`MOVE_0..3` / `MEGA_0..3`)
    """
    mon_e = obs["pokemon_entities"]  # (..., 2, 6, 52)
    mon_ids = obs["pokemon_ids"]  # (..., 2, 6, 4) [species, ability, item, last_move]
    mov_e = obs["move_entities"]  # (..., 2, 6, 4, MOVE_FEAT_DIM)
    mov_ids = obs["move_ids"]  # (..., 2, 6, 4)
    phys = obs["move_physics"]  # (..., 4, 12)
    glb = obs["global"]  # (..., 44)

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

    tokens = jnp.concatenate([own_tok, opp_tok, glb_tok, active_mv_tok], axis=-2)  # (..., 17, D)

    mon_valid = (mon_e[..., 0] > 0.5).reshape(*lead, 12)
    tail_valid = jnp.ones((*lead, 5), dtype=jnp.bool_)
    token_mask = jnp.concatenate([mon_valid, tail_valid], axis=-1)  # (..., 17)
    return tokens, token_mask


def _encode_initial_tokens_v2(
    p: Dict[str, Any],
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """M1 v2 Level-1 encoder: 15 persistent fields + 5 step-local coupled tokens (`20` total).

    Token order:
        `0..6`   : own 6 Pokémon (persistent, permutation-equivariant, matchup-conditioned move pool)
        `6..12`  : opp 6 Pokémon (persistent, permutation-equivariant, matchup-conditioned move pool)
        `12`     : own_side conditions `global[20..32]` (persistent, weight-shared with opp_side)
        `13`     : opp_side conditions `global[32..44]` (persistent, weight-shared with own_side)
        `14`     : global_field `global[0..20]` (persistent)
        `15`     : matchup hub token (step-local, coupled to own_active/opp_active/sides/global)
        `16..20` : own active 4 moves + `move_physics` (step-local, coupled per layer)
    """
    mon_e = obs["pokemon_entities"]  # (..., 2, 6, 52)
    mon_ids = obs["pokemon_ids"]  # (..., 2, 6, 4)
    mov_e = obs["move_entities"]  # (..., 2, 6, 4, MOVE_FEAT_DIM)
    mov_ids = obs["move_ids"]  # (..., 2, 6, 4)
    phys = obs["move_physics"]  # (..., 4, 12)
    glb = obs["global"]  # (..., 44)
    lead = glb.shape[:-1]

    # --- Base Pokémon features (before move pool) for matchup-conditioned move attention ---
    sp_ids = mon_ids[..., 0]
    ab_ids = mon_ids[..., 1]
    it_ids = mon_ids[..., 2]
    last_mv_ids = mon_ids[..., 3]
    mon_base = jnp.concatenate(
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
        ],
        axis=-1,
    )  # (..., 2, 6, mon_base_dim)

    own_is_active = mon_e[..., 0, :, 1]  # (..., 6)
    opp_is_active = mon_e[..., 1, :, 1]  # (..., 6)
    own_has_act = jnp.any(own_is_active > 0.5, axis=-1)  # (...,)
    opp_has_act = jnp.any(opp_is_active > 0.5, axis=-1)  # (...,)
    matchup_valid = own_has_act | opp_has_act

    # Permutation-invariant gather of opposing active mon's base features for each side
    act_own_base = jnp.einsum("...m,...md->...d", own_is_active, mon_base[..., 0, :, :])
    act_opp_base = jnp.einsum("...m,...md->...d", opp_is_active, mon_base[..., 1, :, :])
    opp_act_for_side = jnp.stack([act_opp_base, act_own_base], axis=-2)[..., None, :]
    opp_act_for_side = jnp.broadcast_to(opp_act_for_side, mon_base.shape)

    # --- Level 1: Matchup-Conditioned Intra-Mon 4-Move Encoder & Attention Pooling ---
    mv_static = embed(dex.move_features, mov_ids)
    mv_res = embed(p["mv_emb"], mov_ids)
    mv_in = jnp.concatenate([mov_e, mv_static, mv_res], axis=-1)
    mv_h = jax.nn.silu(linear(p["move_proj"], mv_in))  # (..., 2, 6, 4, d_move)

    d_move = mv_h.shape[-1]
    pool_q = linear(
        p["move_pool_ctx"], jnp.concatenate([mon_base, opp_act_for_side], axis=-1)
    )[..., None, :]  # (..., 2, 6, 1, d_move)
    mv_scores = linear(p["move_pool_q"], mv_h)[..., 0] + jnp.sum(mv_h * pool_q, axis=-1) / np.sqrt(
        d_move
    )
    mv_known = mov_e[..., 0] > 0.5
    has_mv = jnp.any(mv_known, axis=-1, keepdims=True)
    mv_weights = jax.nn.softmax(jnp.where(mv_known, mv_scores, -1e9), axis=-1)
    mv_weights = jnp.where(has_mv & mv_known, mv_weights, 0.0)
    mon_mv_pool = jnp.einsum("...k,...kd->...d", mv_weights, mv_h)

    # --- Pokémon Tokens (0..11, permutation-equivariant) ---
    mon_in = jnp.concatenate([mon_base, mon_mv_pool], axis=-1)
    mon_tok = linear(p["mon_fc2"], jax.nn.silu(linear(p["mon_fc1"], mon_in)))  # (..., 2, 6, D)
    side_e = p["side_emb"].reshape((1,) * len(lead) + (2, 1, -1))
    mon_tok = mon_tok + side_e
    own_tok = mon_tok[..., 0, :, :]  # (..., 6, D)
    opp_tok = mon_tok[..., 1, :, :]  # (..., 6, D)

    # --- Symmetric Side-Field Tokens (12: own_side, 13: opp_side) ---
    side_feats = jnp.stack([glb[..., 20:32], glb[..., 32:44]], axis=-2)  # (..., 2, 12)
    side_tok = linear(p["side_field_proj"], side_feats) + p["side_emb"].reshape(
        (1,) * len(lead) + (2, -1)
    ) + p["side_role_emb"].reshape((1,) * len(lead) + (1, -1))  # (..., 2, D)
    own_side_tok = side_tok[..., 0, :]  # (..., D)
    opp_side_tok = side_tok[..., 1, :]  # (..., D)

    # --- Global Field Token (14) ---
    glb_tok = linear(p["global_field_proj"], glb[..., 0:20])  # (..., D)

    # --- Initial Matchup Hub Token (15, step-local) ---
    own_act_tok = jnp.einsum("...m,...md->...d", own_is_active, own_tok)
    opp_act_tok = jnp.einsum("...m,...md->...d", opp_is_active, opp_tok)
    matchup_tok = jax.nn.silu(
        linear(
            p["matchup_init_proj"],
            jnp.concatenate([own_act_tok, opp_act_tok, own_side_tok, opp_side_tok, glb_tok], axis=-1),
        )
    )
    matchup_tok = jnp.where(matchup_valid[..., None], matchup_tok, 0.0)

    # --- Active 4 Move Tokens (16..19, step-local) ---
    active_mv_h = jnp.einsum("...m,...mkd->...kd", own_is_active, mv_h[..., 0, :, :, :])
    active_mv_tok = linear(p["active_mv_proj"], jnp.concatenate([active_mv_h, phys], axis=-1))
    active_mv_tok = active_mv_tok + p["active_mv_pos"].reshape((1,) * len(lead) + (4, -1))
    active_mv_tok = jnp.where(own_has_act[..., None, None], active_mv_tok, 0.0)

    tokens = jnp.concatenate(
        [
            own_tok,
            opp_tok,
            own_side_tok[..., None, :],
            opp_side_tok[..., None, :],
            glb_tok[..., None, :],
            matchup_tok[..., None, :],
            active_mv_tok,
        ],
        axis=-2,
    )  # (..., 20, D)

    mon_valid = (mon_e[..., 0] > 0.5).reshape(*lead, 12)
    side_glb_valid = jnp.ones((*lead, 3), dtype=jnp.bool_)
    mv_valid = jnp.broadcast_to(own_has_act[..., None], (*lead, 4))
    token_mask = jnp.concatenate(
        [mon_valid, side_glb_valid, matchup_valid[..., None], mv_valid], axis=-1
    )  # (..., 20)
    return tokens, token_mask, own_is_active, opp_is_active, matchup_valid, own_has_act


def _apply_v2_coupling(
    blk: Dict[str, Any],
    x_p: jnp.ndarray,
    x_local: jnp.ndarray,
    own_is_active: jnp.ndarray,
    opp_is_active: jnp.ndarray,
    matchup_valid: jnp.ndarray,
    own_has_act: jnp.ndarray,
) -> jnp.ndarray:
    """Couple post-temporal persistent fields into step-local `matchup` (15) & `active_mv` (16..19)."""
    hp = rmsnorm(blk["couple_norm"], x_p)
    own_act = jnp.einsum("...m,...md->...d", own_is_active, hp[..., 0:6, :])
    opp_act = jnp.einsum("...m,...md->...d", opp_is_active, hp[..., 6:12, :])
    own_side = hp[..., 12, :]
    opp_side = hp[..., 13, :]
    glb = hp[..., 14, :]

    x_matchup = x_local[..., 0, :]  # (..., D)
    x_moves = x_local[..., 1:5, :]  # (..., 4, D)

    m_h = jax.nn.silu(
        linear(blk["matchup_in"], jnp.concatenate([own_act, opp_act, own_side, opp_side, glb], axis=-1))
    )
    x_matchup = x_matchup + linear(blk["matchup_out"], m_h)
    x_matchup = jnp.where(matchup_valid[..., None], x_matchup, 0.0)

    mv_h = jax.nn.silu(
        linear(blk["mv_couple_in"], jnp.concatenate([own_act, opp_act, x_matchup], axis=-1))
    )
    mv_ctx = linear(blk["mv_couple_out"], mv_h)[..., None, :]  # (..., 1, D)
    mv_gate = jax.nn.sigmoid(linear(blk["mv_couple_gate"], x_moves))  # (..., 4, D)
    x_moves = x_moves + mv_gate * mv_ctx
    x_moves = jnp.where(own_has_act[..., None, None], x_moves, 0.0)
    return jnp.concatenate([x_matchup[..., None, :], x_moves], axis=-2)


def _apply_event_xattn(
    p: Dict[str, Any],
    tokens: jnp.ndarray,
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    num_heads: int,
    *,
    max_events: int = EVENT_HISTORY_LEN,
) -> jnp.ndarray:
    """Permutation-equivariant structured Event Cross-Attention into entity tokens."""
    ev_ids = obs["event_ids"][..., :max_events, :]  # (..., E, 4) [type, rel_side, mon_slot, move_id]
    ev_feats = obs["event_feats"][..., :max_events, :]  # (..., E, 8)
    lead = tokens.shape[:-2]

    ev_type = ev_ids[..., 0]
    ev_side = ev_ids[..., 1]
    ev_mon_slot = ev_ids[..., 2]
    ev_mv = ev_ids[..., 3]
    ev_mask = ev_type > 0  # (..., E)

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
        + p["event_pos"].reshape((1,) * len(lead) + (max_events, -1))
    )
    return cross_attn_block(p["event_xattn"], tokens, ev_tok, num_heads, kv_mask=ev_mask)


def _apply_delta_event_routing(
    p: Dict[str, Any],
    tokens: jnp.ndarray,
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    num_heads: int,
    *,
    is_v2: bool,
) -> jnp.ndarray:
    """M2 Turn-Delta Per-Field Event Routing (strictly permutation-equivariant, stationary across turns).

    Selects only current/just-resolved turn events (`turn_age <= 1`), augments them with intra-turn
    chronological order `(recency, chrono_rank)` for speed/action-order inference, and routes each
    event via masked scatter-attention directly onto its target persistent field(s):
      - `0..11` (Pokémon): delta events targeting that exact `(rel_side, mon_slot)`
      - `12..13` (v2 own_side / opp_side): all delta events on that side
      - `14` (v2 global) or `12` (v1 global): all delta events
    Untouched fields receive strictly `0.0` residual (no noise, no NaN).
    """
    ev_ids = obs["event_ids"]  # (..., 64, 4) newest-first
    ev_feats = obs["event_feats"]  # (..., 64, 8)
    k_persist = FTT_PERSIST_TOKENS_V2 if is_v2 else FTT_PERSIST_TOKENS

    ev_type = ev_ids[..., 0]
    ev_side = ev_ids[..., 1]
    ev_mon_slot = ev_ids[..., 2]
    ev_mv = ev_ids[..., 3]
    delta_mask = (ev_type > 0) & (ev_feats[..., 1] <= _DELTA_TURN_AGE_MAX)  # (..., 64)

    # Stationary intra-turn order encoding (0 = oldest in delta turn, 1 = newest in delta turn)
    delta_f = delta_mask.astype(jnp.float32)
    delta_cnt = jnp.maximum(jnp.sum(delta_f, axis=-1, keepdims=True), 1.0)
    delta_recency = jnp.where(delta_mask, (jnp.cumsum(delta_f, axis=-1) - 1.0) / delta_cnt, 0.0)
    delta_chrono = jnp.where(delta_mask, 1.0 - delta_recency, 0.0)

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
            delta_recency[..., None],
            delta_chrono[..., None],
            embed(p["ev_type_emb"], ev_type),
            embed(p["ev_side_emb"], ev_side),
            embed(dex.move_features, ev_mv),
            embed(p["mv_emb"], ev_mv),
        ],
        axis=-1,
    )
    ev_tok = linear(p["delta_event_proj"], ev_in) + linear(p["delta_event_mon_proj"], ev_mon_ctx)
    ev_tok = jnp.where(delta_mask[..., None], ev_tok, 0.0)

    mon_k = jnp.arange(12, dtype=jnp.int32)
    mon_route = (
        delta_mask[..., None, :]
        & has_mon[..., None, :]
        & (flat_mon_idx[..., None, :] == mon_k[:, None])
    )  # (..., 12, 64)
    glb_route = delta_mask[..., None, :]  # (..., 1, 64)
    if is_v2:
        own_side_route = (delta_mask & (ev_side == 1))[..., None, :]
        opp_side_route = (delta_mask & (ev_side == 2))[..., None, :]
        route_mask = jnp.concatenate([mon_route, own_side_route, opp_side_route, glb_route], axis=-2)
    else:
        route_mask = jnp.concatenate([mon_route, glb_route], axis=-2)  # (..., 13, 64)

    x_p = tokens[..., :k_persist, :]
    x_local = tokens[..., k_persist:, :]
    routed = mha(
        p["delta_attn"],
        rmsnorm(p["delta_norm_q"], x_p),
        rmsnorm(p["delta_norm_kv"], ev_tok),
        num_heads,
        attn_mask=route_mask[..., None, :, :],
    )
    x_p = x_p + routed
    return jnp.concatenate([x_p, x_local], axis=-2)


def _apply_ftt_events(
    p: Dict[str, Any],
    tokens: jnp.ndarray,
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    config: BattleNetConfig,
) -> jnp.ndarray:
    """Dispatch Pre-FTT event injection according to `config.ftt_event_mode`."""
    mode = config.ftt_event_mode
    is_v2 = config.ftt_topology == "v2"
    if mode == "legacy_xattn":
        return _apply_event_xattn(p, tokens, obs, dex, config.num_heads)
    if mode == "delta_route":
        return _apply_delta_event_routing(p, tokens, obs, dex, config.num_heads, is_v2=is_v2)
    if mode == "delta_route+xattn":
        tokens = _apply_delta_event_routing(p, tokens, obs, dex, config.num_heads, is_v2=is_v2)
        return _apply_event_xattn(
            p, tokens, obs, dex, config.num_heads, max_events=_RECENT_XATTN_LEN
        )
    raise ValueError(f"Unsupported ftt_event_mode={mode!r}")


def _encode_entities(
    p: Dict[str, Any],
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    num_heads: int,
) -> jnp.ndarray:
    """Encode structured observation into `17` contextualized entity tokens `(..., 17, d_model)`."""
    tokens, token_mask = _encode_initial_tokens(p, obs, dex)
    for blk in p["blocks"]:
        tokens = transformer_block(blk, tokens, num_heads, token_mask=token_mask)
    tokens = _apply_event_xattn(p, tokens, obs, dex, num_heads)
    return rmsnorm(p["out_norm"], tokens)


def _readout_heads(
    actor_params: Dict[str, Any],
    fused: jnp.ndarray,
    obs: Dict[str, jnp.ndarray],
    config: BattleNetConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Apply entity-pointer battle, Team Preview, and opponent Aux-Belief heads."""
    is_v2 = config.arch == "ftt" and config.ftt_topology == "v2"
    own_tokens = fused[..., 0:6, :]  # (..., 6, D)
    opp_tokens = fused[..., 6:12, :]  # (..., 6, D)
    glb_token = fused[..., 14, :] if is_v2 else fused[..., 12, :]  # (..., D)
    act_mv_tokens = fused[..., 16:20, :] if is_v2 else fused[..., 13:17, :]  # (..., 4, D)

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
    return battle_raw, battle_masked, preview_raw, belief_preds


def init_battle_params(
    key: jax.Array,
    vocab: DexVocabSizes,
    config: BattleNetConfig = BattleNetConfig(),
) -> Dict[str, Any]:
    """Initialize decoupled CTS Actor (unified Preview+Battle) + Asymmetric Privileged Critic."""
    _validate_config(config)

    k_act_trunk, k_gru, k_carry_proj, k_heads, k_prev, k_belief, k_crit_trunk, k_crit_h, k_v = (
        jax.random.split(key, 9)
    )
    kh1, kh2, kh3, kh4 = jax.random.split(k_heads, 4)
    kp1, kp2 = jax.random.split(k_prev, 2)
    kb1, kb2, kb3, kb4 = jax.random.split(k_belief, 4)
    d = config.d_model
    d_c = config.critic_d_model

    if config.arch == "ftt":
        actor_trunk = _init_ftt_trunk(
            k_act_trunk,
            vocab,
            d_model=d,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            d_move=config.d_move,
            d_id_embed=config.d_id_embed,
            mlp_ratio=config.mlp_ratio,
            d_attn=_ftt_attn_dim(config),
            topology=config.ftt_topology,
            event_mode=config.ftt_event_mode,
        )
    else:
        actor_trunk = _init_entity_trunk(
            k_act_trunk,
            vocab,
            d_model=d,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            d_move=config.d_move,
            d_id_embed=config.d_id_embed,
            mlp_ratio=config.mlp_ratio,
        )

    actor: Dict[str, Any] = {
        "trunk": actor_trunk,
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
    if config.arch == "gru":
        # Level 3b: Single-layer GRU carrying cross-turn belief memory
        actor["gru"] = init_gru_cell(k_gru, d, d)
        actor["carry_proj"] = init_linear(k_carry_proj, d, d, scale=0.5, bias=False)
        actor["post_gru_norm"] = init_rmsnorm(d)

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


def init_carry(batch_shape: Tuple[int, ...], config: BattleNetConfig) -> ActorCarry:
    """Create zero-initialized Actor carry (`(*batch, d_model)` for GRU, `FTTCache` for FTT)."""
    _validate_config(config)
    if config.arch == "ftt":
        kv_dtype = _ftt_kv_jnp_dtype(config)
        attn_dim = _ftt_attn_dim(config)
        head_dim = attn_dim // config.num_heads
        w = int(config.ftt_window)
        k_persist = _ftt_persist_tokens(config)
        return FTTCache(
            k=jnp.zeros(
                (config.num_layers, *batch_shape, k_persist, w, config.num_heads, head_dim),
                dtype=kv_dtype,
            ),
            v=jnp.zeros(
                (config.num_layers, *batch_shape, k_persist, w, config.num_heads, head_dim),
                dtype=kv_dtype,
            ),
            valid=jnp.zeros((*batch_shape, w), dtype=jnp.bool_),
            pos=jnp.zeros((*batch_shape, w), dtype=jnp.int32),
            step_pos=jnp.zeros(batch_shape, dtype=jnp.int32),
        )
    return jnp.zeros((*batch_shape, config.d_model), dtype=jnp.float32)


def reset_carry(carry: ActorCarry, done_mask: jnp.ndarray) -> ActorCarry:
    """Reset Actor carry slots where `done_mask` is True (supports GRU array and `FTTCache`)."""
    done_b = jnp.asarray(done_mask, dtype=jnp.bool_)
    if isinstance(carry, FTTCache):
        b_nd = carry.step_pos.ndim
        m_step = done_b.reshape(done_b.shape + (1,) * (b_nd - done_b.ndim))
        m_valid = m_step[..., None]
        m_kv = m_step[None, ..., None, None, None, None]
        zero_kv = jnp.zeros((), dtype=carry.k.dtype)
        return FTTCache(
            k=jnp.where(m_kv, zero_kv, carry.k),
            v=jnp.where(m_kv, zero_kv, carry.v),
            valid=jnp.where(m_valid, False, carry.valid),
            pos=jnp.where(m_valid, jnp.int32(0), carry.pos),
            step_pos=jnp.where(m_step, jnp.int32(0), carry.step_pos),
        )
    m = done_b.reshape(done_b.shape + (1,) * (carry.ndim - done_b.ndim))
    return jnp.where(m, jnp.zeros((), dtype=carry.dtype), carry)


def init_critic_carry(batch_shape: Tuple[int, ...], config: BattleNetConfig) -> jnp.ndarray:
    """Create a zero-initialized Critic GRU carry tensor of shape `(*batch_shape, critic_d_model)`."""
    return jnp.zeros((*batch_shape, config.critic_d_model), dtype=jnp.float32)


def _ftt_actor_step(
    actor_params: Dict[str, Any],
    cache: FTTCache,
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    config: BattleNetConfig,
    *,
    update_carry_mask: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, FTTCache, Dict[str, jnp.ndarray]]:
    """Single-step FTT Actor forward pass with sliding-window RoPE KV cache."""
    trunk = actor_params["trunk"]
    num_heads = config.num_heads
    w = int(config.ftt_window)
    kv_dtype = _ftt_kv_jnp_dtype(config)
    is_v2 = config.ftt_topology == "v2"
    k_persist = _ftt_persist_tokens(config)

    if is_v2:
        tokens, token_mask, own_act_m, opp_act_m, matchup_valid, own_has_act = (
            _encode_initial_tokens_v2(trunk, obs, dex)
        )
    else:
        tokens, token_mask = _encode_initial_tokens(trunk, obs, dex)
    # Pre-FTT Event Injection (legacy_xattn | delta_route | delta_route+xattn)
    tokens = _apply_ftt_events(trunk, tokens, obs, dex, config)
    lead = tokens.shape[:-2]

    # Mask for past W slots + current step slot (always True for self)
    past_valid = cache.valid & ((cache.step_pos[..., None] - cache.pos) < w)
    self_valid = jnp.ones((*lead, 1), dtype=jnp.bool_)
    t_mask = jnp.concatenate([past_valid, self_valid], axis=-1)[..., None, None, :]  # (..., 1, 1, W+1)
    q_pos = cache.step_pos[..., None]  # (..., 1) broadcasts over k_persist fields

    layer_ks = []
    layer_vs = []
    for l_idx, blk in enumerate(trunk["blocks"]):
        x_p = tokens[..., :k_persist, :]
        x_local = tokens[..., k_persist:, :]

        # 1. Causal Sliding-Window Temporal Attention on the persistent field streams
        h_t = rmsnorm(blk["temp_norm"], x_p)
        tp = blk["temp_attn"]
        attn_dim = tp["q"]["w"].shape[-1]
        head_dim = attn_dim // num_heads

        q = linear(tp["q"], h_t).reshape(*lead, k_persist, num_heads, head_dim)
        k = linear(tp["k"], h_t).reshape(*lead, k_persist, num_heads, head_dim)
        v = linear(tp["v"], h_t).reshape(*lead, k_persist, num_heads, head_dim)
        if "q_norm" in tp:
            q = rmsnorm(tp["q_norm"], q)
            k = rmsnorm(tp["k_norm"], k)

        q = apply_rope(q, q_pos)
        k = apply_rope(k, q_pos)
        k_cur = k.astype(kv_dtype)
        v_cur = v.astype(kv_dtype)
        layer_ks.append(k_cur)
        layer_vs.append(v_cur)

        k_all = jnp.concatenate([cache.k[l_idx], k_cur[..., None, :, :]], axis=-3)
        v_all = jnp.concatenate([cache.v[l_idx], v_cur[..., None, :, :]], axis=-3)

        scale = 1.0 / np.sqrt(head_dim)
        scores = (
            jnp.einsum("...fhd,...fwhd->...fhw", q.astype(jnp.float32), k_all.astype(jnp.float32))
            * scale
        )
        attn = jax.nn.softmax(jnp.where(t_mask, scores, -1e9), axis=-1)
        attn = jnp.where(t_mask, attn, 0.0)
        ctx = jnp.einsum("...fhw,...fwhd->...fhd", attn, v_all.astype(jnp.float32)).reshape(
            *lead, k_persist, attn_dim
        )
        x_p = x_p + linear(tp["o"], ctx)

        # 2. M1 v2 Dynamic Coupling from persistent temporal streams into matchup & active moves
        if is_v2:
            x_local = _apply_v2_coupling(
                blk, x_p, x_local, own_act_m, opp_act_m, matchup_valid, own_has_act
            )

        # 3. Field Self-Attention across all tokens at step t
        tokens = jnp.concatenate([x_p, x_local], axis=-2)
        h_f = rmsnorm(blk["field_norm"], tokens)
        tokens = tokens + mha(blk["field_attn"], h_f, h_f, num_heads, kv_mask=token_mask)

        # 4. SwiGLU FFN per token
        tokens = tokens + swiglu(blk["ffn"], rmsnorm(blk["ffn_norm"], tokens))

    fused = rmsnorm(trunk["out_norm"], tokens)
    battle_raw, battle_masked, preview_raw, belief_preds = _readout_heads(
        actor_params, fused, obs, config
    )

    new_k_stack = jnp.stack(layer_ks, axis=0)[..., None, :, :]  # (L, *lead, k_persist, 1, H, D_h)
    new_v_stack = jnp.stack(layer_vs, axis=0)[..., None, :, :]
    cand_k = jnp.concatenate([cache.k[..., 1:, :, :], new_k_stack], axis=-3)
    cand_v = jnp.concatenate([cache.v[..., 1:, :, :], new_v_stack], axis=-3)
    cand_valid = jnp.concatenate([cache.valid[..., 1:], jnp.ones((*lead, 1), dtype=jnp.bool_)], axis=-1)
    cand_pos = jnp.concatenate([cache.pos[..., 1:], cache.step_pos[..., None]], axis=-1)
    cand_step_pos = cache.step_pos + jnp.int32(1)

    if update_carry_mask is not None:
        u = jnp.asarray(update_carry_mask, dtype=jnp.bool_)
        u_w = u[..., None]
        u_kv = u[None, ..., None, None, None, None]
        new_cache = FTTCache(
            k=jnp.where(u_kv, cand_k, cache.k),
            v=jnp.where(u_kv, cand_v, cache.v),
            valid=jnp.where(u_w, cand_valid, cache.valid),
            pos=jnp.where(u_w, cand_pos, cache.pos),
            step_pos=jnp.where(u, cand_step_pos, cache.step_pos),
        )
    else:
        new_cache = FTTCache(
            k=cand_k,
            v=cand_v,
            valid=cand_valid,
            pos=cand_pos,
            step_pos=cand_step_pos,
        )
    return battle_raw, battle_masked, preview_raw, new_cache, belief_preds


def _ftt_actor_chunk(
    actor_params: Dict[str, Any],
    init_cache: FTTCache,
    traj_obs: Dict[str, jnp.ndarray],
    traj_done: jnp.ndarray,
    traj_phase: jnp.ndarray,
    traj_needs_action: jnp.ndarray,
    dex: DexStaticTables,
    config: BattleNetConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray], jnp.ndarray, FTTCache]:
    """Time-parallel FTT Actor forward over chunk `(T, B, 2)` matching step-by-step KV caching."""
    trunk = actor_params["trunk"]
    num_heads = config.num_heads
    w = int(config.ftt_window)
    kv_dtype = _ftt_kv_jnp_dtype(config)
    is_v2 = config.ftt_topology == "v2"
    k_persist = _ftt_persist_tokens(config)

    t_len, b_size, n_players = traj_needs_action.shape
    update_mask_t = (traj_phase != 0)[:, :, None] & traj_needs_action  # (T, B, 2)

    # Lightweight scalar scan over T to track exact episode IDs and RoPE positions.
    def _pos_body(
        st: Tuple[jnp.ndarray, jnp.ndarray],
        inp: Tuple[jnp.ndarray, jnp.ndarray],
    ) -> Tuple[Tuple[jnp.ndarray, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]]:
        ep_id, step_pos = st
        done_t, upd_t = inp
        q_pos_t = step_pos
        post_pos = jnp.where(upd_t, step_pos + jnp.int32(1), step_pos)
        done_b2 = done_t[:, None]
        next_ep = ep_id + done_b2.astype(jnp.int32)
        next_pos = jnp.where(done_b2, jnp.int32(0), post_pos)
        return (next_ep, next_pos), (ep_id, q_pos_t)

    (final_ep_id, final_step_pos), (ep_id_t, q_pos_t) = jax.lax.scan(
        _pos_body,
        (jnp.zeros((b_size, n_players), dtype=jnp.int32), init_cache.step_pos),
        (traj_done, update_mask_t),
    )

    ep_id = jnp.transpose(ep_id_t, (1, 2, 0))  # (B, 2, T)
    q_pos = jnp.transpose(q_pos_t, (1, 2, 0))  # (B, 2, T)
    upd = jnp.transpose(update_mask_t, (1, 2, 0))  # (B, 2, T)

    # Build exact causal + same-episode + update_mask + sliding-window mask: (B, 2, 1, 1, T, W+T)
    cache_ok = (
        init_cache.valid[:, :, None, :]
        & (ep_id[:, :, :, None] == 0)
        & ((q_pos[:, :, :, None] - init_cache.pos[:, :, None, :]) < w)
    )  # (B, 2, T, W)
    t_idx = jnp.arange(t_len, dtype=jnp.int32)
    is_self = t_idx[:, None] == t_idx[None, :]
    is_past = t_idx[:, None] > t_idx[None, :]
    same_ep = ep_id[:, :, :, None] == ep_id[:, :, None, :]
    in_win = (q_pos[:, :, :, None] - q_pos[:, :, None, :]) < w
    chunk_ok = is_self[None, None, :, :] | (
        is_past[None, None, :, :] & same_ep & upd[:, :, None, :] & in_win
    )  # (B, 2, T, T)
    t_mask = jnp.concatenate([cache_ok, chunk_ok], axis=-1)[:, :, None, None, :, :]

    # Level-1 entity encoding + Pre-FTT Event Cross-Attention in parallel across (T, B, 2)
    if is_v2:
        tokens_tb, token_mask_tb, own_act_tb, opp_act_tb, mvalid_tb, ohas_tb = (
            _encode_initial_tokens_v2(trunk, traj_obs, dex)
        )
        own_act_b2t = jnp.transpose(own_act_tb, (1, 2, 0, 3))
        opp_act_b2t = jnp.transpose(opp_act_tb, (1, 2, 0, 3))
        mvalid_b2t = jnp.transpose(mvalid_tb, (1, 2, 0))
        ohas_b2t = jnp.transpose(ohas_tb, (1, 2, 0))
    else:
        tokens_tb, token_mask_tb = _encode_initial_tokens(trunk, traj_obs, dex)
    tokens_tb = _apply_ftt_events(trunk, tokens_tb, traj_obs, dex, config)

    # Move T after (B, 2) once for clean (B, 2, T, N_tok, D) layout through all L FTT blocks
    tokens = jnp.transpose(tokens_tb, (1, 2, 0, 3, 4))
    token_mask = jnp.transpose(token_mask_tb, (1, 2, 0, 3))
    q_pos_f = q_pos[:, :, None, :]  # (B, 2, 1, T) broadcasts over k_persist fields

    layer_ks = []
    layer_vs = []
    for l_idx, blk in enumerate(trunk["blocks"]):
        x_p = tokens[..., :k_persist, :]  # (B, 2, T, k_persist, D)
        x_local = tokens[..., k_persist:, :]  # (B, 2, T, N_local, D)

        # 1. Time-Parallel Causal Sliding-Window Temporal Attention on the persistent fields
        h_t = rmsnorm(blk["temp_norm"], x_p)
        tp = blk["temp_attn"]
        attn_dim = tp["q"]["w"].shape[-1]
        head_dim = attn_dim // num_heads

        # Swap (T, k_persist) -> (B, 2, k_persist, T, H, D_h)
        q = jnp.swapaxes(
            linear(tp["q"], h_t).reshape(b_size, n_players, t_len, k_persist, num_heads, head_dim),
            -4,
            -3,
        )
        k = jnp.swapaxes(
            linear(tp["k"], h_t).reshape(b_size, n_players, t_len, k_persist, num_heads, head_dim),
            -4,
            -3,
        )
        v = jnp.swapaxes(
            linear(tp["v"], h_t).reshape(b_size, n_players, t_len, k_persist, num_heads, head_dim),
            -4,
            -3,
        )
        if "q_norm" in tp:
            q = rmsnorm(tp["q_norm"], q)
            k = rmsnorm(tp["k_norm"], k)

        q = apply_rope(q, q_pos_f)
        k = apply_rope(k, q_pos_f)
        k_chunk = k.astype(kv_dtype)
        v_chunk = v.astype(kv_dtype)
        layer_ks.append(k_chunk)
        layer_vs.append(v_chunk)

        k_all = jnp.concatenate([init_cache.k[l_idx], k_chunk], axis=-3)
        v_all = jnp.concatenate([init_cache.v[l_idx], v_chunk], axis=-3)

        scale = 1.0 / np.sqrt(head_dim)
        scores = (
            jnp.einsum("...fthd,...fshd->...fhts", q.astype(jnp.float32), k_all.astype(jnp.float32))
            * scale
        )
        attn = jax.nn.softmax(jnp.where(t_mask, scores, -1e9), axis=-1)
        attn = jnp.where(t_mask, attn, 0.0)
        ctx = jnp.einsum("...fhts,...fshd->...fthd", attn, v_all.astype(jnp.float32))
        ctx = jnp.swapaxes(ctx, -4, -3).reshape(
            b_size, n_players, t_len, k_persist, attn_dim
        )
        x_p = x_p + linear(tp["o"], ctx)

        # 2. M1 v2 Dynamic Coupling in parallel over (B, 2, T)
        if is_v2:
            x_local = _apply_v2_coupling(
                blk, x_p, x_local, own_act_b2t, opp_act_b2t, mvalid_b2t, ohas_b2t
            )

        # 3. Field Self-Attention across all tokens at every step t in parallel
        tokens = jnp.concatenate([x_p, x_local], axis=-2)
        h_f = rmsnorm(blk["field_norm"], tokens)
        tokens = tokens + mha(blk["field_attn"], h_f, h_f, num_heads, kv_mask=token_mask)

        # 4. SwiGLU FFN per token
        tokens = tokens + swiglu(blk["ffn"], rmsnorm(blk["ffn_norm"], tokens))

    fused = rmsnorm(trunk["out_norm"], jnp.transpose(tokens, (2, 0, 1, 3, 4)))  # (T, B, 2, N_tok, D)
    battle_raw, _, preview_raw, beliefs = _readout_heads(actor_params, fused, traj_obs, config)
    # Expose final-layer global summary (T, B, 2, D) for `critic_history_mode="actor_carry"`.
    all_summaries = fused[..., 14, :] if is_v2 else fused[..., 12, :]

    # Vectorized compaction of surviving post-done entries into right-aligned W-slot final cache.
    surv_old = init_cache.valid & (final_ep_id[..., None] == 0)  # (B, 2, W)
    surv_chunk = upd & (ep_id == final_ep_id[..., None])  # (B, 2, T)
    surv = jnp.concatenate([surv_old, surv_chunk], axis=-1)  # (B, 2, W+T)
    total_surv = jnp.sum(surv.astype(jnp.int32), axis=-1)  # (B, 2)
    rank = jnp.cumsum(surv.astype(jnp.int32), axis=-1) - jnp.int32(1)  # (B, 2, W+T)
    target_rank = total_surv[..., None] - jnp.int32(w) + jnp.arange(w, dtype=jnp.int32)  # (B, 2, W)
    out_valid = target_rank >= 0  # (B, 2, W)
    match = surv[..., None, :] & (rank[..., None, :] == target_rank[..., :, None])  # (B, 2, W, W+T)
    src_idx = jnp.argmax(match, axis=-1).astype(jnp.int32)  # (B, 2, W)

    pos_all = jnp.concatenate([init_cache.pos, q_pos], axis=-1)  # (B, 2, W+T)
    out_pos = jnp.where(out_valid, jnp.take_along_axis(pos_all, src_idx, axis=-1), jnp.int32(0))

    k_comb = jnp.concatenate([init_cache.k, jnp.stack(layer_ks, axis=0)], axis=-3)
    v_comb = jnp.concatenate([init_cache.v, jnp.stack(layer_vs, axis=0)], axis=-3)
    gather_idx = jnp.broadcast_to(
        src_idx[None, :, :, None, :, None, None],
        (k_comb.shape[0], b_size, n_players, k_persist, w, k_comb.shape[-2], k_comb.shape[-1]),
    )
    out_valid_kv = out_valid[None, :, :, None, :, None, None]
    zero_kv = jnp.zeros((), dtype=kv_dtype)
    out_k = jnp.where(out_valid_kv, jnp.take_along_axis(k_comb, gather_idx, axis=-3), zero_kv)
    out_v = jnp.where(out_valid_kv, jnp.take_along_axis(v_comb, gather_idx, axis=-3), zero_kv)

    final_cache = FTTCache(
        k=out_k,
        v=out_v,
        valid=out_valid,
        pos=out_pos,
        step_pos=final_step_pos,
    )
    return battle_raw, preview_raw, beliefs, all_summaries, final_cache


def actor_step(
    actor_params: Dict[str, Any],
    carry: ActorCarry,
    obs: Dict[str, jnp.ndarray],
    dex: DexStaticTables,
    config: BattleNetConfig,
    *,
    update_carry_mask: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, ActorCarry, Dict[str, jnp.ndarray]]:
    """Single-step unified CTS Actor forward pass over arbitrary leading batch shape.

    Returns:
        battle_raw:    `(..., 16)` unmasked entity-pointer battle logits
        battle_masked: `(..., 16)` with illegal battle actions set to `-1e9`
        preview_raw:   `(..., 60 or 120)` unmasked Team Preview logits
        new_carry:     updated GRU carry `(..., d_model)` or `FTTCache`
        belief_preds:  dict of opponent belief predictions (`ability`, `item`, `moves`, `speed`)
    """
    if config.arch == "ftt":
        assert isinstance(carry, FTTCache), f"Expected FTTCache for arch='ftt', got {type(carry)!r}"
        return _ftt_actor_step(
            actor_params, carry, obs, dex, config, update_carry_mask=update_carry_mask
        )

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

    battle_raw, battle_masked, preview_raw, belief_preds = _readout_heads(
        actor_params, fused, obs, config
    )
    return battle_raw, battle_masked, preview_raw, new_carry, belief_preds


def actor_scan(
    actor_params: Dict[str, Any],
    init_h: ActorCarry,
    traj_obs: Dict[str, jnp.ndarray],
    traj_done: jnp.ndarray,
    traj_phase: jnp.ndarray,
    traj_needs_action: jnp.ndarray,
    dex: DexStaticTables,
    config: BattleNetConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray], jnp.ndarray, ActorCarry]:
    """Run the unified CTS Actor over trajectory horizon `T` with exact episode carry resets.

    For `arch='gru'`, scans step-by-step with `jax.lax.scan`.
    For `arch='ftt'`, executes time-parallel causal sliding-window FTT attention over `T`.
    Updates recurrent state strictly when `(phase != 0) & needs_action` (matching deployment),
    and resets state on any environment whose episode ended on transition `t -> t+1`.

    Returns:
        battle_raw:  `(T, B, 2, 16)`
        preview_raw: `(T, B, 2, 60 or 120)`
        beliefs:     dict of `(T, B, 2, 6, ...)`
        all_carries: `(T, B, 2, d_model)` per-step actor summary for `"actor_carry"` critic
        final_carry: `(B, 2, d_model)` or `FTTCache` entering next chunk (post-done-reset)
    """
    if config.arch == "ftt":
        assert isinstance(init_h, FTTCache), f"Expected FTTCache for arch='ftt', got {type(init_h)!r}"
        return _ftt_actor_chunk(
            actor_params,
            init_h,
            traj_obs,
            traj_done,
            traj_phase,
            traj_needs_action,
            dex,
            config,
        )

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
        next_carry = reset_carry(post_carry, done_t)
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
    "ActorCarry",
    "BattleNetConfig",
    "CANONICAL_ORDERS_JNP",
    "FTTCache",
    "FTT_PERSIST_TOKENS",
    "FTT_PERSIST_TOKENS_V2",
    "VALID_ARCHS",
    "VALID_CRITIC_HISTORY_MODES",
    "VALID_FTT_EVENT_MODES",
    "VALID_FTT_TOPOLOGIES",
    "VALID_KV_DTYPES",
    "actor_scan",
    "actor_step",
    "critic_forward",
    "critic_scan",
    "critic_step",
    "init_battle_params",
    "init_carry",
    "init_critic_carry",
    "reset_carry",
]
