"""Structured entity-centric observation decoder for 6-choose-3 Singles.

Mirrors Mahjax's `Dict[str, Array]` observation discipline with zero-copy NumPy buffer views
and optional direct conversion to `jax.Array`.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from pokax.singles_63.constants import (
    BATTLE_ACTION_DIM,
    EVENT_FEAT_DIM,
    EVENT_HISTORY_LEN,
    GLOBAL_DIM,
    MAX_MOVES,
    MAX_TEAM_SIZE,
    MON_FEAT_DIM,
    MOVE_FEAT_DIM,
    MOVE_PHYSICS_DIM,
    NUM_PLAYERS,
    PREVIEW_ACTION_DIM,
)


def _to_array(buf: bytearray, dtype: Any, shape: Tuple[int, ...], *, as_jax: bool) -> Any:
    arr = np.frombuffer(buf, dtype=dtype).reshape(shape)
    if as_jax:
        import jax.numpy as jnp

        return jnp.asarray(arr)
    return arr


def observation_shape() -> Dict[str, Tuple[int, ...]]:
    """Per-key static shapes for a single viewer's observation."""
    return {
        "global": (GLOBAL_DIM,),
        "pokemon_entities": (NUM_PLAYERS, MAX_TEAM_SIZE, MON_FEAT_DIM),
        "pokemon_ids": (NUM_PLAYERS, MAX_TEAM_SIZE, 3),
        "move_entities": (NUM_PLAYERS, MAX_TEAM_SIZE, MAX_MOVES, MOVE_FEAT_DIM),
        "move_ids": (NUM_PLAYERS, MAX_TEAM_SIZE, MAX_MOVES),
        "move_physics": (MAX_MOVES, MOVE_PHYSICS_DIM),
        "event_history": (EVENT_HISTORY_LEN, EVENT_FEAT_DIM),
        "preview_mask": (PREVIEW_ACTION_DIM,),
        "battle_mask": (BATTLE_ACTION_DIM,),
    }


def decode_single_obs(raw: Dict[str, Any], *, as_jax: bool = False) -> Dict[str, Any]:
    """Decode zero-copy Rust bytearrays from `BattleEngine.observe_raw` / `Tracker.observe_raw`."""
    return {
        "global": _to_array(raw["global"], np.float32, (GLOBAL_DIM,), as_jax=as_jax),
        "pokemon_entities": _to_array(
            raw["pokemon_entities"],
            np.float32,
            (NUM_PLAYERS, MAX_TEAM_SIZE, MON_FEAT_DIM),
            as_jax=as_jax,
        ),
        "pokemon_ids": _to_array(
            raw["pokemon_ids"], np.int32, (NUM_PLAYERS, MAX_TEAM_SIZE, 3), as_jax=as_jax
        ),
        "move_entities": _to_array(
            raw["move_entities"],
            np.float32,
            (NUM_PLAYERS, MAX_TEAM_SIZE, MAX_MOVES, MOVE_FEAT_DIM),
            as_jax=as_jax,
        ),
        "move_ids": _to_array(
            raw["move_ids"], np.int32, (NUM_PLAYERS, MAX_TEAM_SIZE, MAX_MOVES), as_jax=as_jax
        ),
        "move_physics": _to_array(
            raw["move_physics"], np.float32, (MAX_MOVES, MOVE_PHYSICS_DIM), as_jax=as_jax
        ),
        "event_history": _to_array(
            raw["event_history"],
            np.float32,
            (EVENT_HISTORY_LEN, EVENT_FEAT_DIM),
            as_jax=as_jax,
        ),
        "preview_mask": _to_array(
            raw["preview_mask"], np.bool_, (PREVIEW_ACTION_DIM,), as_jax=as_jax
        ),
        "battle_mask": _to_array(
            raw["battle_mask"], np.bool_, (BATTLE_ACTION_DIM,), as_jax=as_jax
        ),
        "phase": int(raw["phase"]),
        "needs_action": bool(raw["needs_action"]),
    }


def batch_obs_specs(batch_size: int) -> Dict[str, Tuple[Tuple[int, ...], Any]]:
    """Static `(shape, dtype)` layout for batched observations across `B` parallel battles."""
    b = int(batch_size)
    return {
        "global": ((b, 2, GLOBAL_DIM), np.float32),
        "pokemon_entities": ((b, 2, NUM_PLAYERS, MAX_TEAM_SIZE, MON_FEAT_DIM), np.float32),
        "pokemon_ids": ((b, 2, NUM_PLAYERS, MAX_TEAM_SIZE, 3), np.int32),
        "move_entities": (
            (b, 2, NUM_PLAYERS, MAX_TEAM_SIZE, MAX_MOVES, MOVE_FEAT_DIM),
            np.float32,
        ),
        "move_ids": ((b, 2, NUM_PLAYERS, MAX_TEAM_SIZE, MAX_MOVES), np.int32),
        "move_physics": ((b, 2, MAX_MOVES, MOVE_PHYSICS_DIM), np.float32),
        "event_history": ((b, 2, EVENT_HISTORY_LEN, EVENT_FEAT_DIM), np.float32),
        "preview_mask": ((b, 2, PREVIEW_ACTION_DIM), np.bool_),
        "battle_mask": ((b, 2, BATTLE_ACTION_DIM), np.bool_),
        "phase": ((b,), np.int32),
        "needs_action": ((b, 2), np.bool_),
        "rewards": ((b, 2), np.float32),
        "terminated": ((b,), np.bool_),
    }


def alloc_batch_obs_buffers(batch_size: int) -> Dict[str, np.ndarray]:
    """Allocate C-contiguous writable NumPy arrays for zero-copy `VecEngine.observe_batch_into`."""
    return {
        key: np.empty(shape, dtype=dtype)
        for key, (shape, dtype) in batch_obs_specs(batch_size).items()
    }


def to_jax_obs(obs: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Copy a batched NumPy observation dict into immutable `jax.Array`s."""
    import jax.numpy as jnp

    return {k: jnp.asarray(v) for k, v in obs.items()}


def decode_batch_obs(raw: Dict[str, Any], *, as_jax: bool = False) -> Dict[str, Any]:
    """Decode zero-copy Rust batched bytearrays from `VecEngine.observe_batch_raw`."""
    b = int(raw["batch_size"])
    return {
        "global": _to_array(raw["global"], np.float32, (b, 2, GLOBAL_DIM), as_jax=as_jax),
        "pokemon_entities": _to_array(
            raw["pokemon_entities"],
            np.float32,
            (b, 2, NUM_PLAYERS, MAX_TEAM_SIZE, MON_FEAT_DIM),
            as_jax=as_jax,
        ),
        "pokemon_ids": _to_array(
            raw["pokemon_ids"],
            np.int32,
            (b, 2, NUM_PLAYERS, MAX_TEAM_SIZE, 3),
            as_jax=as_jax,
        ),
        "move_entities": _to_array(
            raw["move_entities"],
            np.float32,
            (b, 2, NUM_PLAYERS, MAX_TEAM_SIZE, MAX_MOVES, MOVE_FEAT_DIM),
            as_jax=as_jax,
        ),
        "move_ids": _to_array(
            raw["move_ids"],
            np.int32,
            (b, 2, NUM_PLAYERS, MAX_TEAM_SIZE, MAX_MOVES),
            as_jax=as_jax,
        ),
        "move_physics": _to_array(
            raw["move_physics"], np.float32, (b, 2, MAX_MOVES, MOVE_PHYSICS_DIM), as_jax=as_jax
        ),
        "event_history": _to_array(
            raw["event_history"],
            np.float32,
            (b, 2, EVENT_HISTORY_LEN, EVENT_FEAT_DIM),
            as_jax=as_jax,
        ),
        "preview_mask": _to_array(
            raw["preview_mask"], np.bool_, (b, 2, PREVIEW_ACTION_DIM), as_jax=as_jax
        ),
        "battle_mask": _to_array(
            raw["battle_mask"], np.bool_, (b, 2, BATTLE_ACTION_DIM), as_jax=as_jax
        ),
        "phase": _to_array(raw["phase"], np.int32, (b,), as_jax=as_jax),
        "needs_action": _to_array(raw["needs_action"], np.bool_, (b, 2), as_jax=as_jax),
        "rewards": _to_array(raw["rewards"], np.float32, (b, 2), as_jax=as_jax),
        "terminated": _to_array(raw["terminated"], np.bool_, (b,), as_jax=as_jax),
    }


def extract_preview_obs(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Slice out ONLY Team-Preview-relevant tensors for a standalone Team Preview Neural Network."""
    return {
        "pokemon_entities": obs["pokemon_entities"],
        "pokemon_ids": obs["pokemon_ids"],
        "move_entities": obs["move_entities"][0],  # own moves only (opp hidden under CTS)
        "move_ids": obs["move_ids"][0],
        "preview_mask": obs["preview_mask"],
    }
