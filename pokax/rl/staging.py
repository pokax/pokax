"""Lossless, fixed-shape staging for a Rust host and a single JAX device."""

from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from pokax.singles_63.constants import CANONICAL_60_INDICES, CANONICAL_PREVIEW_DIM
from pokax.singles_63.observation import batch_obs_specs

# Keep ID and float payloads bit-exact. Booleans are widened to one word
# so packing never introduces misaligned slices or backend-specific dtypes.
_SPECS = batch_obs_specs(1)
_SPECS["preview_mask_60"] = ((1, 2, CANONICAL_PREVIEW_DIM), np.bool_)
_FIELDS = tuple(
    (key, shape[1:], dtype, prod(shape[1:]))
    for key, (shape, dtype) in _SPECS.items()
    if key not in ("preview_mask", "rewards")
)
WORDS_PER_ENV = sum(width for _, _, _, width in _FIELDS)


def pack_frame(cts: dict[str, np.ndarray]) -> np.ndarray:
    """Own the snapshot before Rayon rewrites the input, even on zero-copy CPU."""
    size = len(cts["phase"])
    frame = np.empty((size, WORDS_PER_ENV), np.int32)
    offset = 0
    for key, _, dtype, width in _FIELDS:
        if key == "preview_mask_60":
            values = np.take(cts["preview_mask"], CANONICAL_60_INDICES, axis=-1)
        else:
            values = cts[key]
        if dtype == np.float32:
            values = values.view(np.int32)
        frame[:, offset : offset + width] = values.reshape(size, width)
        offset += width
    return frame


def unpack_frame(frame: jax.Array):
    """Decode either [B, words] for sampling or [T, B, words] for learning."""
    fields = {}
    offset = 0
    for key, shape, dtype, width in _FIELDS:
        raw = frame[..., offset : offset + width].reshape(*frame.shape[:-1], *shape)
        fields[key] = raw.astype(jnp.bool_) if dtype == np.bool_ else jax.lax.bitcast_convert_type(raw, dtype)
        offset += width
    phase = fields.pop("phase")
    needs = fields.pop("needs_action")
    reset = fields.pop("terminated")
    return fields, phase, needs, reset


@jax.jit
def assemble_frames(shards):
    """Join per-slot records in time-major order, including unequal shard sizes."""

    def join(*parts):
        return jnp.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]

    stacked = [jax.tree.map(lambda *xs: jnp.stack(xs), *frames) for frames in shards]
    frames, actions, log_probs = jax.tree.map(join, *stacked)
    obs, phase, needs, _ = unpack_frame(frames)
    return obs, phase, needs, actions, log_probs
