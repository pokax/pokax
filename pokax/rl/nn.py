"""Pure-JAX functional neural primitives, AdamW optimizer, and `.npz` PyTree checkpointing.

Zero external framework dependencies (requires only `jax`, `jax.numpy`, `numpy`),
ensuring stable compatibility across JAX versions and CPU / Colab CUDA GPU / TPU backends.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

PyTree = Any


def count_params(params: PyTree) -> int:
    """Count total scalar parameters across an arbitrary JAX PyTree."""
    return int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params)))


def _normal_init(key: jax.Array, shape: Tuple[int, ...], std: float) -> jnp.ndarray:
    if std <= 0.0:
        return jnp.zeros(shape, dtype=jnp.float32)
    return (jax.random.normal(key, shape, dtype=jnp.float32) * std).astype(jnp.float32)


def init_linear(
    key: jax.Array,
    in_dim: int,
    out_dim: int,
    *,
    scale: float = 1.0,
    bias: bool = True,
) -> Dict[str, jnp.ndarray]:
    """Initialize a dense linear layer with scaled variance `scale / sqrt(in_dim)`."""
    std = float(scale) / np.sqrt(max(in_dim, 1)) if scale > 0.0 else 0.0
    p: Dict[str, jnp.ndarray] = {"w": _normal_init(key, (in_dim, out_dim), std)}
    if bias:
        p["b"] = jnp.zeros((out_dim,), dtype=jnp.float32)
    return p


def linear(p: Dict[str, jnp.ndarray], x: jnp.ndarray) -> jnp.ndarray:
    y = x @ p["w"]
    if "b" in p:
        y = y + p["b"]
    return y


def init_embedding(
    key: jax.Array,
    num_embeddings: int,
    dim: int,
    *,
    scale: float = 0.02,
) -> jnp.ndarray:
    """Initialize an embedding table whose index `0` (`unknown / pad`) is strictly zero.

    Passing `scale=0.0` yields a zero-initialized residual ID embedding table so unseen
    entities in future regulations cleanly fall back to continuous static Dex features.
    """
    table = _normal_init(key, (num_embeddings, dim), scale)
    return table.at[0].set(0.0)


def embed(table: jnp.ndarray, ids: jnp.ndarray) -> jnp.ndarray:
    """Safe lookup returning strictly zeros for `id <= 0` or out-of-range future IDs."""
    vocab = table.shape[0]
    valid = (ids > 0) & (ids < vocab)
    safe_ids = jnp.where(valid, ids, 0)
    out = table[safe_ids]
    return jnp.where(valid[..., None], out, 0.0)


def init_rmsnorm(dim: int) -> Dict[str, jnp.ndarray]:
    return {"scale": jnp.ones((dim,), dtype=jnp.float32)}


def rmsnorm(p: Dict[str, jnp.ndarray], x: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    inv_rms = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv_rms * p["scale"]


def init_swiglu(key: jax.Array, d_model: int, d_ff: int) -> Dict[str, Any]:
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "gate": init_linear(k1, d_model, d_ff, bias=False),
        "up": init_linear(k2, d_model, d_ff, bias=False),
        "down": init_linear(k3, d_ff, d_model, scale=0.7, bias=False),
    }


def swiglu(p: Dict[str, Any], x: jnp.ndarray) -> jnp.ndarray:
    return linear(p["down"], jax.nn.silu(linear(p["gate"], x)) * linear(p["up"], x))


def apply_rope(
    x: jnp.ndarray,
    pos: jnp.ndarray,
    *,
    base: float = 10000.0,
) -> jnp.ndarray:
    """Apply Rotary Position Embedding along the last dim of `x` (`(..., H, D_h)`).

    `pos` must be broadcastable to `x.shape[:-2]` (integer or float timestep indices).
    """
    head_dim = x.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (jnp.arange(0, half, dtype=jnp.float32) / float(half)))
    angles = pos.astype(jnp.float32)[..., None, None] * inv_freq
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)
    x_f32 = x.astype(jnp.float32)
    x1 = x_f32[..., :half]
    x2 = x_f32[..., half:]
    out = jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return out.astype(x.dtype)


def init_mha(
    key: jax.Array,
    d_model: int,
    num_heads: int,
    *,
    d_attn: Optional[int] = None,
    qk_norm: bool = True,
) -> Dict[str, Any]:
    attn_dim = d_model if d_attn is None else int(d_attn)
    if attn_dim % num_heads != 0:
        raise ValueError(f"d_attn ({attn_dim}) must be divisible by num_heads ({num_heads})")
    head_dim = attn_dim // num_heads
    k1, k2, k3, k4 = jax.random.split(key, 4)
    p: Dict[str, Any] = {
        "q": init_linear(k1, d_model, attn_dim, bias=False),
        "k": init_linear(k2, d_model, attn_dim, bias=False),
        "v": init_linear(k3, d_model, attn_dim, bias=False),
        "o": init_linear(k4, attn_dim, d_model, scale=0.7, bias=False),
    }
    if qk_norm:
        p["q_norm"] = init_rmsnorm(head_dim)
        p["k_norm"] = init_rmsnorm(head_dim)
    return p


def mha(
    p: Dict[str, Any],
    q_in: jnp.ndarray,
    kv_in: jnp.ndarray,
    num_heads: int,
    *,
    kv_mask: Optional[jnp.ndarray] = None,
    attn_mask: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Multi-Head Attention with QK-Norm supporting arbitrary leading batch dimensions.

    Args:
        q_in: `(..., L_q, D)`
        kv_in: `(..., L_kv, D)`
        kv_mask: optional bool `(..., L_kv)` where `True` = valid key/value token.
        attn_mask: optional bool broadcastable to `(..., H, L_q, L_kv)` where `True` = attend.
    """
    *lead, l_q, _ = q_in.shape
    l_kv = kv_in.shape[-2]
    attn_dim = p["q"]["w"].shape[-1]
    head_dim = attn_dim // num_heads

    q = linear(p["q"], q_in).reshape(*lead, l_q, num_heads, head_dim)
    k = linear(p["k"], kv_in).reshape(*lead, l_kv, num_heads, head_dim)
    v = linear(p["v"], kv_in).reshape(*lead, l_kv, num_heads, head_dim)

    if "q_norm" in p:
        q = rmsnorm(p["q_norm"], q)
        k = rmsnorm(p["k_norm"], k)

    scale = 1.0 / np.sqrt(head_dim)
    scores = (
        jnp.einsum("...qhd,...khd->...hqk", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
    )  # (..., H, L_q, L_kv)

    mask: Optional[jnp.ndarray] = None
    if kv_mask is not None:
        mask = kv_mask[..., None, None, :]
    if attn_mask is not None:
        mask = attn_mask if mask is None else (mask & attn_mask)

    if mask is not None:
        has_any = jnp.any(mask, axis=-1, keepdims=True)
        safe_scores = jnp.where(mask, scores, -1e9)
        attn = jax.nn.softmax(safe_scores, axis=-1)
        attn = jnp.where(has_any & mask, attn, 0.0)
    else:
        attn = jax.nn.softmax(scores, axis=-1)

    ctx = jnp.einsum("...hqk,...khd->...qhd", attn, v.astype(jnp.float32)).reshape(
        *lead, l_q, attn_dim
    )
    return linear(p["o"], ctx)


def init_transformer_block(
    key: jax.Array,
    d_model: int,
    num_heads: int,
    d_ff: int,
) -> Dict[str, Any]:
    k1, k2 = jax.random.split(key, 2)
    return {
        "norm1": init_rmsnorm(d_model),
        "attn": init_mha(k1, d_model, num_heads, qk_norm=True),
        "norm2": init_rmsnorm(d_model),
        "ffn": init_swiglu(k2, d_model, d_ff),
    }


def transformer_block(
    p: Dict[str, Any],
    x: jnp.ndarray,
    num_heads: int,
    *,
    token_mask: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    h = rmsnorm(p["norm1"], x)
    x = x + mha(p["attn"], h, h, num_heads, kv_mask=token_mask)
    x = x + swiglu(p["ffn"], rmsnorm(p["norm2"], x))
    return x


def init_ftt_block(
    key: jax.Array,
    d_model: int,
    num_heads: int,
    d_ff: int,
    *,
    d_attn: Optional[int] = None,
    with_v2_coupling: bool = False,
) -> Dict[str, Any]:
    """Initialize one Field-Time Transformer block (Temporal Attn -> [Coupling] -> Field Attn -> SwiGLU)."""
    attn_dim = d_model if d_attn is None else int(d_attn)
    if attn_dim % num_heads != 0 or (attn_dim // num_heads) % 2 != 0:
        raise ValueError(
            f"FTT requires d_attn ({attn_dim}) divisible by num_heads ({num_heads}) "
            f"with even head_dim for RoPE"
        )
    k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(key, 8)
    blk: Dict[str, Any] = {
        "temp_norm": init_rmsnorm(d_model),
        "temp_attn": init_mha(k1, d_model, num_heads, d_attn=attn_dim, qk_norm=True),
        "field_norm": init_rmsnorm(d_model),
        "field_attn": init_mha(k2, d_model, num_heads, d_attn=attn_dim, qk_norm=True),
        "ffn_norm": init_rmsnorm(d_model),
        "ffn": init_swiglu(k3, d_model, d_ff),
    }
    if with_v2_coupling:
        d_bot = max(32, d_model // 2)
        blk["couple_norm"] = init_rmsnorm(d_model)
        blk["matchup_in"] = init_linear(k4, 5 * d_model, d_bot)
        blk["matchup_out"] = init_linear(k5, d_bot, d_model, scale=0.5, bias=False)
        blk["mv_couple_in"] = init_linear(k6, 3 * d_model, d_bot)
        blk["mv_couple_out"] = init_linear(k7, d_bot, d_model, scale=0.5, bias=False)
        blk["mv_couple_gate"] = init_linear(k8, d_model, d_model, scale=0.5, bias=True)
    return blk


def init_cross_attn_block(
    key: jax.Array,
    d_model: int,
    num_heads: int,
    d_ff: int,
) -> Dict[str, Any]:
    k1, k2 = jax.random.split(key, 2)
    return {
        "norm_q": init_rmsnorm(d_model),
        "norm_kv": init_rmsnorm(d_model),
        "attn": init_mha(k1, d_model, num_heads, qk_norm=True),
        "norm_ffn": init_rmsnorm(d_model),
        "ffn": init_swiglu(k2, d_model, d_ff),
    }


def cross_attn_block(
    p: Dict[str, Any],
    q: jnp.ndarray,
    kv: jnp.ndarray,
    num_heads: int,
    *,
    kv_mask: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    q_norm = rmsnorm(p["norm_q"], q)
    kv_norm = rmsnorm(p["norm_kv"], kv)
    q = q + mha(p["attn"], q_norm, kv_norm, num_heads, kv_mask=kv_mask)
    q = q + swiglu(p["ffn"], rmsnorm(p["norm_ffn"], q))
    return q


def init_gru_cell(key: jax.Array, in_dim: int, hidden_dim: int) -> Dict[str, Any]:
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return {
        "x_zr": init_linear(k1, in_dim, 2 * hidden_dim, bias=True),
        "h_zr": init_linear(k2, hidden_dim, 2 * hidden_dim, bias=False),
        "x_n": init_linear(k3, in_dim, hidden_dim, bias=True),
        "h_n": init_linear(k4, hidden_dim, hidden_dim, bias=True),
        "norm_h": init_rmsnorm(hidden_dim),
    }


def gru_cell(p: Dict[str, Any], carry: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Single-layer RMS-stabilized GRU cell over arbitrary leading batch dims."""
    h_prev = rmsnorm(p["norm_h"], carry)
    zr = jax.nn.sigmoid(linear(p["x_zr"], x) + linear(p["h_zr"], h_prev))
    z, r = jnp.split(zr, 2, axis=-1)
    n = jnp.tanh(linear(p["x_n"], x) + r * linear(p["h_n"], h_prev))
    return (1.0 - z) * n + z * carry


# ---------------------------------------------------------------------------
# Pure-JAX AdamW with Global Gradient Norm Clipping
# ---------------------------------------------------------------------------


class AdamWState(NamedTuple):
    m: PyTree
    v: PyTree
    step: jnp.ndarray


def adamw_init(params: PyTree) -> AdamWState:
    return AdamWState(
        m=jax.tree_util.tree_map(jnp.zeros_like, params),
        v=jax.tree_util.tree_map(jnp.zeros_like, params),
        step=jnp.asarray(0, dtype=jnp.int32),
    )


def global_grad_norm(grads: PyTree) -> jnp.ndarray:
    sq = sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads))
    return jnp.sqrt(sq + 1e-12)


def adamw_update(
    params: PyTree,
    grads: PyTree,
    opt_state: AdamWState,
    *,
    lr: float = 3e-4,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
) -> Tuple[PyTree, AdamWState, jnp.ndarray]:
    """Apply AdamW with global L2 gradient-norm clipping and selective weight decay."""
    g_norm = global_grad_norm(grads)
    clip_scale = jnp.minimum(1.0, max_grad_norm / jnp.maximum(g_norm, 1e-8))
    clipped_grads = jax.tree_util.tree_map(lambda g: g * clip_scale, grads)

    step = opt_state.step + 1
    m = jax.tree_util.tree_map(lambda m_, g: b1 * m_ + (1.0 - b1) * g, opt_state.m, clipped_grads)
    v = jax.tree_util.tree_map(
        lambda v_, g: b2 * v_ + (1.0 - b2) * (g * g), opt_state.v, clipped_grads
    )
    bc1 = 1.0 - jnp.power(b1, step.astype(jnp.float32))
    bc2 = 1.0 - jnp.power(b2, step.astype(jnp.float32))

    def _apply(p: jnp.ndarray, m_: jnp.ndarray, v_: jnp.ndarray) -> jnp.ndarray:
        step_dir = (m_ / bc1) / (jnp.sqrt(v_ / bc2) + eps)
        wd = weight_decay * p if p.ndim >= 2 else 0.0
        return p - lr * (step_dir + wd)

    new_params = jax.tree_util.tree_map(_apply, params, m, v)
    return new_params, AdamWState(m=m, v=v, step=step), g_norm


# ---------------------------------------------------------------------------
# Portable `.npz` Checkpoint Save / Load (zero pickle)
# ---------------------------------------------------------------------------


def _flatten_tree(obj: Any, prefix: str = "") -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}/{k}" if prefix else str(k)
            out.update(_flatten_tree(v, key))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            key = f"{prefix}/__seq_{i}" if prefix else f"__seq_{i}"
            out.update(_flatten_tree(v, key))
    else:
        out[prefix] = np.asarray(obj)
    return out


def _unflatten_tree(flat: Dict[str, np.ndarray]) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    for full_key, val in flat.items():
        parts = full_key.split("/")
        cur: Any = root
        for part in parts[:-1]:
            if part not in cur:
                cur[part] = {}
            cur = cur[part]
        cur[parts[-1]] = jnp.asarray(val)

    def _restore_seqs(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        if node and all(k.startswith("__seq_") for k in node):
            items = sorted(node.items(), key=lambda kv: int(kv[0][6:]))
            return [_restore_seqs(v) for _, v in items]
        return {k: _restore_seqs(v) for k, v in node.items()}

    return _restore_seqs(root)


def save_checkpoint(
    path: str | Path,
    payload: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save nested JAX parameter dicts + JSON metadata to a portable `.npz` archive."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    arrays = _flatten_tree(payload)
    meta_bytes = np.frombuffer(json.dumps(metadata or {}).encode("utf-8"), dtype=np.uint8)
    arrays["__meta_json__"] = meta_bytes
    if not dst.name.endswith(".npz"):
        dst = dst.with_name(dst.name + ".npz")
    # Interrupted saves must not replace the last usable checkpoint.
    with NamedTemporaryFile(dir=dst.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez(stream, **arrays)
            stream.close()
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)
    return dst


def load_checkpoint(path: str | Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load nested JAX parameter dicts + JSON metadata from a `.npz` checkpoint."""
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(bytes(z["__meta_json__"]).decode("utf-8")) if "__meta_json__" in z else {}
        flat = {k: z[k] for k in z.files if k != "__meta_json__"}
    return _unflatten_tree(flat), meta


__all__ = [
    "AdamWState",
    "adamw_init",
    "adamw_update",
    "apply_rope",
    "count_params",
    "cross_attn_block",
    "embed",
    "global_grad_norm",
    "gru_cell",
    "init_cross_attn_block",
    "init_embedding",
    "init_ftt_block",
    "init_gru_cell",
    "init_linear",
    "init_mha",
    "init_rmsnorm",
    "init_swiglu",
    "init_transformer_block",
    "linear",
    "load_checkpoint",
    "mha",
    "rmsnorm",
    "save_checkpoint",
    "swiglu",
    "transformer_block",
]
