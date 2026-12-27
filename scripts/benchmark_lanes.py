"""Replay real singles battle masks in 16-lane blocks on CPU or CUDA.

Only action selection is timed. Episodes and preview decisions stay on the Rust
simulator. The rank input represents a policy draw in [0, legal_count).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pokax  # noqa: E402
from pokax.common.constants import default_teams_dir  # noqa: E402
from pokax.rl import load_team_dir  # noqa: E402

LANES = 16


def collect(envs: int, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    teams = load_team_dir(default_teams_dir("regmd_train"))
    vec = pokax.make("champions_singles_regmd", num_envs=envs, team_pool=teams, seed=42, reuse_buffers=True)
    obs = vec.observe()
    rng = np.random.default_rng(42)
    masks, ranks, expected = [], [], []
    for _ in range(steps):
        preview = obs["phase"] == 0
        actions = np.zeros((envs, 2), dtype=np.int64)
        for upcoming, field in ((preview, "preview_mask"), (~preview, "battle_mask")):
            valid = obs[field][upcoming]
            counts = valid.sum(axis=-1, dtype=np.int32)
            if not counts.size:
                continue
            rank = rng.integers(counts, dtype=np.int32)
            selected = (valid.cumsum(axis=-1) > rank[..., None]).argmax(axis=-1)
            actions[upcoming] = selected
            if field == "battle_mask":
                masks.append(valid.reshape(-1, LANES))
                ranks.append(rank.ravel().astype(np.uint16))
                expected.append(selected.ravel().astype(np.uint16))
        obs = vec.step(actions)
    return np.concatenate(masks), np.concatenate(ranks), np.concatenate(expected)


def pack(masks: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    # Pad only the final partial block with the deterministic no-op.
    blocks = np.empty(((len(masks) + LANES - 1) // LANES, 2, LANES), dtype=np.uint16)
    packed = np.packbits(masks, axis=-1, bitorder="little").view("<u2").ravel()
    rows = len(masks) // LANES * LANES
    blocks[: rows // LANES, 0] = packed[:rows].reshape(-1, LANES)
    blocks[: rows // LANES, 1] = ranks[:rows].reshape(-1, LANES)
    if rows != len(masks):
        blocks[-1, 0] = 1 << 15
        blocks[-1, 1] = 0
        blocks[-1, 0, : len(masks) - rows] = packed[rows:]
        blocks[-1, 1, : len(masks) - rows] = ranks[rows:]
    return blocks


@jax.jit
def select(blocks: jax.Array) -> jax.Array:
    bits, rank = blocks[:, 0], blocks[:, 1]
    index = jnp.zeros_like(rank)
    # Fixed trip count avoids a separate loop exit condition for each lane.
    for width in (8, 4, 2, 1):
        lower = jax.lax.population_count(bits & ((1 << width) - 1))
        upper = rank >= lower
        rank = jnp.where(upper, rank - lower, rank)
        bits = jnp.where(upper, bits >> width, bits)
        index = jnp.where(upper, index + width, index)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if args.envs < 1 or args.steps < 2 or args.repeats < 1:
        parser.error("need positive envs and repeats and at least two steps")
    masks, ranks, expected = collect(args.envs, args.steps)
    blocks = pack(masks, ranks)
    resident = jax.device_put(blocks)
    actual = np.asarray(select(resident)).ravel()
    np.testing.assert_array_equal(actual[: len(expected)], expected)
    assert np.all(actual[len(expected) :] == 15)

    start = perf_counter()
    for _ in range(args.repeats):
        select(resident).block_until_ready()
    kernel = perf_counter() - start
    start = perf_counter()
    for _ in range(args.repeats):
        np.asarray(select(jax.device_put(pack(masks, ranks))))
    roundtrip = perf_counter() - start
    print(
        json.dumps(
            {
                "device": str(jax.devices()[0]),
                "matched": len(expected),
                "resident_us": kernel * 1e6 / args.repeats,
                "pack_transfer_select_return_us": roundtrip * 1e6 / args.repeats,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
