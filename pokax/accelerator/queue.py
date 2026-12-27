"""Fixed-width XLA queue for the restricted direct-damage matchup."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from pokax.accelerator.battle import initial, random_step
from pokax.accelerator.matchup import Matchup
from pokax.common.constants import Phase


class Results(NamedTuple):
    winner: jax.Array
    steps: jax.Array
    invalid: jax.Array
    rounds: jax.Array  # vector steps after preview, including the final partial wave


@partial(jax.jit, static_argnames=("lanes", "refill"))
def play_queue(match: Matchup, seeds: jax.Array, *, lanes: int, refill: bool = True) -> Results:
    """Replace completed lanes by prefix rank, keeping game IDs and both RNG streams intact.

    With refill disabled a whole wave waits for the slowest game. Both modes
    use the same result scatter, fixed shapes and preview initialization.
    """
    n = seeds.shape[0]
    if not 1 <= lanes <= n:
        raise ValueError("lanes must be between one and the number of games")
    previews, _ = initial(match, seeds)
    batch = jax.tree.map(lambda a: a[:lanes], previews)
    ids = jnp.arange(lanes, dtype=jnp.int32)
    # n is a sentinel. Drop inactive writes instead of updating game zero.
    records = jnp.zeros((n, 3), dtype=jnp.int32)

    def advance(args):
        state, game_ids, cursor, out, rounds = args
        state, _ = random_step(match, state)
        done = state.phase == Phase.TERMINAL
        finished = done & (game_ids < n)
        rows = jnp.stack((state.winner, state.steps, state.invalid.astype(jnp.int32)), axis=1)
        out = out.at[jnp.where(finished, game_ids, n)].set(rows, mode="drop")
        game_ids = jnp.where(done, n, game_ids)
        free = done if refill else jnp.broadcast_to(done.all(), done.shape)
        ranks = jnp.cumsum(free, dtype=jnp.int32)
        next_ids = cursor + ranks - 1
        replace = free & (next_ids < n)

        def reset(current, pool):
            mask = replace.reshape((lanes,) + (1,) * (current.ndim - 1))
            return jnp.where(mask, pool[jnp.minimum(next_ids, n - 1)], current)

        state = jax.tree.map(reset, state, previews)
        game_ids = jnp.where(replace, next_ids, game_ids)
        return state, game_ids, jnp.minimum(n, cursor + ranks[-1]), out, rounds + 1

    _, _, _, records, rounds = jax.lax.while_loop(
        lambda args: (args[1] < n).any(),
        advance,
        (batch, ids, jnp.int32(lanes), records, jnp.int32(0)),
    )
    return Results(records[:, 0], records[:, 1], records[:, 2].astype(jnp.bool_), rounds)
