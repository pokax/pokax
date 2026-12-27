"""Fixed-width XLA queue with on-demand preview and per-game matchup IDs."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from pokax.accelerator.battle import initial, random_step
from pokax.accelerator.matchup import Matchup, MatchupPool
from pokax.common.constants import Phase


class Results(NamedTuple):
    winner: jax.Array
    steps: jax.Array
    invalid: jax.Array
    rounds: jax.Array  # vector steps after preview, including the final partial wave


def _assign(game_ids, cursor, done, n, refill):
    """Retire completed IDs and assign the next games by free-lane rank."""
    free = done if refill else jnp.broadcast_to(done.all(), done.shape)
    ranks = jnp.cumsum(free, dtype=jnp.int32)
    next_ids = cursor + ranks - 1
    replace = free & (next_ids < n)
    ids = jnp.where(replace, next_ids, jnp.where(done, n, game_ids))
    return ids, jnp.minimum(n, cursor + ranks[-1]), replace


@partial(jax.jit, static_argnames=("lanes", "refill"))
def replay_schedule(steps: jax.Array, *, lanes: int, refill: bool = True) -> jax.Array:
    """Time lane assignment with recorded game lengths, excluding preview, simulation and result writes."""
    n = steps.shape[0]
    if not 1 <= lanes <= n:
        raise ValueError("lanes must be between one and the number of games")

    def advance(args):
        ids, cursor, remaining, rounds = args
        remaining = remaining - 1
        ids, cursor, replace = _assign(ids, cursor, remaining <= 0, n, refill)
        remaining = jnp.where(replace, steps[jnp.minimum(ids, n - 1)] - 1, remaining)
        return ids, cursor, remaining, rounds + 1

    ids = jnp.arange(lanes, dtype=jnp.int32)
    start = (ids, jnp.int32(lanes), steps[:lanes] - 1, jnp.int32(0))
    return jax.lax.while_loop(lambda args: (args[0] < n).any(), advance, start)[-1]


@partial(jax.jit, static_argnames=("lanes", "refill"))
def play_queue(match: Matchup | MatchupPool, seeds: jax.Array, *, lanes: int, refill: bool = True) -> Results:
    """Replace completed lanes by prefix rank, keeping game IDs and both RNG streams intact.

    With refill disabled a whole wave waits for the slowest game. Both modes
    use the same result scatter, fixed shapes and preview initialization.
    """
    n = seeds.shape[0]
    if not 1 <= lanes <= n:
        raise ValueError("lanes must be between one and the number of games")
    if isinstance(match, MatchupPool) and match.ids.shape != (n,):
        raise ValueError("expected one matchup ID per seed")

    def select(game_ids):
        if isinstance(match, MatchupPool):
            return MatchupPool(match.tables, match.ids[jnp.minimum(game_ids, n - 1)])
        return match

    ids = jnp.arange(lanes, dtype=jnp.int32)
    batch, _ = initial(select(ids), seeds[:lanes])
    # n is a sentinel. Drop inactive writes instead of updating game zero.
    records = jnp.zeros((n, 3), dtype=jnp.int32)

    def advance(args):
        state, game_ids, cursor, out, rounds = args
        state, _ = random_step(select(game_ids), state)
        done = state.phase == Phase.TERMINAL
        finished = done & (game_ids < n)
        rows = jnp.stack((state.winner, state.steps, state.invalid.astype(jnp.int32)), axis=1)
        out = out.at[jnp.where(finished, game_ids, n)].set(rows, mode="drop")
        game_ids, cursor, replace = _assign(game_ids, cursor, done, n, refill)

        def reset(current):
            # Build at most one lane batch, even for a million-game seed range.
            safe = jnp.minimum(game_ids, n - 1)
            fresh, _ = initial(select(safe), seeds[safe])

            def merge(old, new):
                mask = replace.reshape((lanes,) + (1,) * (old.ndim - 1))
                return jnp.where(mask, new, old)

            return jax.tree.map(merge, current, fresh)

        state = jax.lax.cond(replace.any(), reset, lambda current: current, state)
        return state, game_ids, cursor, out, rounds + 1

    _, _, _, records, rounds = jax.lax.while_loop(
        lambda args: (args[1] < n).any(),
        advance,
        (batch, ids, jnp.int32(lanes), records, jnp.int32(0)),
    )
    return Results(records[:, 0], records[:, 1], records[:, 2].astype(jnp.bool_), rounds)
