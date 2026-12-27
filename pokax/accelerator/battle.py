"""Direct-damage singles on XLA. All per-step operations use 32-bit arrays.

The leading axis is independent games. Matchup tables are shared by ID.
Only seed and matchup preparation run on the host. Done lanes freeze.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from pokax.common.constants import Phase
from pokax.singles_63.constants import PREVIEW_ORDERS

from .matchup import Item, Matchup, MatchupPool


class State(NamedTuple):
    hp: jax.Array
    pp: jax.Array
    party: jax.Array
    battle_rng: jax.Array
    policy_rng: jax.Array
    turn: jax.Array
    phase: jax.Array
    winner: jax.Array  # 0 or 1, -1 for unfinished or draw
    steps: jax.Array
    pivot_side: jax.Array  # -1 or the only side currently choosing a pivot replacement
    pending: jax.Array  # move slot per player, -1 for no suspended attack
    invalid: jax.Array  # illegal choice
    items: jax.Array | None  # held item by stable mon ID
    boosts: jax.Array | None  # [side, Atk/SpA] of the two active members
    genders: jax.Array | None
    guard_chain: jax.Array | None  # consecutive successful Protect/Detect uses by active member


def prepare_seeds(first: int, count: int) -> np.ndarray:
    """Expand sequential Rust from_u64 seeds into [games, battle/policy, 4, lo/hi]."""
    if first < 0 or count < 1 or first + count > 2**64:
        raise ValueError("expected a nonempty unsigned 64-bit seed range")
    seeds = np.arange(count, dtype=np.uint64) + np.uint64(first)
    x = np.stack((seeds, seeds ^ np.uint64(0xD1B54A32D192ED03)), axis=1)
    words = []
    for _ in range(4):
        x += np.uint64(0x9E3779B97F4A7C15)
        z = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
        z ^= z >> 31
        words.append(np.stack((z, z >> 32), axis=-1).astype(np.uint32))
    return np.stack(words, axis=2)


def _draw(state, enabled=True):
    """Xoshiro256++ high word, identical to rust/src/rng.rs including carries."""
    a, b, c, d = state
    lo, hi = a + d
    hi += (lo < a[0]).astype(jnp.uint32)
    rotated_lo = (lo << 23) | (hi >> 9)
    rotated_hi = (hi << 23) | (lo >> 9)
    result = rotated_hi + a[1] + ((rotated_lo + a[0]) < a[0]).astype(jnp.uint32)
    t = jnp.stack((b[0] << 17, (b[1] << 17) | (b[0] >> 15)))
    c ^= a
    d ^= b
    # The Vulkan backend cannot lower reverse on unsigned words.
    swapped = jnp.stack((d[1], d[0]))
    next_state = jnp.stack((a ^ d, b ^ c, c ^ t, (swapped << 13) | (d >> 19)))
    return jnp.where(enabled, next_state, state), result


def _scale(word, n):
    # High half of word * n. n <= 729, so both intermediate products fit.
    n = jnp.asarray(n, jnp.uint32)
    return ((((word >> 16) * n) + (((word & 65535) * n) >> 16)) >> 16).astype(jnp.int32)


def _skip(rng, count):
    """Advance through speed-sort draws whose permutations have no gameplay effect."""
    return jax.lax.fori_loop(0, count, lambda _, r: _draw(r)[0], rng)


def _on_entry(match, pair, boosts, hp, active, entering, sequential=False, switch_first=None):
    # Leads and KO replacements enter together. Voluntary switches resolve
    # one at a time, so the faster entry's drop leaves with its old target.
    side = jnp.arange(2, dtype=jnp.int32)
    boosts = jnp.where(entering[:, None], 0, boosts)
    change = match.entry_boosts[(*pair, side, active, active[::-1])]
    # Competitive needs a successful drop, including the check at -6.
    trigger = entering[::-1] & (hp[side, active] > 0) & (boosts[:, 0] > -6)
    if switch_first is not None:
        trigger &= ~(sequential & entering.all() & (side != switch_first))
    return jnp.where(trigger[:, None], (boosts + change).clip(-6, 6), boosts)


def _initial(match, seed, pair=()):
    policy, a = _draw(seed[1])
    policy, b = _draw(policy)
    preview = _scale(jnp.stack((a, b)), 120)
    party = jnp.asarray(PREVIEW_ORDERS, jnp.int32)[preview]
    rng = seed[0]
    genders = None
    if match.genders is not None:
        def sample_gender(r, gender):
            r, draw = _draw(r, gender < 0)
            return r, jnp.where(gender < 0, _scale(draw, 2), gender)
        rng, genders = jax.lax.scan(sample_gender, rng, match.genders[pair].reshape(-1))
        genders = genders.reshape(2, 6)
    if match.tie_buckets is not None:
        speeds = match.speed[(*pair, jnp.arange(2)[:, None], party)]
        ties = speeds[0] == speeds[1]
        # Preview sort, runSwitch insertion, switch-in ordering and Update.
        rng = _skip(rng, ties.sum() + 3 * ties[0])
    boosts = None
    if match.entry_boosts is not None:
        boosts = _on_entry(match, pair, jnp.zeros((2, 2), jnp.int32), match.hp[pair], party[:, 0], jnp.ones(2, bool))
    state = State(match.hp[pair], match.pp[pair], party, rng, policy, jnp.int32(1),
                  jnp.int32(Phase.TURN), jnp.int32(-1), jnp.int32(1), jnp.int32(-1), jnp.full(2, -1, jnp.int32),
                  jnp.bool_(False), None if match.items is None else match.items[pair], boosts, genders,
                  None if match.guards is None else jnp.zeros(2, jnp.int32))
    return state, preview


def _mask(state):
    side = jnp.arange(2, dtype=jnp.int32)
    active = state.party[:, 0]
    live = state.hp[side, active] > 0
    turn = state.phase == Phase.TURN
    # A pivot that KOs its target switches first. The KO replacement follows
    # in a separate decision once the suspended action queue has drained.
    replace = (state.phase == Phase.FORCE_SWITCH) & jnp.where(
        state.pivot_side >= 0, state.pivot_side == side, ~live
    )
    moves = (state.pp[side, active] > 0) & turn
    switch = jnp.any(state.party[:, 1:, None] == jnp.arange(6), axis=1)
    switch &= (state.hp > 0) & (turn | replace[:, None])
    return jnp.concatenate((moves, jnp.zeros_like(moves), switch,
                            (turn & ~moves.any(axis=1))[:, None], (~turn & ~replace)[:, None]), axis=1)


def _choose(state):
    mask = _mask(state)
    rng, a = _draw(state.policy_rng)
    rng, b = _draw(rng)
    rank = _scale(jnp.stack((a, b)), mask.sum(axis=1))
    actions = (mask.cumsum(axis=1) <= rank[:, None]).sum(axis=1, dtype=jnp.int32)
    return rng, actions


def _after_damage(before, damage, maximum, item, *, direct=True):
    """Return HP, item and actual damage dealt before berry healing."""
    sash = direct & (item == Item.FOCUS_SASH) & (before == maximum) & (damage >= before)
    dealt = jnp.minimum(damage, before - sash.astype(jnp.int32))
    remaining = before - dealt
    berry = (damage > 0) & (remaining > 0) & (remaining * 2 <= maximum)
    sitrus = berry & (item == Item.SITRUS_BERRY)
    oran = berry & (item == Item.ORAN_BERRY)
    heal = jnp.where(sitrus, jnp.maximum(1, maximum // 4), jnp.where(oran, 10, 0))
    hp = jnp.minimum(remaining + heal, maximum)
    return hp, jnp.where(sash | sitrus | oran, Item.NONE, item), dealt


def _guard(match, pair, state, rng, active, slot, moving, switching, first):
    # Both guards have priority +4. Only the first mover can have an opposing move left.
    side = jnp.arange(2, dtype=jnp.int32)
    attempt = moving & match.guards[(*pair, side, active, slot)]
    can_guard = attempt[first] & moving.all()
    previous = state.guard_chain[first]
    rng, roll = _draw(rng, can_guard & (previous > 0))
    denominator = jnp.asarray([1, 3, 9, 27, 81, 243, 729], jnp.int32)[previous]
    success = can_guard & (_scale(roll, denominator) == 0)
    protected = (side == first) & success
    # A replacement clears its own counter. KO replacement requests are outside the turn.
    old = jnp.where(switching, 0, state.guard_chain)
    chain = jnp.where(state.phase == Phase.TURN, jnp.where(protected, jnp.minimum(6, old + 1), 0), old)
    # Residual speed sort sees two handlers on success (Protect + stall) and
    # may also see the opposing stall left over from the preceding turn.
    lingering = (old > 0) & ~attempt
    tied = match.speed[(*pair, 0, active[0])] == match.speed[(*pair, 1, active[1])]
    extra = success.astype(jnp.int32) + (success & tied & lingering.any())
    return rng, protected, chain, extra


def _hit(match, rng, hp, pp, items, boosts, active, slot, side, moving, pair, protected):
    foe = 1 - side
    attacker, defender = active[side], active[foe]
    ix = (side, attacker, slot[side])
    use = moving[side] & (hp[side, attacker] > 0)
    struggle = slot[side] == 4
    pp = pp.at[side, attacker, jnp.minimum(slot[side], 3)].add(-(use & ~struggle).astype(jnp.int32))
    # Gather only the requested entries. Selecting a whole damage table
    # per lane would replicate the largest tensors for every game.
    key = (*pair, *ix)
    mult = match.effectiveness[(*key, defender)]
    acc = match.accuracy[key]
    # A slower move against a slot emptied by contact damage costs PP but
    # has no target and consumes no battle RNG.
    eligible = use & (mult != 0) & (hp[foe, defender] > 0)
    status_hit = jnp.bool_(False)
    guard = jnp.bool_(False)
    if protected is not None:
        guard = match.guards[key]
        eligible &= ~guard & ~protected[foe]
        status_hit = protected[side]
    if boosts is not None:
        kind = match.move_kind[key]
        dance = (kind == 2) & use & ~guard
        status_hit |= dance & (boosts[side, 0] < 6)
        boosts = boosts.at[side, 0].set(jnp.minimum(6, boosts[side, 0] + 2 * dance.astype(jnp.int32)))
        eligible &= ~dance
    rng, check = _draw(rng, eligible & (acc != 0))
    hit = eligible & ((acc == 0) | (_scale(check, 100) < acc))
    rng, crit = _draw(rng, hit)
    rng, roll = _draw(rng, hit)
    critical = _scale(crit, match.crit[key]) == 0
    if boosts is None:
        damage = match.base[(*key, defender)]
    else:
        stage = boosts[side, jnp.minimum(kind, 1)]
        stage = jnp.where(critical & (stage < 0), 0, stage)
        damage = match.staged_base[(*key, defender, stage + 6)]
    damage = jnp.where(critical, (3 * damage) // 2, damage)
    damage = damage * (100 - _scale(roll, 16)) // 100
    damage = damage * (2 + match.stab[key]) // 2
    damage = damage * mult // 4
    target = (foe, defender)
    source = (side, attacker)
    if match.multiscale is not None:
        full = hp[target] == match.hp[(*pair, *target)]
        damage = jnp.where(full & match.multiscale[(*pair, *target)], damage // 2, damage)
    damage = jnp.where(hit, jnp.maximum(1, damage), 0)
    if items is None:
        remaining = jnp.maximum(0, hp[target] - damage)
    else:
        remaining, held, dealt = _after_damage(hp[target], damage, match.hp[(*pair, *target)], items[target])
        items = items.at[target].set(held)
    # Struggle bypasses type immunity, consumes no PP and recoils after contact effects.
    maximum = match.hp[(*pair, *source)]
    recoil = jnp.where(hit & struggle, (maximum + 2) // 4, 0)
    if match.contact_damage is not None:
        recoil += jnp.where(hit, match.contact_damage[(*key, defender)], 0)
    if items is None:
        current = jnp.maximum(0, hp[source] - recoil)
    else:
        current, held, _ = _after_damage(hp[source], recoil, maximum, items[source], direct=False)
        items = items.at[source].set(held)
    hp = hp.at[source].set(current)
    if match.shell_bell is not None:
        bell = match.shell_bell[(*pair, *source)] & (dealt > 0) & (hp[source] > 0)
        heal = jnp.where(bell, jnp.maximum(1, dealt // 8), 0)
        hp = hp.at[source].set(jnp.minimum(match.hp[(*pair, *source)], hp[source] + heal))
    pivot = hit & match.pivot[key] & (hp[source] > 0)
    if match.tie_buckets is not None:
        tie = match.speed[(*pair, *source)] == match.speed[(*pair, *target)]
        alive = (hp[source] > 0) & (remaining > 0)
        # Hit-loop update precedes fainting. Post-recoil and end-of-action updates require both alive.
        landed = hit | status_hit
        rng = _skip(rng, tie * (landed.astype(jnp.int32) + alive * (use.astype(jnp.int32) + landed)))
    return rng, hp.at[target].set(remaining), pp, items, boosts, pivot


def _step(match, state, actions, pair=()):
    side = jnp.arange(2, dtype=jnp.int32)
    mask = _mask(state)
    valid = (actions >= 0) & (actions < 16) & mask[side, actions.clip(0, 15)]
    invalid = ~valid.all()
    # Switches precede attacks. Swap party positions while preserving stable mon IDs.
    old = state.party[:, 0]
    switching = (actions >= 8) & (actions < 14)
    active = jnp.where(switching, actions - 8, old)
    party = jnp.where(state.party == active[:, None], old[:, None], state.party)
    party = party.at[:, 0].set(active)
    moving = (actions < 4) | (actions == 14) | (state.pending >= 0)
    slot = jnp.where(state.pending >= 0, state.pending, jnp.where(actions == 14, 4, actions.clip(0, 3)))
    priority = match.priority[(*pair, side, active, slot)]
    speed = match.speed[(*pair, side, active)]
    outgoing = match.speed[(*pair, side, old)]
    first = ((priority[1] > priority[0]) |
             ((priority[1] == priority[0]) & (speed[1] > speed[0]))).astype(jnp.int32)
    switch_first = (outgoing[1] > outgoing[0]).astype(jnp.int32)
    rng = state.battle_rng
    turn_request = state.phase == Phase.TURN
    if match.tie_buckets is not None:
        before = outgoing[0] == outgoing[1]
        after = speed[0] == speed[1]
        tied_moves = before & turn_request & moving.all() & (priority[0] == priority[1])
        # The queue is sorted twice for moves. The second shuffle permutes the first.
        rng, a = _draw(rng, tied_moves | (before & switching.all()))
        rng = _skip(rng, 2 * (turn_request & before))
        rng, b = _draw(rng, tied_moves)
        first = jnp.where(tied_moves, _scale(a ^ b, 2), first)
        switch_first = jnp.where(before, _scale(a, 2), switch_first)
        # Voluntary switches run sequentially. Forced replacements enter together.
        middle = speed[switch_first] == outgoing[1-switch_first]
        voluntary = before.astype(jnp.int32) + 4 * (switching.all() & middle) + 3 * after
        both_live = (state.hp[side, active] > 0).all()
        forced = after * (1 + 2 * both_live + switching.all())
        rng = _skip(rng, switching.any() * jnp.where(turn_request, voluntary, forced))
    boosts = state.boosts
    if boosts is not None:
        boosts = _on_entry(match, pair, boosts, state.hp, active, switching, turn_request, switch_first)
    protected = chain = None
    if match.guards is not None:
        rng, protected, chain, guard_draws = _guard(match, pair, state, rng, active, slot, moving, switching, first)
    second = 1 - first
    bench = (state.hp[side[:, None], party[:, 1:]] > 0).any(axis=1)
    rng, hp, pp, items, boosts, pivot_a = _hit(
        match, rng, state.hp, state.pp, state.items, boosts, active, slot, first, moving, pair, protected
    )
    pause = pivot_a & bench[first]
    queued = pause & (side == second) & moving & (hp[side, active] > 0)
    pending = jnp.where(queued, slot, -1)
    first_fainted = hp[first, active[first]] == 0
    stop = pause | (first_fainted & ~bench[first])
    rng, hp, pp, items, boosts, pivot_b = _hit(
        match, rng, hp, pp, items, boosts, active, slot, second, moving & ~stop, pair, protected
    )
    if boosts is not None:
        boosts = jnp.where((hp[side, active] > 0)[:, None], boosts, 0)
    pivot = jnp.where(pause, first, jnp.where(pivot_b & bench[second], second, -1))
    brought = (side[:, None], party)
    left = (hp[brought] > 0).sum(axis=1)
    ko = (left == 0).any()
    if match.guards is not None:
        rng = _skip(rng, guard_draws)
    resolving = turn_request | (state.pivot_side >= 0)
    if match.tie_buckets is not None:
        # Update before a pivot request or after residuals, plus shared residual handler sorting.
        live_tie = after & (hp[side, active] > 0).all()
        buckets = match.tie_buckets[(*pair, side, active)]
        shared = (buckets[0] & buckets[1]) != 0
        rng = _skip(rng, (live_tie & resolving) * (1 + (shared & (pivot < 0))))
    if match.leftovers is not None:
        # A KO replacement follows residuals. A pivot replacement precedes
        # them and can itself trigger a second pivot in the same turn.
        end_turn = resolving & (pivot < 0) & ~ko
        current = hp[side, active]
        maximum_hp = match.hp[(*pair, side, active)]
        heal = end_turn & (current > 0)
        restored = jnp.minimum(maximum_hp, current + match.leftovers[(*pair, side, active)])
        hp = hp.at[side, active].set(jnp.where(heal, restored, current))
    pivot = jnp.where(ko, -1, pivot)
    force = ((hp[side, active] == 0).any() | (pivot >= 0)) & ~ko
    limit = (state.turn >= 200) & ~force
    done = ko | limit
    cur = hp[brought].sum(axis=1)
    maximum = match.hp[(*pair, *brought)].sum(axis=1)
    # The judge compares counts, then exact combined HP ratio, then raw HP.
    ratio = cur[0] * maximum[1] - cur[1] * maximum[0]
    diff = jnp.where(left[0] != left[1], left[0] - left[1],
                     jnp.where(ratio != 0, ratio, cur[0] - cur[1]))
    winner = jnp.where(done & (diff != 0), (diff < 0).astype(jnp.int32), -1)
    # On a simultaneous last-mon KO the defender faints before the
    # contact attacker. Rust awards the game to the last side to faint.
    winner = jnp.where((left == 0).all(), jnp.where(first_fainted, first, second), winner)
    phase = jnp.where(done | invalid, Phase.TERMINAL, jnp.where(force, Phase.FORCE_SWITCH, Phase.TURN))
    turn = state.turn + (~(force | done)).astype(jnp.int32)
    new = State(hp, pp, party, rng, state.policy_rng, turn, phase, winner, state.steps+1, pivot, pending, invalid, items, boosts, state.genders, chain)
    return jax.tree.map(lambda after, before: jnp.where(state.phase == Phase.TERMINAL, before, after), new, state)


def _random_step(match, state, pair=()):
    rng, actions = _choose(state)
    state = state._replace(policy_rng=jnp.where(state.phase == Phase.TERMINAL, state.policy_rng, rng))
    return _step(match, state, actions, pair), actions


def _batch(fn):
    """Keep single-pair calls free of the optional matchup index."""
    @jax.jit
    def run(match, *args):
        if isinstance(match, MatchupPool):
            return jax.vmap(lambda i, *lane: fn(match.tables, *lane, pair=(i,)))(match.ids, *args)
        return jax.vmap(lambda *lane: fn(match, *lane))(*args)

    return run


initial = _batch(_initial)
legal_mask = jax.jit(jax.vmap(_mask))
step = _batch(_step)
random_step = _batch(_random_step)


@jax.jit
def play(match: Matchup | MatchupPool, seeds: jax.Array) -> State:
    """Run every lane on device through terminal. Check invalid before scoring."""
    state, _ = initial(match, seeds)
    return jax.lax.while_loop(
        lambda batch: (batch.phase != Phase.TERMINAL).any(),
        lambda batch: random_step(match, batch)[0],
        state,
    )
