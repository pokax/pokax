"""Parity and timing for the restricted direct-damage device simulator."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pokax  # noqa: E402
from pokax.accelerator import battle  # noqa: E402
from pokax.accelerator.fixtures import (  # noqa: E402
    ABILITY_LEFT,
    ABILITY_RIGHT,
    HELD_LEFT,
    HELD_RIGHT,
    ITEM_LEFT,
    ITEM_RIGHT,
    LEFT,
    MIXED_PAIRS,
    PIVOT_LEFT,
    PIVOT_RIGHT,
    RIGHT,
    STAGE_LEFT,
    STAGE_RIGHT,
    STAT_LEFT,
    STAT_RIGHT,
)
from pokax.accelerator.matchup import ITEM_NAMES, compile_matchup, compile_pool, reference_team  # noqa: E402
from pokax.accelerator.queue import play_queue  # noqa: E402
from pokax.common.constants import Phase  # noqa: E402


def mixed_schedule(first: int, count: int):
    return compile_pool(MIXED_PAIRS, (np.arange(count) + first % len(MIXED_PAIRS)) % len(MIXED_PAIRS))


def verify(count: int, first: int = 0, *, left=LEFT, right=RIGHT, mixed=False) -> int:
    """Replay device actions in Rust, comparing all lanes on every decision."""
    match = mixed_schedule(first, count) if mixed else compile_matchup(left, right)
    seeds = battle.prepare_seeds(first, count)
    state, actions = battle.initial(match, seeds)
    pairs = MIXED_PAIRS if mixed else [(left, right)]
    teams = [(reference_team(a), reference_team(b)) for a, b in pairs]
    refs = [pokax.make("champions_singles_regmd") for _ in range(count)]
    for i, env in enumerate(refs):
        env.reset(*teams[(first + i) % len(teams)], seed=first + i)
    steps = 0
    # Preview, up to two pivot requests per turn, and KO replacements.
    for _ in range(605):
        cpu, choices, masks = jax.device_get((state, actions, battle.legal_mask(state)))
        for i, env in enumerate(refs):
            if env.engine.terminated:
                if cpu.phase[i] != Phase.TERMINAL:
                    raise AssertionError(f"seed={first + i}: device continued after Rust termination")
                continue
            steps += 1
            env.engine.step_indices(*map(int, choices[i]))
            projection = env.state_projection()
            context = f"seed={first + i}, step={cpu.steps[i]}, actions={choices[i]}"
            # Compare even on misses, forced replacements and the final step,
            # where an extra draw can otherwise leave the projection unchanged.
            words = [int(lo) | (int(hi) << 32) for lo, hi in cpu.battle_rng[i]]
            if words != list(env.engine._xoshiro_state):
                raise AssertionError(f"{context}: battle RNG diverged")
            for s, side in enumerate(projection["sides"]):
                mons = side["pokemon"]
                stages = np.zeros((6, 2), dtype=np.int32)
                if cpu.boosts is not None:
                    stages[cpu.party[i, s, 0]] = cpu.boosts[i, s]
                actual = {
                    "turn": int(cpu.turn[i]),
                    "phase": int(cpu.phase[i]),
                    "winner": int(cpu.winner[i]),
                    "order": cpu.party[i, s].tolist(),
                    "hp": cpu.hp[i, s].tolist(),
                    "pp": cpu.pp[i, s].tolist(),
                    "stages": stages.tolist(),
                    "items": [ITEM_NAMES[v] for v in cpu.items[i, s]] if cpu.items is not None else [""] * 6,
                }
                expected = {
                    "turn": env.engine.turn,
                    "phase": env.engine.phase,
                    "winner": -1 if env.engine.winner is None else env.engine.winner,
                    "order": side["partyOrder"],
                    "hp": [m["hp"] for m in mons],
                    "pp": [[v["pp"] for v in m["moves"]] for m in mons],
                    "stages": [[m["boosts"]["atk"], m["boosts"]["spa"]] for m in mons],
                    "items": [m["item"] for m in mons],
                }
                if not env.engine.terminated:
                    actual["mask"] = int(masks[i, s] @ (1 << np.arange(16)))
                    expected["mask"] = env.engine.action_candidate(s).battle_mask_bits
                if actual != expected or cpu.invalid[i]:
                    raise AssertionError(f"{context} side={s}: {actual=} {expected=}")
        if (cpu.phase == Phase.TERMINAL).all():
            break
        state, actions = battle.random_step(match, state)
    else:
        raise AssertionError("incomplete verification batch")
    final = jax.device_get(battle.play(match, seeds))
    for a, b in zip(cpu, final, strict=True):
        np.testing.assert_array_equal(a, b)
    return steps


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verify", type=int, default=32)
    args.add_argument("--games", type=int, default=8192)
    args.add_argument("--lanes", type=int, help="queue width (default: up to 1024)")
    args.add_argument("--repeats", type=int, default=5)
    args.add_argument("--queue-only", action="store_true", help="Skip the full-size resident batch for large runs")
    mode = args.add_mutually_exclusive_group()
    mode.add_argument("--pivots", action="store_true", help="Include U-turn, Volt Switch and Flip Turn")
    mode.add_argument("--mixed", action="store_true", help="Interleave direct and pivot pairs in both orientations")
    mode.add_argument("--items", action="store_true", help="Test Focus Sash and HP berries with pivots")
    mode.add_argument("--held", action="store_true", help="Add Leftovers, Rocky Helmet and Shell Bell to the item fixture")
    mode.add_argument("--stats", action="store_true", help="Use Champions SP and natures on the held-item teams")
    mode.add_argument("--abilities", action="store_true", help="Add Rough Skin, Levitate and Multiscale")
    mode.add_argument("--stages", action="store_true", help="Exercise Intimidate, Swords Dance and stage resets")
    args.add_argument("--require-tpu", action="store_true")
    opt = args.parse_args()
    if opt.lanes is None:
        opt.lanes = min(1024, opt.games)
    if min(opt.verify, opt.games, opt.lanes, opt.repeats) < 1 or opt.lanes > opt.games:
        args.error("all sizes must be positive and lanes <= games")
    if opt.require_tpu and jax.default_backend() != "tpu":
        args.error("TPU requested but JAX selected " + jax.default_backend())

    left, right = (PIVOT_LEFT, PIVOT_RIGHT) if opt.pivots else (LEFT, RIGHT)
    if opt.items:
        left, right = ITEM_LEFT, ITEM_RIGHT
    if opt.held:
        left, right = HELD_LEFT, HELD_RIGHT
    if opt.stats:
        left, right = STAT_LEFT, STAT_RIGHT
    if opt.abilities:
        left, right = ABILITY_LEFT, ABILITY_RIGHT
    if opt.stages:
        left, right = STAGE_LEFT, STAGE_RIGHT
    checked = verify(opt.verify, left=left, right=right, mixed=opt.mixed)
    tables = mixed_schedule(0, opt.games) if opt.mixed else compile_matchup(left, right)
    host = tables, battle.prepare_seeds(0, opt.games)
    match, seeds = jax.block_until_ready(jax.device_put(host))
    methods = {
        "resident": lambda: battle.play(match, seeds),
        "waves": lambda: play_queue(match, seeds, lanes=opt.lanes, refill=False),
        "refill": lambda: play_queue(match, seeds, lanes=opt.lanes),
    }
    if opt.queue_only:
        del methods["resident"]
    warm = {name: jax.device_get(run()) for name, run in methods.items()}
    ref = warm["waves" if opt.queue_only else "resident"]
    if ref.invalid.any() or (ref.steps < 2).any() or (not opt.queue_only and not (ref.phase == Phase.TERMINAL).all()):
        raise ValueError("unsupported or incomplete games")
    for output in (warm["waves"], warm["refill"]):
        for field in ("winner", "steps", "invalid"):
            np.testing.assert_array_equal(getattr(output, field), getattr(ref, field))

    timings = {name: [] for name in methods}
    uploads, downloads = [], []
    for i in range(opt.repeats):
        begin = perf_counter()
        jax.block_until_ready(jax.device_put(host, may_alias=False))
        uploads.append(perf_counter() - begin)
        for name in reversed(methods) if i % 2 else methods:
            begin = perf_counter()
            output = jax.block_until_ready(methods[name]())
            timings[name].append(perf_counter() - begin)
            if name == "refill":
                begin = perf_counter()
                jax.device_get(output)
                downloads.append(perf_counter() - begin)

    decisions = int(ref.steps.sum())
    features = tables.tables if opt.mixed else tables
    report = {
        "scope": "restricted matchups, synchronized resident calls include dispatch",
        "device": jax.devices()[0].device_kind,
        "pivots": opt.mixed or left is not LEFT,
        "items": features.items is not None,
        "persistent_items": features.leftovers is not None,
        "stat_builds": opt.stats or opt.abilities or opt.stages,
        "defensive_abilities": opt.abilities or opt.stages,
        "stages": features.staged_base is not None,
        "matchups": len(MIXED_PAIRS) if opt.mixed else 1,
        "games": opt.games,
        "lanes": opt.lanes,
        "verified": opt.verify,
        "verified_steps": checked,
        "decisions": decisions,
        "wins_p1": int((ref.winner == 0).sum()),
        "wins_p2": int((ref.winner == 1).sum()),
        "max_decisions": int(ref.steps.max()),
        "input_put_ms": statistics.median(uploads) * 1000,
        "result_get_ms": statistics.median(downloads) * 1000,
    }
    for name, samples in timings.items():
        dt = statistics.median(samples)
        if name == "resident":
            width, rounds = opt.games, int(ref.steps.max()) - 1
        else:
            width, rounds = opt.lanes, int(warm[name].rounds)
        report[name] = {
            "median_ms": dt * 1000,
            "games_s": opt.games / dt,
            "decisions_s": decisions / dt,
            "rounds_after_preview": rounds,
            "active_fraction_after_preview": (decisions - opt.games) / (rounds * width),
        }
    report["refill_minus_waves_ms"] = report["refill"]["median_ms"] - report["waves"]["median_ms"]
    primary = "refill" if opt.queue_only else "resident"
    width = opt.lanes if opt.queue_only else opt.games
    report.update(
        primary=primary,
        games_s=report[primary]["games_s"],
        decisions_s=report[primary]["decisions_s"],
        lane_utilization=decisions / (opt.games + report[primary]["rounds_after_preview"] * width),
    )
    if opt.queue_only:
        executable = play_queue.lower(match, seeds, lanes=opt.lanes).compile()
        try:
            memory = executable.memory_analysis()
        except NotImplementedError:
            memory = None
        if memory is not None:
            report["refill"]["compiler_temp_bytes"] = memory.temp_size_in_bytes
            report["refill"]["compiler_input_bytes"] = memory.argument_size_in_bytes
            report["refill"]["compiler_output_bytes"] = memory.output_size_in_bytes
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
