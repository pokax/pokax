"""Parity and timing for the restricted direct-damage device simulator."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pokax  # noqa: E402
from pokax.accelerator import battle  # noqa: E402
from pokax.accelerator.fixtures import FIXTURES, LEFT, MIXED_PAIRS, RIGHT, SUITE_PAIRS  # noqa: E402
from pokax.accelerator.matchup import ITEM_NAMES, compile_matchup, compile_pool, reference_team  # noqa: E402
from pokax.accelerator.queue import play_queue, replay_schedule  # noqa: E402
from pokax.common.constants import Phase  # noqa: E402
from scripts.benchmark_backends import Vulkan, Xla  # noqa: E402


def mixed_schedule(first: int, count: int, pairs=MIXED_PAIRS):
    return compile_pool(pairs, (np.arange(count) + first % len(pairs)) % len(pairs))


def _preview(match, seeds):
    state, actions = battle.initial(match, seeds)
    return state, actions, battle.legal_mask(state)


def _advance(match, state):
    state, actions = battle.random_step(match, state)
    return state, actions, battle.legal_mask(state)


def verify(count: int, first: int = 0, *, left=LEFT, right=RIGHT, mixed=False, pairs=None, backend=None) -> int:
    """Replay device actions in Rust, comparing all lanes on every decision."""
    backend = backend or Xla()
    if mixed:
        pairs = MIXED_PAIRS
    match = mixed_schedule(first, count, pairs) if pairs else compile_matchup(left, right)
    seeds = battle.prepare_seeds(first, count)
    preview = backend.compile(_preview, match, seeds)
    state_shape, _ = jax.eval_shape(battle.initial, match, seeds)
    advance = backend.compile(_advance, match, state_shape)
    device_match, device_seeds = backend.put((match, seeds))
    frame = preview(device_match, device_seeds)
    pairs = pairs or [(left, right)]
    teams = [(reference_team(a), reference_team(b)) for a, b in pairs]
    refs = [pokax.make("champions_singles_regmd") for _ in range(count)]
    for i, env in enumerate(refs):
        env.reset(*teams[(first + i) % len(teams)], seed=first + i)
    steps = 0
    # Preview, up to two pivot requests per turn, and KO replacements.
    for _ in range(605):
        cpu, choices, masks = backend.get(frame)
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
                    "pp": [[v["pp"] for v in m["moves"]] + [0] * (4 - len(m["moves"])) for m in mons],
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
        frame = advance(device_match, frame[0])
    else:
        raise AssertionError("incomplete verification batch")
    # Independently check the terminal state, including both RNG streams, against XLA.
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
    for name in (*FIXTURES, "mixed", "suite"):
        mode.add_argument("--" + name, dest="fixture", action="store_const", const=name)
    args.set_defaults(fixture="direct")
    device = args.add_mutually_exclusive_group()
    device.add_argument("--require-tpu", action="store_true")
    device.add_argument("--vulkan-target", help="Use IREE Vulkan, e.g. gfx1201 on RX 9070 XT")
    args.add_argument("--vulkan-device", type=int, help="Vulkan device ordinal (default 0)")
    args.add_argument("--out", type=Path, help="Also save the benchmark JSON to this path")
    opt = args.parse_args()
    if opt.lanes is None:
        opt.lanes = min(1024, opt.games)
    if min(opt.verify, opt.games, opt.lanes, opt.repeats) < 1 or opt.lanes > opt.games:
        args.error("all sizes must be positive and lanes <= games")
    if opt.require_tpu and jax.default_backend() != "tpu":
        args.error("TPU requested but JAX selected " + jax.default_backend())
    if opt.vulkan_device is not None and not opt.vulkan_target:
        args.error("--vulkan-device requires --vulkan-target")
    pairs = {"mixed": MIXED_PAIRS, "suite": SUITE_PAIRS}.get(opt.fixture)
    if opt.fixture == "suite" and min(opt.verify, opt.games) < len(pairs):
        args.error(f"--suite requires at least {len(pairs)} verification and timed games")
    left, right = pairs[0] if pairs else FIXTURES[opt.fixture]
    backend = Vulkan(opt.vulkan_device or 0, opt.vulkan_target) if opt.vulkan_target else Xla()
    checked = verify(opt.verify, left=left, right=right, pairs=pairs, backend=backend)
    tables = mixed_schedule(0, opt.games, pairs) if pairs else compile_matchup(left, right)
    host = tables, battle.prepare_seeds(0, opt.games)
    inputs = backend.wait(backend.put(host))
    methods = {
        "resident": battle.play,
        "waves": partial(play_queue, lanes=opt.lanes, refill=False),
        "refill": partial(play_queue, lanes=opt.lanes),
    }
    if opt.queue_only:
        del methods["resident"]
    programs = {name: backend.compile(fn, *host) for name, fn in methods.items()}
    warm = {name: backend.get(run(*inputs)) for name, run in programs.items()}
    reference = "waves" if opt.queue_only else "resident"
    ref = warm[reference]
    if ref.invalid.any() or (ref.steps < 2).any() or (not opt.queue_only and not (ref.phase == Phase.TERMINAL).all()):
        raise ValueError("unsupported or incomplete games")
    for output in (warm["waves"], warm["refill"]):
        for field in ("winner", "steps", "invalid"):
            np.testing.assert_array_equal(getattr(output, field), getattr(ref, field))

    # For Vulkan compare every timed game with the independent XLA executable.
    if opt.vulkan_target:
        oracle = jax.device_get(methods[reference](*host))
        for a, b in zip(jax.tree.leaves(ref), jax.tree.leaves(oracle), strict=True):
            np.testing.assert_array_equal(a, b)

    schedule = backend.compile(partial(replay_schedule, lanes=opt.lanes), ref.steps)
    lengths = backend.wait(backend.put(ref.steps))
    rounds = backend.get(schedule(lengths))
    np.testing.assert_array_equal(rounds, warm["refill"].rounds)
    timings = {name: [] for name in methods}
    uploads, downloads, compaction = [], [], []
    for i in range(opt.repeats):
        begin = perf_counter()
        inputs = backend.wait(backend.put(host))
        uploads.append(perf_counter() - begin)
        begin = perf_counter()
        backend.wait(schedule(lengths))
        compaction.append(perf_counter() - begin)
        for name in reversed(methods) if i % 2 else methods:
            begin = perf_counter()
            output = backend.wait(programs[name](*inputs))
            timings[name].append(perf_counter() - begin)
            if name == "refill":
                begin = perf_counter()
                backend.get(output)
                downloads.append(perf_counter() - begin)

    decisions = int(ref.steps.sum())
    features = tables.tables if pairs else tables
    report = {
        "scope": "restricted matchups, synchronized resident calls include dispatch",
        "device": backend.device,
        "backend": backend.name,
        "vulkan_target": opt.vulkan_target,
        "jax_version": jax.__version__,
        "fixture": opt.fixture,
        "repeats": opt.repeats,
        "pivots": bool(features.pivot.any()),
        "items": features.items is not None,
        "persistent_items": features.leftovers is not None,
        "stat_builds": opt.fixture in ("stats", "abilities", "stages", "suite"),
        "defensive_abilities": features.multiscale is not None,
        "stages": features.staged_base is not None,
        "matchups": len(pairs) if pairs else 1,
        "games": opt.games,
        "lanes": opt.lanes,
        "verified": opt.verify,
        "verified_steps": checked,
        "decisions": decisions,
        "wins_p1": int((ref.winner == 0).sum()),
        "wins_p2": int((ref.winner == 1).sum()),
        "max_decisions": int(ref.steps.max()),
        "compaction_replay_ms": statistics.median(compaction) * 1000,
        "compaction_rounds": int(rounds),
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
    if opt.queue_only and not opt.vulkan_target:
        executable = programs["refill"]
        try:
            memory = executable.memory_analysis()
        except NotImplementedError:
            memory = None
        if memory is not None:
            report["refill"]["compiler_temp_bytes"] = memory.temp_size_in_bytes
            report["refill"]["compiler_input_bytes"] = memory.argument_size_in_bytes
            report["refill"]["compiler_output_bytes"] = memory.output_size_in_bytes
    result = json.dumps(report, indent=2)
    if opt.out:
        opt.out.parent.mkdir(parents=True, exist_ok=True)
        opt.out.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
