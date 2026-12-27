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
from pokax.accelerator.fixtures import LEFT, PIVOT_LEFT, PIVOT_RIGHT, RIGHT  # noqa: E402
from pokax.accelerator.matchup import compile_matchup, reference_team  # noqa: E402
from pokax.accelerator.queue import play_queue  # noqa: E402
from pokax.common.constants import Phase  # noqa: E402


def verify(count: int, first: int = 0, *, left=LEFT, right=RIGHT) -> int:
    """Replay device actions in Rust, comparing all lanes on every decision."""
    match = compile_matchup(left, right)
    seeds = battle.prepare_seeds(first, count)
    state, actions = battle.initial(match, seeds)
    teams = reference_team(left), reference_team(right)
    refs = [pokax.make("champions_singles_regmd") for _ in range(count)]
    for i, env in enumerate(refs):
        env.reset(*teams, seed=first + i)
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
                actual = {
                    "turn": int(cpu.turn[i]),
                    "phase": int(cpu.phase[i]),
                    "winner": int(cpu.winner[i]),
                    "order": cpu.party[i, s].tolist(),
                    "hp": cpu.hp[i, s].tolist(),
                    "pp": cpu.pp[i, s].tolist(),
                }
                expected = {
                    "turn": env.engine.turn,
                    "phase": env.engine.phase,
                    "winner": -1 if env.engine.winner is None else env.engine.winner,
                    "order": side["partyOrder"],
                    "hp": [m["hp"] for m in mons],
                    "pp": [[v["pp"] for v in m["moves"]] for m in mons],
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
    args.add_argument("--pivots", action="store_true", help="Include U-turn, Volt Switch and Flip Turn")
    args.add_argument("--require-tpu", action="store_true")
    opt = args.parse_args()
    if opt.lanes is None:
        opt.lanes = min(1024, opt.games)
    if min(opt.verify, opt.games, opt.lanes, opt.repeats) < 1 or opt.lanes > opt.games:
        args.error("all sizes must be positive and lanes <= games")
    if opt.require_tpu and jax.default_backend() != "tpu":
        args.error("TPU requested but JAX selected " + jax.default_backend())

    left, right = (PIVOT_LEFT, PIVOT_RIGHT) if opt.pivots else (LEFT, RIGHT)
    checked = verify(opt.verify, left=left, right=right)
    host = compile_matchup(left, right), battle.prepare_seeds(0, opt.games)
    match, seeds = jax.block_until_ready(jax.device_put(host))
    methods = {
        "resident": lambda: battle.play(match, seeds),
        "waves": lambda: play_queue(match, seeds, lanes=opt.lanes, refill=False),
        "refill": lambda: play_queue(match, seeds, lanes=opt.lanes),
    }
    warm = {name: jax.device_get(run()) for name, run in methods.items()}
    ref = warm["resident"]
    if ref.invalid.any() or not (ref.phase == Phase.TERMINAL).all():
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
    report = {
        "scope": "restricted fixed pair, synchronized resident calls include dispatch",
        "device": jax.devices()[0].device_kind,
        "pivots": opt.pivots,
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
    report.update(
        games_s=report["resident"]["games_s"],
        decisions_s=report["resident"]["decisions_s"],
        lane_utilization=float(ref.steps.mean() / ref.steps.max()),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
