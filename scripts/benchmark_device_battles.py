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
from pokax.accelerator.fixtures import LEFT, RIGHT  # noqa: E402
from pokax.accelerator.matchup import compile_matchup, reference_team  # noqa: E402
from pokax.common.constants import Phase  # noqa: E402


def verify(count: int, first: int = 0) -> int:
    """Replay device actions in Rust, comparing all lanes on every decision."""
    match = compile_matchup(LEFT, RIGHT)
    seeds = battle.prepare_seeds(first, count)
    state, actions = battle.initial(match, seeds)
    teams = reference_team(LEFT), reference_team(RIGHT)
    refs = [pokax.make("champions_singles_regmd") for _ in range(count)]
    for i, env in enumerate(refs):
        env.reset(*teams, seed=first+i)
    steps = 0
    for _ in range(205):
        cpu, choices, masks = jax.device_get((state, actions, battle.legal_mask(state)))
        for i, env in enumerate(refs):
            if env.engine.terminated:
                continue
            steps += 1
            env.engine.step_indices(*map(int, choices[i]))
            projection = env.state_projection()
            context = f"seed={first+i}, step={cpu.steps[i]}, actions={choices[i]}"
            for s, side in enumerate(projection["sides"]):
                mons = side["pokemon"]
                actual = {
                    "turn": int(cpu.turn[i]),
                    "phase": int(cpu.phase[i]),
                    "winner": int(cpu.winner[i]),
                    "order": cpu.party[i,s].tolist(),
                    "hp": cpu.hp[i,s].tolist(),
                    "pp": cpu.pp[i,s].tolist(),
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
                    actual["mask"] = int(masks[i,s] @ (1 << np.arange(16)))
                    expected["mask"] = env.engine.action_candidate(s).battle_mask_bits
                if actual != expected or cpu.invalid[i]:
                    raise AssertionError(f"{context} side={s}: {actual=} {expected=}")
        if (cpu.phase == Phase.TERMINAL).all():
            break
        state, actions = battle.random_step(match, state)
    else:
        raise AssertionError("incomplete verification batch")
    final = jax.device_get(battle.play(match, seeds))
    for a,b in zip(cpu,final,strict=True):
        np.testing.assert_array_equal(a,b)
    return steps


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verify", type=int, default=32)
    args.add_argument("--games", type=int, default=8192)
    args.add_argument("--repeats", type=int, default=5)
    opt = args.parse_args()
    if min(vars(opt).values()) < 1:
        args.error("all sizes must be positive")
    checked = verify(opt.verify)
    match = jax.device_put(compile_matchup(LEFT, RIGHT))
    seeds = jax.device_put(battle.prepare_seeds(0, opt.games))
    jax.block_until_ready(battle.play(match, seeds))
    times=[]
    for _ in range(opt.repeats):
        start=perf_counter()
        result=jax.block_until_ready(battle.play(match, seeds))
        times.append(perf_counter()-start)
    result=jax.device_get(result)
    if result.invalid.any() or not (result.phase == Phase.TERMINAL).all():
        raise ValueError("unsupported or incomplete games")
    dt=statistics.median(times)
    print(json.dumps(dict(scope="restricted direct damage, fixed pair, resident data",
          device=jax.devices()[0].device_kind, games=opt.games, verified=opt.verify, verified_steps=checked,
          wins_p1=int((result.winner == 0).sum()), wins_p2=int((result.winner == 1).sum()),
          decisions=int(result.steps.sum()), max_decisions=int(result.steps.max()),
          lane_utilization=float(result.steps.mean()/result.steps.max()), games_s=opt.games/dt,
          decisions_s=result.steps.sum()/dt),indent=2))


if __name__ == "__main__":
    main()
