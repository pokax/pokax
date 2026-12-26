#!/usr/bin/env python3
"""Bit-exact differential verification against pinned Pokémon Showdown (`gen9championsbssregmd`)
+ honest Reg M-D support report + Rayon VecEnv throughput benchmark."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pokax  # noqa: E402
from pokax.common.constants import Phase  # noqa: E402
from pokax.common.ps_bridge import ShowdownRefClient  # noqa: E402
from pokax.pkai.ps_adapter import pkai_action_to_showdown  # noqa: E402
from pokax.singles_63.action import decode_battle_action, preview_index_to_pkai  # noqa: E402
from tests.fixtures import TEAM_PARITY_1, TEAM_PARITY_2  # noqa: E402


def compare_states(step_label: str, ps_state: dict, pk_state: dict) -> list[str]:
    diffs: list[str] = []
    if ps_state["ended"] != pk_state["ended"]:
        diffs.append(f"{step_label}: ended mismatch PS={ps_state['ended']} vs PK={pk_state['ended']}")
    if ps_state["ended"] and pk_state["ended"]:
        ps_w = 0 if ps_state["winner"] == "P1" else (1 if ps_state["winner"] == "P2" else None)
        if ps_w != pk_state["winner"]:
            diffs.append(f"{step_label}: winner mismatch PS={ps_w} vs PK={pk_state['winner']}")
    if ps_state["seed"] != pk_state["seed"]:
        diffs.append(f"{step_label}: PRNG seed diverged!\n  PS={ps_state['seed']}\n  PK={pk_state['seed']}")

    for s_idx in range(2):
        ps_side = ps_state["sides"][s_idx]
        pk_side = pk_state["sides"][s_idx]
        if ps_side["pokemonLeft"] != pk_side["pokemonLeft"]:
            diffs.append(
                f"{step_label}: side {s_idx} pokemonLeft PS={ps_side['pokemonLeft']} vs PK={pk_side['pokemonLeft']}"
            )
        # Match by brought partyOrder (Showdown reorders side.pokemon to match partyOrder)
        pk_by_id = {m["mon_id"]: m for m in pk_side["pokemon"]}
        for pos, mon_id in enumerate(pk_side["partyOrder"]):
            if pos >= len(ps_side["pokemon"]):
                continue
            ps_m = ps_side["pokemon"][pos]
            pk_m = pk_by_id[mon_id]
            for field in ("species", "hp", "maxhp", "fainted", "status"):
                if ps_m[field] != pk_m[field]:
                    diffs.append(
                        f"{step_label}: side {s_idx} slot {pos} (mon_id={mon_id}, {pk_m['species']}) "
                        f"{field} mismatch PS={ps_m[field]!r} vs PK={pk_m[field]!r}"
                    )
            if ps_m["boosts"] != pk_m["boosts"]:
                diffs.append(
                    f"{step_label}: side {s_idx} {pk_m['species']} boosts PS={ps_m['boosts']} vs PK={pk_m['boosts']}"
                )
    return diffs


def verify_differential_games(num_games: int = 20) -> None:
    env = pokax.make("champions_singles_regmd")
    total_turns = 0

    with ShowdownRefClient(ROOT) as client:
        ver = client.call({"cmd": "version"})
        print(f"[Oracle] Pinned Showdown commit: {ver['commit']}")

        for g in range(num_games):
            seed_hex = f"{g + 1:016x}{(g + 1) * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF:016x}"
            sodium_seed = f"sodium,{seed_hex}"
            rng = np.random.default_rng(1000 + g)

            env.reset(TEAM_PARITY_1, TEAM_PARITY_2, sodium_seed=sodium_seed)
            bid = f"diff_{g}"
            ps_resp = client.call(
                {
                    "cmd": "start",
                    "id": bid,
                    "format": "gen9championsbssregmd",
                    "seed": sodium_seed,
                    "p1": {"name": "P1", "team": TEAM_PARITY_1},
                    "p2": {"name": "P2", "team": TEAM_PARITY_2},
                }
            )
            ps_obs = ps_resp["obs"]
            ps_state = ps_resp["state"]

            step_i = 0
            while not env.engine.terminated and step_i < 150:
                step_i += 1
                phase = Phase(env.engine.phase)
                obs0 = env.observe(0)
                obs1 = env.observe(1)
                acts = [15, 15]
                ps_choices: list[str | None] = [None, None]

                for s, ob in ((0, obs0), (1, obs1)):
                    if not env.engine.needs_action(s):
                        continue
                    if phase == Phase.TEAM_PREVIEW:
                        legal = np.flatnonzero(ob["preview_mask"])
                        act_idx = int(rng.choice(legal))
                        pkai_act = preview_index_to_pkai(act_idx)
                    else:
                        legal = np.flatnonzero(ob["battle_mask"])
                        act_idx = int(rng.choice(legal))
                        pkai_act = decode_battle_action(act_idx)
                    acts[s] = act_idx
                    ps_choices[s] = pkai_action_to_showdown(pkai_act, env.engine.party_order(s))

                # Step both engines with the EXACT same decisions
                env.step((acts[0], acts[1]))
                for s, side_name in ((0, "p1"), (1, "p2")):
                    if ps_choices[s] is not None:
                        r = client.call(
                            {"cmd": "choose", "id": bid, "side": side_name, "choice": ps_choices[s]}
                        )
                        ps_obs = r["obs"]
                        ps_state = r["state"]
                        if ps_obs["errors"]["p1"] or ps_obs["errors"]["p2"]:
                            raise RuntimeError(
                                f"Game {g} step {step_i}: PS rejected choice {ps_choices[s]!r}: {ps_obs['errors']}"
                            )

                pk_state = env.state_projection()
                diffs = compare_states(f"game={g} step={step_i} turn={pk_state['turn']} choices={ps_choices}", ps_state, pk_state)
                if diffs:
                    client.call({"cmd": "close", "id": bid})
                    print("\n[PARITY MISMATCH DETECTED]")
                    for d in diffs[:15]:
                        print("  -", d)
                    sys.exit(1)

            total_turns += env.engine.turn
            client.call({"cmd": "close", "id": bid})

    print(f"[Parity PASS] {num_games}/{num_games} randomized Reg M-D 63 Singles battles ({total_turns} turns) matched Pokémon Showdown bit-for-bit (PRNG seed, HP, status, boosts, faints, winner)!")


def print_support_report() -> None:
    env = pokax.make("champions_singles_regmd")
    rep = env.support_report()
    print("\n[Honest Reg M-D Support Report — Zero Silent Skips]")
    print(f"  Format:    {rep['format_id']} (commit {env.dex.showdown_commit[:10]})")
    print(
        f"  Moves:     {rep['supported_moves']}/{rep['total_moves']} supported "
        f"(generic={rep['generic_moves']}, implemented={rep['implemented_moves']}, unsupported={len(rep['unsupported_moves'])})"
    )
    print(
        f"  Items:     {rep['supported_items']}/{rep['total_items']} supported "
        f"(unsupported={len(rep['unsupported_items'])})"
    )
    print(
        f"  Abilities: {rep['supported_abilities']}/{rep['total_abilities']} supported "
        f"(unsupported={len(rep['unsupported_abilities'])})"
    )


def benchmark_vec_env(num_envs: int = 128, steps: int = 200) -> None:
    vec = pokax.make(
        "champions_singles_regmd",
        num_envs=num_envs,
        team_pool=[TEAM_PARITY_1, TEAM_PARITY_2],
        seed=0,
    )
    obs = vec.observe()
    t0 = time.perf_counter()
    for _ in range(steps):
        p_act = np.argmax(obs["preview_mask"], axis=-1)
        b_act = np.argmax(obs["battle_mask"], axis=-1)
        acts = np.where(obs["phase"][:, None] == 0, p_act, b_act)
        obs = vec.step(acts)
    dt = time.perf_counter() - t0
    env_steps = num_envs * steps
    print(f"\n[Benchmark] VecEnv(B={num_envs}): {env_steps} env-steps in {dt:.3f}s -> {env_steps / dt:,.0f} env-steps/s")


if __name__ == "__main__":
    verify_differential_games(50)
    print_support_report()
    benchmark_vec_env()
