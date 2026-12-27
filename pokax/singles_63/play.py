"""Play a timed local Champions Singles match against a checkpoint or the damage baseline."""

import argparse
import select
import sys
import time
from pathlib import Path

import numpy as np

from pokax.common.constants import Phase
from pokax.singles_63.action import encode_preview_order
from pokax.singles_63.env import Singles63Env
from pokax.singles_63.players import MaxDamageBattleActor, RandomPreviewActor

TEAMS = Path(__file__).resolve().parents[1] / "data" / "teams"


def describe(event):
    kind = event["type"]
    actor = "You" if event.get("side") == 0 else "Bot"
    if kind == "turn":
        return f"\nTurn {event['turn']}"
    if kind == "move":
        return f"{actor} used {event['move']}" + (" (failed)" if event.get("failed") else "")
    if kind in ("switch", "damage", "heal"):
        return f"{actor} {event.get('species', kind)}  HP {event['hp_num']}/{event['hp_den']}"
    if kind in ("start_battle", "choice", "request", "end_battle"):
        return ""
    return " ".join([kind, *(f"{k}={v}" for k, v in event.items() if k not in ("type", "slot"))])


def play(env, seed, checkpoint=None, *, greedy=False):
    rng = np.random.default_rng(seed)
    preview = RandomPreviewActor(canonical_60_only=False)
    battle = MaxDamageBattleActor()
    if checkpoint:
        from pokax.rl.eval import make_actor_from_checkpoint

        preview = battle = make_actor_from_checkpoint(checkpoint, env, use_target=True, greedy=greedy)
    own = []
    pp = []
    last = time.monotonic_ns() // 1_000_000
    bot_due = last
    while not env.engine.terminated:
        for event in env.drain_pkai_events(0):
            if event["type"] == "team_preview":
                own, opp = event["teams"]
                for i, mon in enumerate(own, 1):
                    print(f"{i}. {mon['species']} @ {mon.get('item', '')}  " + ", ".join(mon["moves"]))
                print("Bot:", ", ".join(m["species"] for m in opp))
            elif event["type"] == "request":
                pp = dict(event.get("own_move_pp", []))
                bot_due = last + (5000 if sys.stdin.isatty() else 0)
            elif line := describe(event):
                print(line)
        selecting = env.phase == Phase.TEAM_PREVIEW
        human = env.engine.needs_action(0)
        bot = env.engine.needs_action(1)
        if bot and (last >= bot_due or env.phase == Phase.FORCE_SWITCH and not human):
            actor = preview if selecting else battle
            env.submit_choice(1, actor(env.observe(1), rng))
            continue
        if not human:
            print("Choice pending. Type c to cancel or press Enter to confirm.")
        elif selecting:
            print("Choose lead and two reserves in order, e.g. 1 3 5")
        else:
            mid = env.engine.party_order(0)[0]
            moves = pp.get(mid, [(name, "?") for name in own[mid]["moves"]])
            options = []
            for i in np.flatnonzero(env.observe(0)["battle_mask"]):
                if i < 8:
                    name, left = moves[i % 4]
                    label = ("Mega + " if i >= 4 else "") + f"{name} ({left} PP)"
                elif i < 14:
                    label = "switch to " + own[i - 8]["species"]
                else:
                    label = "Struggle"
                options.append(f"[{i}] {label}")
            print(own[mid]["species"], " | ".join(options))
        c = env.clock
        limit = min(c["decision_ms"][0], c["match_ms"] or 90_000)
        if bot:
            limit = min(limit, bot_due - last, c["decision_ms"][1])
        print(
            f"{c['decision_ms'][0] / 1000:.1f}s left / {c['personal_ms'][0] / 1000:.1f}s bank · q to forfeit > ",
            end="",
            flush=True,
        )
        ready = select.select([sys.stdin], [], [], max(0, (last + limit - time.monotonic_ns() // 1_000_000) / 1000))[0]
        line = sys.stdin.readline() if ready else ""
        now = time.monotonic_ns() // 1_000_000
        elapsed, last = now - last, now
        env.advance_time(elapsed)
        if elapsed >= c["decision_ms"][0] or env.engine.terminated:
            print("\nTime expired.")
            continue
        if not ready:
            print()
            continue
        if not line or line.strip().lower() in ("q", "forfeit"):
            env.forfeit(0)
            break
        try:
            if not human:
                if line.strip().lower() == "c":
                    env.cancel_choice(0)
                else:
                    bot_due = last
                continue
            if selecting:
                order = [int(i) - 1 for i in line.split()]
                if len(set(order)) != 3 or len(order) != 3 or not all(0 <= i < 6 for i in order):
                    raise ValueError("choose three distinct numbers from 1 to 6")
                action = encode_preview_order(order)
            else:
                action = int(line)
            env.submit_choice(0, action)
        except (ValueError, OverflowError) as exc:
            print(exc)
            continue
    for event in env.drain_pkai_events(0):
        if line := describe(event):
            print(line)
    print({0: "You win", 1: "Bot wins", None: "Draw"}[env.engine.winner], env.engine.end_reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", type=Path, default=TEAMS / "regmd_train/01_sun_zardy_offense.txt")
    parser.add_argument("--opponent", type=Path, default=TEAMS / "regmd_eval/01_eval_mega_gengar_core.txt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--match-seconds", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--greedy", action="store_true", help="Choose the most probable checkpoint action")
    args = parser.parse_args()
    if args.greedy and not args.checkpoint:
        parser.error("--greedy requires --checkpoint")
    env = Singles63Env()
    try:
        env.reset(
            args.team.read_text(),
            args.opponent.read_text(),
            seed=args.seed,
            official=True,
            match_ms=None if args.match_seconds is None else args.match_seconds * 1000,
        )
        play(env, args.seed, args.checkpoint, greedy=args.greedy)
    except (ValueError, OverflowError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
