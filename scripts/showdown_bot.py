"""Play Reg M-D with a trained target actor and a rotating team pool."""

import argparse
import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path

import pokax
from pokax.common.ps_bridge import ShowdownServerBot
from pokax.rl.eval import load_team_dir, make_actor_from_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--team", type=Path, required=True, help="Showdown export file or directory")
    parser.add_argument("--password-env", default="PS_PASSWORD")
    parser.add_argument("--log-dir", type=Path, default=Path("battle-logs"))
    parser.add_argument("--server-url", default="wss://sim3.psim.us/showdown/websocket")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--reconnects", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--greedy", action="store_true", help="Choose the highest-probability legal action")
    parser.add_argument("--timer", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--search", action="store_true")
    modes.add_argument("--challenge-user")
    modes.add_argument("--accept", action="store_true", help="Accept incoming Reg M-D challenges")
    args = parser.parse_args()
    password = os.environ.get(args.password_env)
    if not password:
        parser.error(f"set {args.password_env} in the environment")
    env = pokax.make("champions_singles_regmd")
    teams = load_team_dir(args.team) if args.team.is_dir() else [args.team.read_text(encoding="utf-8")]
    for team in teams:
        env.reset(team, team, seed=args.seed, official=True)
    bot = ShowdownServerBot(
        args.username, make_actor_from_checkpoint(args.checkpoint, env, greedy=args.greedy), teams,
        log_dir=args.log_dir, server_url=args.server_url, dex=env.dex, password=password, seed=args.seed,
    )
    results = asyncio.run(bot.run(
        challenge_user=args.challenge_user, search=args.search, timer=args.timer,
        max_games=args.games, reconnects=args.reconnects, timeout=args.timeout,
    ))
    for result in results:
        print(json.dumps(asdict(result)))


if __name__ == "__main__":
    main()
