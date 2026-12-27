#!/usr/bin/env python3
"""Evaluate one R-NaD checkpoint against baselines/history, or run a checkpoint league."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pokax  # noqa: E402
from pokax.common.constants import default_teams_dir  # noqa: E402
from pokax.rl.eval import (  # noqa: E402
    EVAL_BASE_SEED,
    evaluate_agent,
    evaluate_checkpoint_league,
    load_team_dir,
    make_actor_from_checkpoint,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate pokax R-NaD checkpoints on held-out teams")
    parser.add_argument("--checkpoint", type=str, default=None, help="Candidate .npz checkpoint path")
    parser.add_argument(
        "--vs-checkpoints",
        nargs="*",
        default=[],
        help="Optional historical checkpoints to play against --checkpoint",
    )
    parser.add_argument(
        "--league-dir",
        type=str,
        default=None,
        help="Directory of .npz checkpoints for pairwise league evaluation",
    )
    parser.add_argument(
        "--eval-teams-dir",
        type=str,
        default=None,
        help="Held-out eval teams directory (default: pokax/data/teams/regmd_eval)",
    )
    parser.add_argument("--max-pairs", type=int, default=None, help="Optional cap on team pairs")
    parser.add_argument("--seed", type=int, default=EVAL_BASE_SEED, help="Fixed duplicate eval seed")
    parser.add_argument("--greedy", action="store_true", help="Use greedy action selection")
    parser.add_argument("--json-out", type=str, default=None, help="Optional output JSON report path")
    args = parser.parse_args()

    if not args.checkpoint and not args.league_dir:
        parser.error("Provide --checkpoint PATH and/or --league-dir DIR")

    env = pokax.make("champions_singles_regmd")
    teams_dir = Path(args.eval_teams_dir) if args.eval_teams_dir else default_teams_dir("regmd_eval")
    eval_teams = load_team_dir(teams_dir)
    print(f"[Eval] Loaded {len(eval_teams)} held-out teams from {teams_dir} (seed={args.seed})")

    report = {}
    if args.checkpoint:
        cand = make_actor_from_checkpoint(args.checkpoint, env, use_target=True, greedy=args.greedy)
        res = evaluate_agent(
            env,
            cand,
            eval_teams,
            historical_checkpoints=args.vs_checkpoints,
            max_pairs=args.max_pairs,
            base_seed=args.seed,
            greedy_hist=args.greedy,
        )
        report["candidate"] = str(args.checkpoint)
        report["matchups"] = res
        for label, stats in res.items():
            print(
                f"  vs {label:20s}: {stats['p0_wins']:2d}-{stats['p1_wins']:2d}-{stats['ties']:2d} "
                f"(wr={stats['win_rate']:.1%}, avg_turns={stats['avg_turns']:.1f})"
            )

    if args.league_dir:
        ckpts: List[Path] = sorted(Path(args.league_dir).glob("*.npz"))
        league = evaluate_checkpoint_league(
            env,
            ckpts,
            eval_teams,
            max_pairs=args.max_pairs,
            base_seed=args.seed,
            greedy=args.greedy,
        )
        report["league"] = league
        print("[League] Average win rates:")
        for name, wr in sorted(league["avg_win_rates"].items(), key=lambda kv: -kv[1]):
            print(f"  {name:24s}: {wr:.1%}")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Eval] Wrote report to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
