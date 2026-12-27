#!/usr/bin/env python3
"""Validate all curated Reg M-D team pools against pinned Showdown TeamValidator and Rust Dex."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pokax  # noqa: E402
from pokax.common.constants import default_teams_dir  # noqa: E402
from pokax.common.ps_bridge import ShowdownRefClient, to_ps_id  # noqa: E402

ILLUSION_SPECIES = {"zoroark", "zoroarkhisui"}


def _parse_team_sets(text: str) -> List[Tuple[str, str, str, Tuple[str, ...]]]:
    """Extract (species_id, item_id, ability_id, sorted_move_ids) from Showdown export text."""
    sets = []
    for block in text.strip().split("\n\n"):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        header = lines[0]
        item = ""
        if " @ " in header:
            header, item = header.split(" @ ", 1)
        for suffix in (" (M)", " (F)"):
            if header.endswith(suffix):
                header = header[: -len(suffix)].strip()
        ability = ""
        moves = []
        for ln in lines[1:]:
            if ln.startswith("Ability:"):
                ability = ln.split(":", 1)[1].strip()
            elif ln.startswith("- "):
                moves.append(to_ps_id(ln[2:]))
        sets.append((to_ps_id(header), to_ps_id(item), to_ps_id(ability), tuple(sorted(moves))))
    return sets


def validate_split(
    split_dir: Path,
    client: ShowdownRefClient,
    env: pokax.common.env.PokeEnv,
    *,
    format_id: str = "gen9championsbssregmd",
) -> Tuple[int, List[str], Dict[str, Set[Tuple[str, str, Tuple[str, ...]]]]]:
    files = sorted(p for p in split_dir.glob("*.txt") if p.is_file())
    errors: List[str] = []
    species_sets: Dict[str, Set[Tuple[str, str, Tuple[str, ...]]]] = defaultdict(set)

    if not files:
        errors.append(f"{split_dir}: no .txt team files found")
        return 0, errors, species_sets

    for path in files:
        text = path.read_text(encoding="utf-8").strip()
        # 1. Check Illusion exclusion
        parsed_meta = _parse_team_sets(text)
        if len(parsed_meta) != 6:
            errors.append(f"{path}: expected 6 Pokemon, found {len(parsed_meta)}")
        for sp_id, it_id, ab_id, mv_ids in parsed_meta:
            if sp_id in ILLUSION_SPECIES:
                errors.append(f"{path}: contains disallowed Illusion species '{sp_id}'")
            species_sets[sp_id].add((it_id, ab_id, mv_ids))

        # 2. Pinned Showdown TeamValidator
        resp = client.call({"cmd": "validate", "format": format_id, "team": text})
        if resp["problems"]:
            errors.append(f"{path}: Showdown TeamValidator rejected: {resp['problems']}")

        # 3. Rust engine team parser (strictly Lv.50 Champions)
        try:
            env.reset(text, text, seed=0)
        except Exception as exc:
            errors.append(f"{path}: Rust engine failed to parse team: {exc}")

    return len(files), errors, species_sets


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate curated Reg M-D train/eval team pools")
    parser.add_argument(
        "--dirs",
        nargs="+",
        default=None,
        help="Directories to validate (defaults to regmd_train and regmd_eval)",
    )
    args = parser.parse_args()

    dirs = (
        [Path(d) for d in args.dirs]
        if args.dirs
        else [default_teams_dir("regmd_train"), default_teams_dir("regmd_eval")]
    )
    env = pokax.make("champions_singles_regmd")
    all_errors: List[str] = []

    with ShowdownRefClient(ROOT) as client:
        for d in dirs:
            count, errs, sp_sets = validate_split(d, client, env)
            all_errors.extend(errs)
            multi_set_species = sum(1 for variants in sp_sets.values() if len(variants) >= 2)
            print(
                f"[Teams] {d}: {count} teams, {len(sp_sets)} unique species, "
                f"{multi_set_species} species with >=2 distinct sets, {len(errs)} errors"
            )
            for e in errs:
                print(f"  ERROR: {e}")

    if all_errors:
        print(f"[FAILED] {len(all_errors)} validation error(s).")
        return 1
    print("[PASS] All team pools validated cleanly against Showdown & Rust Dex.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
