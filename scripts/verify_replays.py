#!/usr/bin/env python3
"""Verify real Pokémon Showdown replays against `pokax`'s Rust `ShowdownAdapter` + `Tracker`
and optionally convert verified logs into `.pkai.jsonl.zst` archives for BC / Offline RL.

Supports:
- Local Showdown `.json` replay files (standard `replay.pokemonshowdown.com/<id>.json` schema)
- Local raw Showdown protocol `.log` / `.txt` files
- Optional `--fetch <replay_id_or_url>` to download public Showdown replay JSON directly

Example:
    python scripts/verify_replays.py --inputs replays/ --export-dir pkai_replays/
    python scripts/verify_replays.py --fetch gen9championsbssregmd-1234567890
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from pokax._core import Tracker

import pokax
from pokax.pkai import ShowdownAdapter, validate_viewer_isolation, write_pkai_jsonl
from pokax.singles_63.observation import decode_single_obs


def _public_hp(line: str) -> str:
    """Project private Champions HP in bot room logs to Showdown spectator percentages."""
    fields = line.split("|")
    if len(fields) < 4 or fields[1] not in {"switch", "drag", "replace", "-damage", "-heal", "-sethp"}:
        return line
    for i in range(3, len(fields)):
        match = re.fullmatch(r"(\d+)/(\d+)( .*)?", fields[i])
        if not match:
            continue
        hp, maximum = map(int, match.group(1, 2))
        if not 0 < hp <= maximum or maximum == 100:
            continue
        pct = max(1, hp * 100 // maximum)
        color = ""
        if pct == 20:
            color = "y" if hp * 5 > maximum else "r"
        elif pct == 50:
            color = "g" if hp * 2 > maximum else "y"
        fields[i] = f"{pct}/100{color}{match[3] or ''}"
    return "|".join(fields)


def _load_replay_source(path: Path) -> Tuple[str, str, List[str]]:
    """Return `(replay_id, format_id, protocol_lines)` from a `.json` or raw `.log` file."""
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        obj = json.loads(raw)
        rid = str(obj.get("id") or path.stem)
        fmt = str(obj.get("formatid") or obj.get("format") or "gen9championsbssregmd")
        log = str(obj.get("log") or "")
        return rid, fmt, log.splitlines()
    lines = raw.splitlines()
    if lines and lines[0].startswith(">battle-"):
        # A rejoin provides the entire history again. Exclude private decisions
        # and room headers before replaying from both sides.
        start = max((i for i, line in enumerate(lines) if line == "|init|battle"), default=0)
        lines = [_public_hp(line) for line in lines[start:] if not line.startswith((">", "|request|", "|sentchoice|"))]
    return path.stem, "gen9championsbssregmd", lines


def _fetch_replay_json(id_or_url: str) -> Tuple[str, str, List[str]]:
    if id_or_url.startswith("http://") or id_or_url.startswith("https://"):
        url = id_or_url if id_or_url.endswith(".json") else f"{id_or_url}.json"
    else:
        rid = id_or_url.removesuffix(".json")
        url = f"https://replay.pokemonshowdown.com/{rid}.json"
    req = urllib.request.Request(url, headers={"User-Agent": "pokax-replay-verifier/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    rid = str(obj.get("id") or id_or_url)
    fmt = str(obj.get("formatid") or obj.get("format") or "gen9championsbssregmd")
    return rid, fmt, str(obj.get("log") or "").splitlines()


def audit_replay(
    dex: Any,
    replay_id: str,
    format_id: str,
    lines: List[str],
    *,
    export_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run Rust `ShowdownAdapter` + `validate_viewer_isolation` + `Tracker` over a PS replay."""
    # Spectator / public replay log contains strictly public info; parse from both sides' POVs.
    errors: List[str] = []
    event_count = 0
    turns = 0
    p0_events: List[str] = []

    for side in (0, 1):
        adapter = ShowdownAdapter(side, format_id=format_id, open_team_sheets=False)
        tracker = Tracker(dex, side)
        try:
            evs = adapter.parse_protocol_json(lines, None)
        except Exception as exc:
            errors.append(f"side={side} parse_protocol failed: {exc}")
            continue

        if side == 0:
            p0_events = evs
            event_count = len(evs)
            turns = int(adapter.turn)

        # Public replay logs must NEVER contain hidden-info leakage for either viewer
        viewer_name = "p1" if side == 0 else "p2"
        leaks = validate_viewer_isolation(evs, viewer_name)
        if leaks:
            errors.extend(f"side={side} leak: {msg}" for msg in leaks[:5])

        # Replay every event into Rust Tracker and assert all encoded floats are finite
        for i, ev_json in enumerate(evs):
            try:
                tracker.update(ev_json)
            except Exception as exc:
                errors.append(f"side={side} tracker.update[{i}] failed: {exc}")
                break

        obs = decode_single_obs(tracker.observe_raw())
        for key in ("global", "pokemon_entities", "move_entities", "move_physics", "event_ids", "event_feats"):
            arr = obs[key]
            if not np.all(np.isfinite(arr)):
                errors.append(f"side={side} non-finite observation tensor '{key}'")

    exported_path: str | None = None
    if export_dir is not None and not errors and p0_events:
        export_dir.mkdir(parents=True, exist_ok=True)
        out = export_dir / f"{replay_id}.pkai.jsonl.zst"
        write_pkai_jsonl(out, p0_events)
        exported_path = str(out)

    return {
        "replay_id": replay_id,
        "format_id": format_id,
        "turns": turns,
        "events": event_count,
        "ok": len(errors) == 0,
        "errors": errors,
        "exported": exported_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify real Showdown replays against pokax/pkai")
    parser.add_argument(
        "--inputs",
        nargs="*",
        default=[],
        help="Replay files (.json / .log) or directories containing replay files",
    )
    parser.add_argument(
        "--fetch",
        nargs="*",
        default=[],
        help="Public Showdown replay IDs or URLs to fetch and audit",
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        default=None,
        help="Optional directory to write verified `.pkai.jsonl.zst` archives",
    )
    args = parser.parse_args()

    sources: List[Tuple[str, str, List[str]]] = []
    for item in args.inputs:
        p = Path(item)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.suffix.lower() in (".json", ".log", ".txt") and child.is_file():
                    sources.append(_load_replay_source(child))
        elif p.is_file():
            sources.append(_load_replay_source(p))
        else:
            print(f"[WARN] path not found: {p}", file=sys.stderr)

    for fid in args.fetch:
        sources.append(_fetch_replay_json(fid))

    if not sources:
        print("No replay inputs supplied. Use --inputs <files/dirs> or --fetch <replay_id>.")
        return 1

    env = pokax.make("champions_singles_regmd")
    export_dir = Path(args.export_dir) if args.export_dir else None

    passed = 0
    failed = 0
    for rid, fmt, lines in sources:
        res = audit_replay(env.dex, rid, fmt, lines, export_dir=export_dir)
        status = "PASS" if res["ok"] else "FAIL"
        extra = f" -> {res['exported']}" if res["exported"] else ""
        print(
            f"[{status}] {res['replay_id']} ({res['format_id']}) | turns={res['turns']} events={res['events']}{extra}"
        )
        if res["ok"]:
            passed += 1
        else:
            failed += 1
            for err in res["errors"]:
                print(f"    ! {err}")

    print(f"Summary: {passed}/{passed + failed} replays passed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
