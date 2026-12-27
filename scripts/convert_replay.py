#!/usr/bin/env python3
"""Convert Pokémon Showdown replays (.html/.json/.log) <-> PkAI v3.0 (.pkai / .pkai.gz / .pkai.jsonl.zst).

Examples:
    # Showdown HTML/JSON/log -> compressed .pkai.gz (default) or plain .pkai
    python scripts/convert_replay.py battle.html -o battle.pkai.gz
    python scripts/convert_replay.py battle.html -o battle.pkai
    python scripts/convert_replay.py battle-logs/local/20261227-225731/ --output-dir pkai_out/ --to pkai.gz

    # PkAI -> Showdown playable HTML replay or raw protocol log (semantic reconstruction)
    python scripts/convert_replay.py battle.pkai.gz -o battle.html
    python scripts/convert_replay.py battle.pkai -o battle.log
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from pokax.pkai import (
    load_replay_for_playback,
    load_showdown_replay,
    pkai_to_showdown_lines,
    read_pkai_jsonl,
    render_showdown_html,
    showdown_lines_to_pkai,
    write_pkai_jsonl,
)

_SHOWDOWN_SUFFIXES = (".html", ".htm", ".json", ".log", ".txt")
_PKAI_SUFFIXES = (
    ".pkai.jsonl.zst",
    ".pkai.jsonl.gz",
    ".pkai.jsonl",
    ".pkai.zst",
    ".pkai.gz",
    ".pkai",
    ".jsonl",
    ".zst",
    ".gz",
)


def _is_pkai_path(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(s) for s in _PKAI_SUFFIXES)


def _strip_known_suffix(path: Path) -> str:
    name = path.name
    for s in (
        ".pkai.jsonl.zst",
        ".pkai.jsonl.gz",
        ".pkai.jsonl",
        ".pkai.zst",
        ".pkai.gz",
        ".pkai",
        ".html",
        ".htm",
        ".json",
        ".log",
        ".txt",
    ):
        if name.lower().endswith(s):
            return name[: -len(s)]
    return path.stem


def _infer_target_format(out_path: Path | None, explicit: str | None, src_is_pkai: bool) -> str:
    if explicit:
        return explicit
    if out_path is not None:
        name = out_path.name.lower()
        if name.endswith(".pkai.jsonl.zst"):
            return "pkai.jsonl.zst"
        if name.endswith(".pkai.jsonl.gz"):
            return "pkai.jsonl.gz"
        if name.endswith(".pkai.jsonl") or name.endswith(".jsonl"):
            return "pkai.jsonl"
        if name.endswith(".pkai.zst") or name.endswith(".zst"):
            return "pkai.zst"
        if name.endswith(".pkai.gz") or name.endswith(".gz"):
            return "pkai.gz"
        if name.endswith(".pkai"):
            return "pkai"
        if name.endswith(".html") or name.endswith(".htm"):
            return "html"
        if name.endswith(".log") or name.endswith(".txt"):
            return "log"
    return "html" if src_is_pkai else "pkai.gz"


def _extract_players(lines: List[str]) -> tuple[str, str, str]:
    p1, p2, tier = "Player 1", "Player 2", "[Gen 9 Champions] BSS Reg M-D"
    for line in lines:
        if line.startswith("|player|p1|"):
            parts = line.split("|")
            if len(parts) > 3 and parts[3]:
                p1 = parts[3]
        elif line.startswith("|player|p2|"):
            parts = line.split("|")
            if len(parts) > 3 and parts[3]:
                p2 = parts[3]
        elif line.startswith("|tier|"):
            parts = line.split("|", 2)
            if len(parts) > 2 and parts[2]:
                tier = parts[2]
    return p1, p2, tier


def convert_one(
    src: Path,
    dest: Path | None,
    *,
    target_fmt: str,
    viewer: str = "spectator",
    p1_name: str | None = None,
    p2_name: str | None = None,
    to_stdout: bool = False,
    source_name: str | None = None,
) -> int:
    if target_fmt == "playback-json":
        payload = load_replay_for_playback(
            src.read_bytes(),
            filename=source_name or src.name,
            p1_name=p1_name or "Player 1",
            p2_name=p2_name or "Player 2",
        )
        encoded = json.dumps(payload, ensure_ascii=False)
        if to_stdout:
            sys.stdout.write(encoded)
            return len(payload["log"].splitlines())
        assert dest is not None
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(encoded, encoding="utf-8")
        return len(payload["log"].splitlines())

    src_is_pkai = _is_pkai_path(src)
    if target_fmt == "pkai" or target_fmt.startswith("pkai."):
        if src_is_pkai:
            events = read_pkai_jsonl(src, as_json_str=True)
        else:
            _, fmt_id, lines = load_showdown_replay(src)
            events = showdown_lines_to_pkai(lines, format_id=fmt_id, viewer=viewer)
        if to_stdout:
            if target_fmt not in ("pkai", "pkai.jsonl"):
                raise ValueError("--stdout only supports text formats (pkai, pkai.jsonl, html, log)")
            sys.stdout.write("\n".join(events) + ("\n" if events else ""))
            return len(events)
        assert dest is not None
        dest.parent.mkdir(parents=True, exist_ok=True)
        return write_pkai_jsonl(dest, events)

    if target_fmt in ("html", "log"):
        if src_is_pkai:
            events = read_pkai_jsonl(src, as_json_str=False)
            lines = pkai_to_showdown_lines(
                events,
                p1_name=p1_name or "Player 1",
                p2_name=p2_name or "Player 2",
            )
            rid = _strip_known_suffix(src)
        else:
            rid, _, lines = load_showdown_replay(src)

        if target_fmt == "log":
            content = "\n".join(lines) + ("\n" if lines else "")
        else:
            ep1, ep2, tier = _extract_players(lines)
            content = render_showdown_html(
                lines,
                replay_id=rid,
                tier=tier,
                p1_name=p1_name or ep1,
                p2_name=p2_name or ep2,
            )

        if to_stdout:
            sys.stdout.write(content)
            return len(lines)
        assert dest is not None
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        return len(lines)

    raise ValueError(f"Unsupported target format: {target_fmt}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Pokémon Showdown replays <-> PkAI v3.0")
    parser.add_argument("inputs", nargs="+", type=Path, help="Input replay files or directories")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output file path (single input)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (single or batch)")
    parser.add_argument(
        "--to",
        choices=(
            "pkai.gz",
            "pkai",
            "pkai.zst",
            "pkai.jsonl",
            "pkai.jsonl.gz",
            "pkai.jsonl.zst",
            "html",
            "log",
            "playback-json",
        ),
        default=None,
        help="Target format (inferred from output extension if omitted; defaults to pkai.gz for Showdown inputs)",
    )
    parser.add_argument(
        "--source-name",
        type=str,
        default=None,
        help="Optional original filename hint (used with --to playback-json when input is a temp file)",
    )
    parser.add_argument(
        "--pov",
        choices=("spectator", "p1", "p2"),
        default="spectator",
        help="Viewer perspective when converting Showdown -> PkAI (default: spectator)",
    )
    parser.add_argument("--p1-name", type=str, default=None, help="Override P1 display name for PkAI -> Showdown")
    parser.add_argument("--p2-name", type=str, default=None, help="Override P2 display name for PkAI -> Showdown")
    parser.add_argument("--stdout", action="store_true", help="Write converted text output to stdout (single input)")
    args = parser.parse_args()

    files: List[Path] = []
    for item in args.inputs:
        if item.is_dir():
            for child in sorted(item.iterdir()):
                if child.is_file() and (
                    child.suffix.lower() in _SHOWDOWN_SUFFIXES or _is_pkai_path(child)
                ):
                    files.append(child)
        elif item.is_file():
            files.append(item)
        else:
            parser.error(f"Input not found: {item}")

    if not files:
        parser.error("No supported replay files found")
    if (args.output is not None or args.stdout) and len(files) != 1:
        parser.error("--output / --stdout requires exactly one input file")

    for src in files:
        src_is_pkai = _is_pkai_path(src)
        target_fmt = _infer_target_format(args.output, args.to, src_is_pkai)
        dest: Path | None = None
        if not args.stdout:
            if args.output is not None:
                dest = args.output
            else:
                out_dir = args.output_dir or src.parent
                dest = out_dir / f"{_strip_known_suffix(src)}.{target_fmt}"
        count = convert_one(
            src,
            dest,
            target_fmt=target_fmt,
            viewer=args.pov,
            p1_name=args.p1_name,
            p2_name=args.p2_name,
            to_stdout=args.stdout,
            source_name=args.source_name,
        )
        if not args.stdout:
            print(f"[OK] {src} -> {dest} ({count} records)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
