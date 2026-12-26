"""Native Rust `.pkai.jsonl`, `.pkai.jsonl.zst`, and `.pkai.jsonl.gz` I/O + Rayon ReplayLoader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Union

from pokax._core.pkai import ReplayLoader, read_pkai_file, write_pkai_file


def write_pkai_jsonl(
    path: Union[str, Path],
    events: Iterable[Union[str, Dict[str, Any]]],
) -> int:
    """Validate and write PkAI events natively in Rust (auto-handles `.jsonl`, `.zst`, `.gz`)."""
    lines = [ev if isinstance(ev, str) else json.dumps(ev, separators=(",", ":")) for ev in events]
    return int(write_pkai_file(str(path), lines))


def read_pkai_jsonl(
    path: Union[str, Path],
    *,
    as_json_str: bool = False,
) -> List[Any]:
    """Read & strictly bound-check PkAI events natively in Rust (auto-handles `.jsonl`, `.zst`, `.gz`)."""
    raw_lines = read_pkai_file(str(path))
    if as_json_str:
        return list(raw_lines)
    return [json.loads(line) for line in raw_lines]


__all__ = ["ReplayLoader", "read_pkai_jsonl", "write_pkai_jsonl"]
