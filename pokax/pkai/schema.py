"""Thin PkAI v3.0 schema helpers delegating validation strictly to Rust `pokax._core.pkai`."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Sequence, Union

from pokax._core.pkai import PKAI_VERSION, validate_viewer_isolation_json


def action_team_select(order: Sequence[int]) -> Dict[str, Any]:
    return {"type": "team_select", "order": [int(x) for x in order]}


def action_move(
    move_slot: int,
    *,
    mega: bool = False,
    gimmick: str = "none",
    slot: int = 0,
    target: str = "none",
) -> Dict[str, Any]:
    resolved_gimmick = "mega" if mega and gimmick == "none" else gimmick
    return {
        "type": "move",
        "slot": int(slot),
        "move_slot": int(move_slot),
        "gimmick": resolved_gimmick,
        "target": target,
    }


def action_switch(to_mon: int, *, slot: int = 0) -> Dict[str, Any]:
    return {"type": "switch", "slot": int(slot), "to_mon": int(to_mon)}


def action_struggle(*, slot: int = 0) -> Dict[str, Any]:
    return {"type": "struggle", "slot": int(slot)}


def action_noop() -> Dict[str, Any]:
    return {"type": "noop"}


def action_joint(slot_actions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Simultaneous multi-slot action pair for Doubles formats (e.g. 64 VGC)."""
    return {"type": "joint", "slot_actions": list(slot_actions)}


def validate_viewer_isolation(
    events: Iterable[Union[str, Dict[str, Any]]],
    viewer: str,
) -> List[str]:
    """Audit a PkAI event stream for CTS hidden-information leakage inside Rust."""
    lines = [ev if isinstance(ev, str) else json.dumps(ev, separators=(",", ":")) for ev in events]
    return list(validate_viewer_isolation_json(lines, viewer))


__all__ = [
    "PKAI_VERSION",
    "action_joint",
    "action_move",
    "action_noop",
    "action_struggle",
    "action_switch",
    "action_team_select",
    "validate_viewer_isolation",
]
