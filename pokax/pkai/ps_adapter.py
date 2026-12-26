"""Thin façade over the native Rust `ShowdownAdapter` in `pokax._core.pkai`."""

from __future__ import annotations

import json
from typing import Any, Dict, Sequence, Union

from pokax._core.pkai import ShowdownAdapter, action_json_to_showdown

# Alias kept for ergonomics & backwards compatibility
ShowdownToPkAIAdapter = ShowdownAdapter


def pkai_action_to_showdown(
    action: Union[str, Dict[str, Any]],
    party_order: Sequence[int],
) -> str:
    """Translate a canonical `PkAIAction` (JSON str or dict) to Showdown choice syntax in Rust."""
    act_json = action if isinstance(action, str) else json.dumps(action, separators=(",", ":"))
    return str(action_json_to_showdown(act_json, [int(x) for x in party_order]))


__all__ = ["ShowdownAdapter", "ShowdownToPkAIAdapter", "pkai_action_to_showdown"]
