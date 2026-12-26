"""PkAI v1.0 thin Python façade backed 100% by Rust `pokax._core.pkai`
(modeled after Equim-chan/Mortal's `libriichi.mjai`)."""

from pokax._core.pkai import (
    PKAI_VERSION,
    ActionCandidate,
    ReplayLoader,
    ShowdownAdapter,
)
from pokax.pkai.io import read_pkai_jsonl, write_pkai_jsonl
from pokax.pkai.ps_adapter import ShowdownToPkAIAdapter, pkai_action_to_showdown
from pokax.pkai.schema import (
    action_joint,
    action_move,
    action_noop,
    action_struggle,
    action_switch,
    action_team_select,
    validate_viewer_isolation,
)

__all__ = [
    "PKAI_VERSION",
    "ActionCandidate",
    "ReplayLoader",
    "ShowdownAdapter",
    "ShowdownToPkAIAdapter",
    "action_joint",
    "action_move",
    "action_noop",
    "action_struggle",
    "action_switch",
    "action_team_select",
    "pkai_action_to_showdown",
    "read_pkai_jsonl",
    "validate_viewer_isolation",
    "write_pkai_jsonl",
]
