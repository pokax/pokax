"""PkAI v3.0 thin Python façade backed 100% by Rust `pokax._core.pkai`
(modeled after Equim-chan/Mortal's `libriichi.mjai`)."""

from pokax._core.pkai import (
    PKAI_VERSION,
    ActionCandidate,
    ReplayLoader,
    ShowdownAdapter,
)
from pokax.pkai.io import read_pkai_jsonl, write_pkai_jsonl
from pokax.pkai.ps_adapter import pkai_action_to_showdown
from pokax.pkai.replay import (
    extract_showdown_html_replay,
    load_replay_for_playback,
    load_showdown_replay,
    pkai_to_showdown_lines,
    public_hp,
    render_showdown_html,
    showdown_lines_to_pkai,
)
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
    "action_joint",
    "action_move",
    "action_noop",
    "action_struggle",
    "action_switch",
    "action_team_select",
    "extract_showdown_html_replay",
    "load_replay_for_playback",
    "load_showdown_replay",
    "pkai_action_to_showdown",
    "pkai_to_showdown_lines",
    "public_hp",
    "read_pkai_jsonl",
    "render_showdown_html",
    "showdown_lines_to_pkai",
    "validate_viewer_isolation",
    "write_pkai_jsonl",
]
