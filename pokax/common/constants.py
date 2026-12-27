"""Shared constants and bundled format data path discovery."""

from __future__ import annotations

from enum import IntEnum
from pathlib import Path
from typing import Final


class Phase(IntEnum):
    TEAM_PREVIEW = 0
    TURN = 1
    FORCE_SWITCH = 2
    TERMINAL = 3


class ViewerIdx(IntEnum):
    P1 = 0
    P2 = 1
    SPECTATOR = 2
    OMNISCIENT = 3


NUM_PLAYERS: Final[int] = 2
MAX_TEAM_SIZE: Final[int] = 6
MAX_MOVES: Final[int] = 4

# Observation schema version & feature dimensions (verified against rust/src/encode.rs, physics.rs, tracker.rs)
OBS_SCHEMA_VERSION: Final[int] = 2
GLOBAL_DIM: Final[int] = 44
MON_FEAT_DIM: Final[int] = 52
MON_ID_DIM: Final[int] = 4
MOVE_FEAT_DIM: Final[int] = 12
MOVE_PHYSICS_DIM: Final[int] = 12
EVENT_HISTORY_LEN: Final[int] = 64
EVENT_ID_DIM: Final[int] = 4
EVENT_FEAT_DIM: Final[int] = 8
EVENT_TYPE_VOCAB: Final[int] = 9


def format_json_path(format_id: str) -> Path:
    """Resolve bundled format JSON path inside `pokax/data/formats/`."""
    pkg_root = Path(__file__).resolve().parent.parent
    path = pkg_root / "data" / "formats" / f"{format_id}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Bundled format data not found: {path}. Run scripts/bundle_data.sh first."
        )
    return path


def default_teams_dir(split: str = "regmd_train") -> Path:
    """Resolve bundled Showdown-export team pool directory inside `pokax/data/teams/`."""
    pkg_root = Path(__file__).resolve().parent.parent
    path = pkg_root / "data" / "teams" / split
    if not path.exists():
        raise FileNotFoundError(f"Bundled teams directory not found: {path}")
    return path
