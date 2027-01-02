"""Shared constants and bundled format data path discovery."""

from __future__ import annotations

from enum import IntEnum, IntFlag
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


class ObsFeatureMask(IntFlag):
    """Orthogonal bitmask gating upper-layer observation channels (matches Rust `encode::obs_mask`)."""

    NONE = 0
    GLOBAL_FIELD = 1 << 0
    OWN_EXACT_STATS = 1 << 1
    ENTITY_IDENTITY = 1 << 2
    TACTICAL_VOLATILES = 1 << 3
    MOVE_CATALOG = 1 << 4
    OWN_PP = 1 << 5
    OPP_PP = 1 << 6
    SPEED_BOUNDS = 1 << 7
    DAMAGE_PHYSICS = 1 << 8
    EVENT_HISTORY = 1 << 9

    ALL = (1 << 10) - 1
    PROTOCOL_ONLY = ALL & ~(OPP_PP | SPEED_BOUNDS | DAMAGE_PHYSICS)
    NO_DAMAGE_PRED = ALL & ~DAMAGE_PHYSICS
    NO_SPEED_PRED = ALL & ~SPEED_BOUNDS
    NO_PHYSICS = ALL & ~(SPEED_BOUNDS | DAMAGE_PHYSICS)


NUM_PLAYERS: Final[int] = 2
MAX_TEAM_SIZE: Final[int] = 6
MAX_MOVES: Final[int] = 4

# Observation schema version & feature dimensions (verified against rust/src/encode.rs, physics.rs, tracker.rs)
OBS_SCHEMA_VERSION: Final[int] = 3
GLOBAL_DIM: Final[int] = 44
MON_FEAT_DIM: Final[int] = 52
MON_ID_DIM: Final[int] = 4
MOVE_FEAT_DIM: Final[int] = 15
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
