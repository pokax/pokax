"""Compile/instantiation-time structural constants for 6-choose-3 Singles.

Directly analogous to `mahjax/mahjong_4p/constants.py` and `mahjax/mahjong_3p/constants.py`.
"""

from __future__ import annotations

from typing import Final, Tuple

import numpy as np

from pokax.common.constants import (
    EVENT_FEAT_DIM,
    EVENT_HISTORY_LEN,
    EVENT_ID_DIM,
    EVENT_TYPE_VOCAB,
    GLOBAL_DIM,
    MAX_MOVES,
    MAX_TEAM_SIZE,
    MON_FEAT_DIM,
    MON_ID_DIM,
    MOVE_FEAT_DIM,
    MOVE_PHYSICS_DIM,
    NUM_PLAYERS,
    OBS_SCHEMA_VERSION,
    ObsFeatureMask,
)

ACTIVE_SLOTS: Final[int] = 1
TEAM_SIZE: Final[int] = 6
BRING_SIZE: Final[int] = 3

# Full ordered 3-permutations P(6, 3) = 120 (preserves Illusion last-slot order)
PREVIEW_ACTION_DIM: Final[int] = 120
# Canonical unordered-back subset: 6 leads * C(5, 2) = 60
CANONICAL_PREVIEW_DIM: Final[int] = 60

# Compact 16-action singles battle space:
# 0..3 move, 4..7 mega+move, 8..13 switch to stable mon_id 0..5, 14 struggle, 15 noop
BATTLE_ACTION_DIM: Final[int] = 16


def _build_preview_tables() -> Tuple[Tuple[Tuple[int, int, int], ...], np.ndarray]:
    orders = []
    canonical = np.zeros(PREVIEW_ACTION_DIM, dtype=np.bool_)
    idx = 0
    for lead in range(TEAM_SIZE):
        for b1 in range(TEAM_SIZE):
            if b1 == lead:
                continue
            for b2 in range(TEAM_SIZE):
                if b2 == lead or b2 == b1:
                    continue
                orders.append((lead, b1, b2))
                if b1 < b2:
                    canonical[idx] = True
                idx += 1
    return tuple(orders), canonical


PREVIEW_ORDERS: Final[Tuple[Tuple[int, int, int], ...]] = _build_preview_tables()[0]
CANONICAL_60_MASK: Final[np.ndarray] = _build_preview_tables()[1]
CANONICAL_60_INDICES: Final[np.ndarray] = np.flatnonzero(CANONICAL_60_MASK)

__all__ = [
    "ACTIVE_SLOTS",
    "BATTLE_ACTION_DIM",
    "BRING_SIZE",
    "CANONICAL_60_INDICES",
    "CANONICAL_60_MASK",
    "CANONICAL_PREVIEW_DIM",
    "EVENT_FEAT_DIM",
    "EVENT_HISTORY_LEN",
    "EVENT_ID_DIM",
    "EVENT_TYPE_VOCAB",
    "GLOBAL_DIM",
    "MAX_MOVES",
    "MAX_TEAM_SIZE",
    "MON_FEAT_DIM",
    "MON_ID_DIM",
    "MOVE_FEAT_DIM",
    "MOVE_PHYSICS_DIM",
    "NUM_PLAYERS",
    "OBS_SCHEMA_VERSION",
    "ObsFeatureMask",
    "PREVIEW_ACTION_DIM",
    "PREVIEW_ORDERS",
    "TEAM_SIZE",
]
