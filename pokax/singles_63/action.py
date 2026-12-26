"""Quantized action codec for 6-choose-3 Singles, delegating directly to Rust `pokax._core.pkai`."""

from __future__ import annotations

import json
from enum import IntEnum
from typing import Any, Dict, Sequence, Tuple, Union

from pokax._core.pkai import (
    decode_battle_action_json,
    decode_preview_action_json,
    encode_battle_action_json,
)
from pokax._core.pkai import (
    decode_preview_index as _rust_decode_preview_index,
)
from pokax._core.pkai import (
    encode_preview_order as _rust_encode_preview_order,
)


class BattleAction(IntEnum):
    MOVE_0 = 0
    MOVE_1 = 1
    MOVE_2 = 2
    MOVE_3 = 3
    MEGA_MOVE_0 = 4
    MEGA_MOVE_1 = 5
    MEGA_MOVE_2 = 6
    MEGA_MOVE_3 = 7
    SWITCH_0 = 8
    SWITCH_1 = 9
    SWITCH_2 = 10
    SWITCH_3 = 11
    SWITCH_4 = 12
    SWITCH_5 = 13
    STRUGGLE = 14
    NOOP = 15


def decode_preview_index(index: int) -> Tuple[int, int, int]:
    """Decode preview action ID `0..119` -> `(lead, back1, back2)` in Rust."""
    a, b, c = _rust_decode_preview_index(int(index))
    return (int(a), int(b), int(c))


def encode_preview_order(order: Sequence[int]) -> int:
    """Encode `(lead, back1, back2)` -> preview action ID `0..119` in Rust."""
    return int(_rust_encode_preview_order([int(x) for x in order]))


def preview_index_to_pkai(index: int) -> Dict[str, Any]:
    return json.loads(decode_preview_action_json(int(index)))


def decode_battle_action(index: int) -> Dict[str, Any]:
    """Decode quantized battle action ID `0..15` -> canonical `PkAIAction` dict via Rust."""
    return json.loads(decode_battle_action_json(int(index)))


def encode_battle_action(action: Union[str, Dict[str, Any]]) -> int:
    """Encode canonical `PkAIAction` (JSON str or dict) -> quantized ID `0..15` in Rust."""
    raw = action if isinstance(action, str) else json.dumps(action, separators=(",", ":"))
    return int(encode_battle_action_json(raw))
