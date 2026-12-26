"""6-choose-3 Singles format family (Pokémon Champions Ranked Singles Reg M-D)."""

from pokax.singles_63.action import (
    BattleAction,
    decode_battle_action,
    decode_preview_index,
    encode_battle_action,
    encode_preview_order,
)
from pokax.singles_63.config import CHAMPIONS_REG_MD, CHAMPIONS_REG_MD_OTS, SV_BSS
from pokax.singles_63.env import Singles63Env, Singles63VecEnv
from pokax.singles_63.preview_game import (
    expected_best_response,
    solve_zero_sum_nash,
    solve_zero_sum_qre,
)

__all__ = [
    "BattleAction",
    "CHAMPIONS_REG_MD",
    "CHAMPIONS_REG_MD_OTS",
    "SV_BSS",
    "Singles63Env",
    "Singles63VecEnv",
    "decode_battle_action",
    "decode_preview_index",
    "encode_battle_action",
    "encode_preview_order",
    "expected_best_response",
    "solve_zero_sum_nash",
    "solve_zero_sum_qre",
]
