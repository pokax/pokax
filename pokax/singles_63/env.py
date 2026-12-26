"""Thin format-family Env classes for 6-choose-3 Singles.

Directly mirrors `mahjax/mahjong_4p/env.py` and `mahjax/mahjong_3p/env.py`.
"""

from __future__ import annotations

from types import ModuleType
from typing import ClassVar

from pokax.common.config import RulesetConfig
from pokax.common.env import PokeEnv, PokeVecEnv
from pokax.singles_63 import config, constants, observation


class Singles63Env(PokeEnv):
    """6-choose-3 Singles battle environment (Pokémon Champions Ranked Reg M-D)."""

    constants: ClassVar[ModuleType] = constants
    observation: ClassVar[ModuleType] = observation
    CHAMPIONS_REG_MD: ClassVar[RulesetConfig] = config.CHAMPIONS_REG_MD
    CHAMPIONS_REG_MD_OTS: ClassVar[RulesetConfig] = config.CHAMPIONS_REG_MD_OTS
    SV_BSS: ClassVar[RulesetConfig] = config.SV_BSS
    DEFAULT_CONFIG: ClassVar[RulesetConfig] = config.CHAMPIONS_REG_MD


class Singles63VecEnv(PokeVecEnv):
    """Rayon-parallel batched 6-choose-3 Singles environment for JAX training."""

    constants: ClassVar[ModuleType] = constants
    observation: ClassVar[ModuleType] = observation
    CHAMPIONS_REG_MD: ClassVar[RulesetConfig] = config.CHAMPIONS_REG_MD
    CHAMPIONS_REG_MD_OTS: ClassVar[RulesetConfig] = config.CHAMPIONS_REG_MD_OTS
    DEFAULT_CONFIG: ClassVar[RulesetConfig] = config.CHAMPIONS_REG_MD
