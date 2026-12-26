"""pokax: Pokémon Champions simulator with Rust exact core, PkAI protocol,
and Mahjax-style modular rule architecture."""

from pokax.arena import Arena, BattleActor, MatchResult, PreviewActor, SplitActor
from pokax.common.config import FormatShape, RulesetConfig
from pokax.core import Env, EnvId, StepResult, VecEnv, available_envs, make

__version__ = "0.1.0"

__all__ = [
    "Arena",
    "BattleActor",
    "Env",
    "EnvId",
    "FormatShape",
    "MatchResult",
    "PreviewActor",
    "RulesetConfig",
    "SplitActor",
    "StepResult",
    "VecEnv",
    "__version__",
    "available_envs",
    "make",
]
