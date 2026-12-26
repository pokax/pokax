"""Top-level environment API and factory, modeled after Mahjax (`mahjax/core.py`)."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Sequence, Tuple, get_args, overload

import numpy as np

if TYPE_CHECKING:
    from pokax.singles_63.env import Singles63Env, Singles63VecEnv

EnvId = Literal[
    "champions_singles_regmd",
    "champions_singles_regmd_ots",
]


@dataclass(frozen=True)
class StepResult:
    """Simultaneous 2-player step outcome for a single battle."""

    phase: int
    turn: int
    needs_action: Tuple[bool, bool]
    rewards: Tuple[float, float]
    terminated: bool
    winner: Optional[int]


class Env(abc.ABC):
    """Single-battle simultaneous 2-player environment interface."""

    @abc.abstractmethod
    def reset(
        self,
        p1_team: str,
        p2_team: str,
        *,
        seed: Optional[int] = None,
        sodium_seed: Optional[str] = None,
        record_log: bool = False,
    ) -> StepResult: ...

    @abc.abstractmethod
    def step(self, actions: Tuple[int, int]) -> StepResult: ...

    @abc.abstractmethod
    def observe(self, side: int, *, as_jax: bool = False) -> Dict[str, Any]: ...

    @abc.abstractmethod
    def observe_privileged(self, side: int, *, as_jax: bool = False) -> Dict[str, Any]: ...

    @property
    @abc.abstractmethod
    def id(self) -> EnvId: ...

    @property
    @abc.abstractmethod
    def num_players(self) -> int: ...

    @property
    @abc.abstractmethod
    def num_preview_actions(self) -> int: ...

    @property
    @abc.abstractmethod
    def num_battle_actions(self) -> int: ...

    @property
    @abc.abstractmethod
    def observation_shape(self) -> Dict[str, Tuple[int, ...]]: ...


class VecEnv(abc.ABC):
    """Rayon-parallel batched environment interface returning static-shape arrays for JAX."""

    @abc.abstractmethod
    def step(
        self, actions: np.ndarray, *, privileged: bool = False, as_jax: bool = False
    ) -> Dict[str, Any]: ...

    @abc.abstractmethod
    def observe(self, *, privileged: bool = False, as_jax: bool = False) -> Dict[str, Any]: ...

    @property
    @abc.abstractmethod
    def num_envs(self) -> int: ...


def available_envs() -> Tuple[EnvId, ...]:
    """List all environment IDs supported by `pokax.make`."""
    return get_args(EnvId)


@overload
def make(
    env_id: Literal["champions_singles_regmd", "champions_singles_regmd_ots"],
    *,
    num_envs: None = None,
    **kwargs: Any,
) -> "Singles63Env": ...


@overload
def make(
    env_id: Literal["champions_singles_regmd", "champions_singles_regmd_ots"],
    *,
    num_envs: int,
    team_pool: Sequence[str],
    **kwargs: Any,
) -> "Singles63VecEnv": ...


def make(env_id: EnvId, *, num_envs: Optional[int] = None, **kwargs: Any) -> Any:
    """Instantiate a single or batched pokax environment by ID."""
    from pokax.singles_63.env import Singles63Env, Singles63VecEnv

    if env_id == "champions_singles_regmd":
        cfg = kwargs.pop("ruleset_config", Singles63Env.CHAMPIONS_REG_MD)
    elif env_id == "champions_singles_regmd_ots":
        cfg = kwargs.pop("ruleset_config", Singles63Env.CHAMPIONS_REG_MD_OTS)
    else:
        raise ValueError(f"Unknown env_id {env_id!r}. Available: {available_envs()}")

    if num_envs is not None:
        return Singles63VecEnv(ruleset_config=cfg, num_envs=num_envs, **kwargs)
    return Singles63Env(ruleset_config=cfg, **kwargs)
