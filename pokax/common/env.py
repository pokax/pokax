"""Shared base Environment & VecEnv classes, modeled after `mahjax/common/env.py`."""

from __future__ import annotations

import json
from types import ModuleType
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pokax._core import BattleEngine, Dex, VecEngine
from pokax.common.config import RulesetConfig
from pokax.common.constants import NUM_PLAYERS, ObsFeatureMask, Phase, format_json_path
from pokax.core import Env, EnvId, StepResult, VecEnv

_DEX_CACHE: Dict[str, Dex] = {}


def load_dex(format_id: str, dex_path: Optional[str] = None) -> Dex:
    key = dex_path or format_id
    if key not in _DEX_CACHE:
        path = dex_path or str(format_json_path(format_id))
        _DEX_CACHE[key] = Dex.from_file(path)
    return _DEX_CACHE[key]


class PokeEnv(Env):
    """Shared single-battle environment base; format subpackages bind constants/observation/presets."""

    constants: ClassVar[ModuleType]
    observation: ClassVar[ModuleType]
    DEFAULT_CONFIG: ClassVar[RulesetConfig]

    def __init__(
        self,
        ruleset_config: Optional[RulesetConfig] = None,
        *,
        dex: Optional[Dex] = None,
        dex_path: Optional[str] = None,
    ):
        self.ruleset_config = self.DEFAULT_CONFIG if ruleset_config is None else ruleset_config
        self.dex = dex if dex is not None else load_dex(self.ruleset_config.format_id, dex_path)
        self._engine: Optional[BattleEngine] = None

    @property
    def engine(self) -> BattleEngine:
        if self._engine is None:
            raise RuntimeError("Environment not initialized. Call env.reset(p1_team, p2_team) first.")
        return self._engine

    def reset(
        self,
        p1_team: str,
        p2_team: str,
        *,
        seed: Optional[int] = None,
        sodium_seed: Optional[str] = None,
        record_log: bool = False,
        official: bool = False,
        match_ms: Optional[int] = None,
    ) -> StepResult:
        self._engine = BattleEngine(
            self.dex,
            self.ruleset_config.to_json(),
            p1_team,
            p2_team,
            seed=seed,
            sodium_seed=sodium_seed,
            record_log=record_log,
            official=official,
            match_ms=match_ms,
        )
        return self._current_result(rewards=(0.0, 0.0))

    def step(self, actions: Tuple[int, int]) -> StepResult:
        eng = self.engine
        was_term = eng.terminated
        eng.step_indices(int(actions[0]), int(actions[1]))
        return self._after_action(was_term)

    @property
    def clock(self) -> Optional[Dict[str, Any]]:
        return json.loads(self.engine.clock_json())

    def submit_choice(self, side: int, action: int) -> StepResult:
        self.engine.submit_choice(side, int(action))
        return self._after_action(False)

    def cancel_choice(self, side: int) -> StepResult:
        self.engine.cancel_choice(side)
        return self._current_result((0.0, 0.0))

    def advance_time(self, elapsed_ms: int) -> StepResult:
        was_term = self.engine.terminated
        self.engine.advance_time(elapsed_ms)
        return self._after_action(was_term)

    def set_connected(self, side: int, connected: bool) -> None:
        self.engine.set_connected(side, connected)

    def forfeit(self, side: int) -> StepResult:
        self.engine.forfeit(side)
        return self._after_action(False)

    def step_pkai(self, actions: Tuple[Dict[str, Any], Dict[str, Any]]) -> StepResult:
        """Step using canonical PkAIAction dicts instead of quantized integer IDs."""
        eng = self.engine
        was_term = eng.terminated
        eng.step_pkai_json(json.dumps(actions[0]), json.dumps(actions[1]))
        return self._after_action(was_term)

    def _after_action(self, was_term: bool) -> StepResult:
        eng = self.engine
        if not was_term and eng.terminated:
            if eng.winner == 0:
                rewards = (1.0, -1.0)
            elif eng.winner == 1:
                rewards = (-1.0, 1.0)
            else:
                rewards = (0.0, 0.0)
        else:
            rewards = (0.0, 0.0)
        return self._current_result(rewards=rewards)

    def _current_result(self, rewards: Tuple[float, float]) -> StepResult:
        eng = self.engine
        return StepResult(
            phase=eng.phase,
            turn=eng.turn,
            needs_action=(eng.needs_action(0), eng.needs_action(1)),
            rewards=rewards,
            terminated=eng.terminated,
            winner=eng.winner,
        )

    def observe(
        self,
        side: int,
        *,
        as_jax: bool = False,
        mask: int = ObsFeatureMask.ALL,
    ) -> Dict[str, Any]:
        raw = self.engine.observe_raw(side, int(mask))
        return self.observation.decode_single_obs(raw, as_jax=as_jax)

    def upper_layer_snapshot(
        self,
        side: int,
        *,
        mask: int = ObsFeatureMask.ALL,
    ) -> Dict[str, Any]:
        """Structured, mask-gated semantic view of all legally available upper-layer channels."""
        return json.loads(self.engine.upper_layer_snapshot_json(side, int(mask)))

    def observe_privileged(self, side: int, *, as_jax: bool = False) -> Dict[str, Any]:
        """Full omniscient view for centralized critics / BeliefNet supervision ONLY."""
        raw = self.engine.observe_privileged_raw(side)
        return self.observation.decode_single_obs(raw, as_jax=as_jax)

    def drain_pkai_events(self, viewer_idx: int = 0) -> List[Dict[str, Any]]:
        """Drain incremental viewer-isolated PkAI events since the previous drain."""
        return [json.loads(s) for s in self.engine.drain_pkai_json(viewer_idx)]

    def full_pkai_log(self) -> List[Dict[str, Any]]:
        """Return full omniscient PkAI replay log (requires `record_log=True` in `reset`)."""
        return [json.loads(s) for s in self.engine.full_pkai_log_json()]

    def state_projection(self) -> Dict[str, Any]:
        """Canonical internal state projection for Showdown differential checks."""
        return json.loads(self.engine.state_projection_json())

    def support_report(self) -> Dict[str, Any]:
        """Honest format support report from Rust Dex (never hides unsupported mechanics)."""
        return json.loads(self.dex.support_report_json())

    @property
    def id(self) -> EnvId:
        return "champions_singles_regmd_ots" if self.ruleset_config.open_team_sheets else "champions_singles_regmd"

    @property
    def num_players(self) -> int:
        return NUM_PLAYERS

    @property
    def num_preview_actions(self) -> int:
        return int(self.constants.PREVIEW_ACTION_DIM)

    @property
    def num_battle_actions(self) -> int:
        return int(self.constants.BATTLE_ACTION_DIM)

    @property
    def observation_shape(self) -> Dict[str, Tuple[int, ...]]:
        return self.observation.observation_shape()

    @property
    def phase(self) -> Phase:
        return Phase(self.engine.phase)


class PokeVecEnv(VecEnv):
    """Rayon-parallel batched environment returning static-shape arrays for JAX training."""

    constants: ClassVar[ModuleType]
    observation: ClassVar[ModuleType]
    DEFAULT_CONFIG: ClassVar[RulesetConfig]

    def __init__(
        self,
        team_pool: Sequence[str],
        num_envs: int,
        *,
        ruleset_config: Optional[RulesetConfig] = None,
        seed: int = 0,
        auto_reset: bool = True,
        reuse_buffers: bool = False,
        dex: Optional[Dex] = None,
        dex_path: Optional[str] = None,
    ):
        self.ruleset_config = self.DEFAULT_CONFIG if ruleset_config is None else ruleset_config
        self.dex = dex if dex is not None else load_dex(self.ruleset_config.format_id, dex_path)
        self.reuse_buffers = bool(reuse_buffers)
        self._vec = VecEngine(
            self.dex,
            self.ruleset_config.to_json(),
            list(team_pool),
            int(num_envs),
            int(seed),
            bool(auto_reset),
        )
        self._obs_bufs: Optional[Dict[str, np.ndarray]] = None

    @property
    def num_envs(self) -> int:
        return int(self._vec.num_envs)

    def simulate_random(self, games: int, *, seed: int = 0, first_game_id: int = 0) -> Dict[str, int]:
        """Run complete games with uniform legal actions, leaving live environments unchanged.

        Samples teams from this environment's pool. The independent seed and game ID
        determine each game. Returns aggregate wins, draws, turns and environment steps.
        """
        return self._vec.simulate_random(games, seed, first_game_id)

    def alloc_obs_buffers(self) -> Dict[str, np.ndarray]:
        """Allocate a reusable dict of contiguous NumPy buffers for `observe_into`/`step_into`."""
        return self.observation.alloc_batch_obs_buffers(self.num_envs)

    def _get_reusable_buffers(self) -> Dict[str, np.ndarray]:
        if self._obs_bufs is None:
            self._obs_bufs = self.alloc_obs_buffers()
        return self._obs_bufs

    def _step_actions(self, actions: np.ndarray) -> None:
        arr = np.ascontiguousarray(actions, dtype=np.int64)
        if arr.shape != (self.num_envs, 2):
            raise ValueError(f"Expected actions shape ({self.num_envs}, 2), got {arr.shape}")
        self._vec.step_array(arr)

    def observe_into(self, out: Dict[str, np.ndarray], *, privileged: bool = False) -> Dict[str, np.ndarray]:
        """Write batched observations directly into caller-owned NumPy buffers (zero copy/alloc)."""
        self._vec.observe_batch_into(out, privileged=privileged)
        return out

    def observe_both_into(
        self, cts_out: Dict[str, np.ndarray], priv_out: Dict[str, np.ndarray]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Write BOTH CTS and privileged batched observations in a single Rayon pass."""
        self._vec.observe_both_into(cts_out, priv_out)
        return cts_out, priv_out

    def step_into(
        self,
        actions: np.ndarray,
        out: Dict[str, np.ndarray],
        *,
        privileged: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Step all `B` battles in parallel and write next observations directly into `out`."""
        self._step_actions(actions)
        self._vec.observe_batch_into(out, privileged=privileged)
        return out

    def step_and_observe_both_into(
        self,
        actions: np.ndarray,
        cts_out: Dict[str, np.ndarray],
        priv_out: Dict[str, np.ndarray],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Fused single-pass step + auto-reset + dual CTS/privileged observation encode."""
        arr = np.ascontiguousarray(actions, dtype=np.int64)
        if arr.shape != (self.num_envs, 2):
            raise ValueError(f"Expected actions shape ({self.num_envs}, 2), got {arr.shape}")
        self._vec.step_and_observe_both_into(arr, cts_out, priv_out)
        return cts_out, priv_out

    def step(
        self,
        actions: np.ndarray,
        *,
        privileged: bool = False,
        as_jax: bool = False,
    ) -> Dict[str, Any]:
        self._step_actions(actions)
        return self.observe(privileged=privileged, as_jax=as_jax)

    def observe(self, *, privileged: bool = False, as_jax: bool = False) -> Dict[str, Any]:
        if as_jax:
            # Safe to reuse internal staging buffers: `jnp.asarray` copies into immutable XLA buffers.
            bufs = self._get_reusable_buffers()
            self._vec.observe_batch_into(bufs, privileged=privileged)
            return self.observation.to_jax_obs(bufs)
        if self.reuse_buffers:
            bufs = self._get_reusable_buffers()
            self._vec.observe_batch_into(bufs, privileged=privileged)
            return bufs
        out = self.alloc_obs_buffers()
        self._vec.observe_batch_into(out, privileged=privileged)
        return out
