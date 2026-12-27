"""Double-buffered Rayon VecEngine rollout collector + Arena/Showdown-playable unified R-NaD Actor.

When `num_buffers=2` and `num_envs >= 2`, environments are split across two independent
Rayon `Singles63VecEnv` slots (`B0 = B // 2`, `B1 = B - B0`). At every rollout step `t`,
Rust Rayon stepping (GIL-released) on slot `0` runs concurrently on CPU worker threads
while JAX runs unified Team Preview + Battle sampling on slot `1`, and vice versa.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pokax.rl.dex_features import DexStaticTables
from pokax.rl.model import (
    BattleNetConfig,
    actor_step,
    init_carry,
)
from pokax.rl.rnad import RolloutBatch, sample_step
from pokax.rl.staging import assemble_frames, pack_frame, unpack_frame
from pokax.singles_63.constants import CANONICAL_60_INDICES, CANONICAL_PREVIEW_DIM
from pokax.singles_63.env import Singles63VecEnv

_CANONICAL_TO_FULL_120 = np.asarray(CANONICAL_60_INDICES, dtype=np.int32)

_CTS_OBS_KEYS = (
    "global",
    "pokemon_entities",
    "pokemon_ids",
    "move_entities",
    "move_ids",
    "move_physics",
    "event_ids",
    "event_feats",
    "battle_mask",
)
_PRIV_OBS_KEYS = (
    "global",
    "pokemon_entities",
    "pokemon_ids",
    "move_entities",
    "move_ids",
    "move_physics",
    "event_ids",
    "event_feats",
)


class _EnvSlot:
    """One Rayon `Singles63VecEnv` shard owning a contiguous slice `[start:end)` of batch `B`."""

    def __init__(
        self,
        team_pool: Sequence[str],
        *,
        start: int,
        end: int,
        seed: int,
        net_cfg: BattleNetConfig,
        ruleset_config: Any = None,
        dex: Any = None,
    ):
        self.start = int(start)
        self.end = int(end)
        self.size = self.end - self.start
        self.vec = Singles63VecEnv(
            team_pool,
            num_envs=self.size,
            ruleset_config=ruleset_config,
            seed=seed,
            auto_reset=True,
            reuse_buffers=False,
            dex=dex,
        )
        self.cur_cts = self.vec.alloc_obs_buffers()
        self.cur_priv = self.vec.alloc_obs_buffers()
        self.vec.observe_both_into(self.cur_cts, self.cur_priv)
        self.carry = init_carry((self.size, 2), net_cfg)
        self.frames: list[tuple[jax.Array, jax.Array, jax.Array]] = []
        self.pending_carry: Optional[jnp.ndarray] = None

    def step_and_observe(self, actions_i64: np.ndarray) -> None:
        """GIL-released fused Rust Rayon step + dual CTS/privileged zero-copy observation."""
        self.vec.step_and_observe_both_into(actions_i64, self.cur_cts, self.cur_priv)


class DoubleBufferedVecRunner:
    """Step-overlapped double-buffered Rayon `VecEngine` rollout collector for unified R-NaD."""

    def __init__(
        self,
        team_pool: Sequence[str],
        *,
        num_envs: int,
        horizon: int,
        net_cfg: BattleNetConfig,
        dex_tables: DexStaticTables,
        seed: int = 0,
        num_buffers: int = 2,
        ruleset_config: Any = None,
        dex: Any = None,
        rollout_staging: str = "host",
    ):
        if rollout_staging not in ("host", "device"):
            raise ValueError("rollout_staging must be host or device")
        self.rollout_staging = rollout_staging
        self.num_envs = int(num_envs)
        self.horizon = int(horizon)
        self.net_cfg = net_cfg
        self.dex_tables = dex_tables
        self.num_buffers = 2 if (int(num_buffers) >= 2 and self.num_envs >= 2) else 1

        if self.num_buffers == 2:
            mid = self.num_envs // 2
            ranges = [(0, mid), (mid, self.num_envs)]
        else:
            ranges = [(0, self.num_envs)]

        self._slots = [
            _EnvSlot(
                team_pool,
                start=s,
                end=e,
                seed=seed + i * 1_000_003,
                net_cfg=net_cfg,
                ruleset_config=ruleset_config,
                dex=dex,
            )
            for i, (s, e) in enumerate(ranges)
        ]
        self._executor = ThreadPoolExecutor(max_workers=1) if self.num_buffers > 1 else None
        self.episodes_completed = 0

        sample_cts = self._slots[0].cur_cts
        sample_priv = self._slots[0].cur_priv
        self._buf_priv = {
            k: np.empty(
                (self.horizon, self.num_envs, *sample_priv[k].shape[1:]), dtype=sample_priv[k].dtype
            )
            for k in _PRIV_OBS_KEYS
        }
        self._last_priv = {
            k: np.empty((self.num_envs, *sample_priv[k].shape[1:]), dtype=sample_priv[k].dtype)
            for k in _PRIV_OBS_KEYS
        }
        self._buf_rewards = np.empty((self.horizon, self.num_envs, 2), dtype=np.float32)
        self._buf_done = np.empty((self.horizon, self.num_envs), dtype=np.bool_)

        if rollout_staging == "device":
            self._jit_sample_frame = jax.jit(self._sample_frame)
            return

        self._buf_cts: Dict[str, np.ndarray] = {
            k: np.empty(
                (self.horizon, self.num_envs, *sample_cts[k].shape[1:]), dtype=sample_cts[k].dtype
            )
            for k in _CTS_OBS_KEYS
        }
        self._buf_cts["preview_mask_60"] = np.empty(
            (self.horizon, self.num_envs, 2, CANONICAL_PREVIEW_DIM), dtype=np.bool_
        )
        self._buf_actions = np.empty((self.horizon, self.num_envs, 2), dtype=np.int32)
        self._buf_behav_lp = np.empty((self.horizon, self.num_envs, 2), dtype=np.float32)
        self._buf_phase = np.empty((self.horizon, self.num_envs), dtype=np.int32)
        self._buf_needs = np.empty((self.horizon, self.num_envs, 2), dtype=np.bool_)

        self._jit_sample = jax.jit(
            lambda params, carry, obs, phase, needs, key, eps, prev_eps: sample_step(
                params,
                carry,
                obs,
                phase,
                needs,
                key,
                self.dex_tables,
                self.net_cfg,
                explore_eps=eps,
                preview_explore_eps=prev_eps,
            )
        )

    def _sample_frame(self, params, carry, frame, key, eps, preview_eps):
        obs, phase, needs, reset = unpack_frame(frame)
        # Defer reset to the next actor call, including across rollout boundaries.
        carry = jnp.where(reset[:, None, None], 0.0, carry)
        key, draw = jax.random.split(key)
        env, policy, lp, carry = sample_step(
            params, carry, obs, phase, needs, draw, self.dex_tables, self.net_cfg,
            explore_eps=eps, preview_explore_eps=preview_eps,
        )
        return env, policy, lp, carry, key

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)

    def _finish_slot_step(self, slot: _EnvSlot, t: int) -> None:
        """Record rewards/done after `slot.step_and_observe` finishes and reset ended carries."""
        s, e = slot.start, slot.end
        rew = slot.cur_cts["rewards"]
        done = slot.cur_cts["terminated"]
        self._buf_rewards[t, s:e] = rew
        self._buf_done[t, s:e] = done
        assert slot.pending_carry is not None
        if self.rollout_staging == "device":
            slot.carry = slot.pending_carry
        else:
            slot.carry = jnp.where(jnp.array(done)[:, None, None], 0.0, slot.pending_carry)
        slot.pending_carry = None
        if np.any(done):
            self.episodes_completed += int(np.sum(done))

    def _prepare_and_sample_slot(
        self,
        slot: _EnvSlot,
        t: int,
        actor_params: Dict[str, Any],
        key: jax.Array,
        explore_eps: float,
        preview_explore_eps: float,
    ) -> Tuple[np.ndarray, jax.Array]:
        s, e = slot.start, slot.end
        for k in _PRIV_OBS_KEYS:
            self._buf_priv[k][t, s:e] = slot.cur_priv[k]

        if self.rollout_staging == "device":
            frame = jax.device_put(pack_frame(slot.cur_cts))
            env, policy, lp, slot.pending_carry, key = self._jit_sample_frame(
                actor_params, slot.carry, frame, key, explore_eps, preview_explore_eps
            )
            slot.frames.append((frame, policy, lp))
            # Only the environment action needs to return to the Rust engine.
            return np.array(env, dtype=np.int64, copy=True), key

        phase = slot.cur_cts["phase"]
        needs = slot.cur_cts["needs_action"]
        pmask_60 = slot.cur_cts["preview_mask"][..., _CANONICAL_TO_FULL_120]

        for k in _CTS_OBS_KEYS:
            self._buf_cts[k][t, s:e] = slot.cur_cts[k]
        self._buf_cts["preview_mask_60"][t, s:e] = pmask_60
        self._buf_phase[t, s:e] = phase
        self._buf_needs[t, s:e] = needs

        key, k_step = jax.random.split(key, 2)
        jax_obs_t = {k: jnp.asarray(slot.cur_cts[k]) for k in _CTS_OBS_KEYS}
        jax_obs_t["preview_mask_60"] = jnp.asarray(pmask_60)

        env_acts_j, pol_acts_j, lp_j, next_carry = self._jit_sample(
            actor_params,
            slot.carry,
            jax_obs_t,
            jnp.asarray(phase, dtype=jnp.int32),
            jnp.asarray(needs, dtype=jnp.bool_),
            k_step,
            jnp.asarray(explore_eps, dtype=jnp.float32),
            jnp.asarray(preview_explore_eps, dtype=jnp.float32),
        )
        acts_i64 = np.array(env_acts_j, dtype=np.int64, copy=True)
        self._buf_actions[t, s:e] = np.asarray(pol_acts_j, dtype=np.int32)
        self._buf_behav_lp[t, s:e] = np.asarray(lp_j, dtype=np.float32)
        slot.pending_carry = next_carry
        return acts_i64, key

    def collect_rollout(
        self,
        actor_params: Dict[str, Any],
        key: jax.Array,
        *,
        explore_eps: float = 0.05,
        preview_explore_eps: float = 0.10,
    ) -> Tuple[RolloutBatch, jax.Array]:
        """Collect one `(T, B, 2)` on-policy rollout overlapping Rust stepping with JAX JIT."""
        if self._executor is None:
            slot = self._slots[0]
            for t in range(self.horizon):
                acts, key = self._prepare_and_sample_slot(
                    slot, t, actor_params, key, explore_eps, preview_explore_eps
                )
                slot.step_and_observe(acts)
                self._finish_slot_step(slot, t)
        else:
            pending: List[Optional[Tuple[Future[None], int]]] = [None, None]
            for t in range(self.horizon):
                for s_idx, slot in enumerate(self._slots):
                    if pending[s_idx] is not None:
                        fut, prev_t = pending[s_idx]
                        fut.result()
                        self._finish_slot_step(slot, prev_t)
                        pending[s_idx] = None

                    acts, key = self._prepare_and_sample_slot(
                        slot, t, actor_params, key, explore_eps, preview_explore_eps
                    )
                    pending[s_idx] = (self._executor.submit(slot.step_and_observe, acts), t)

            for s_idx, slot in enumerate(self._slots):
                if pending[s_idx] is not None:
                    fut, prev_t = pending[s_idx]
                    fut.result()
                    self._finish_slot_step(slot, prev_t)

        for slot in self._slots:
            for k in _PRIV_OBS_KEYS:
                self._last_priv[k][slot.start : slot.end] = slot.cur_priv[k]

        if self.rollout_staging == "device":
            obs, phase, needs, actions, lp = assemble_frames(tuple(tuple(slot.frames) for slot in self._slots))
            for slot in self._slots:
                slot.frames.clear()
        else:
            obs = {k: jnp.array(v) for k, v in self._buf_cts.items()}
            phase, needs = jnp.array(self._buf_phase), jnp.array(self._buf_needs)
            actions, lp = jnp.array(self._buf_actions), jnp.array(self._buf_behav_lp)

        # The host buffers are reused on the next call. Never alias a returned batch.
        batch = RolloutBatch(
            obs=obs,
            priv_obs={k: jnp.array(v) for k, v in self._buf_priv.items()},
            last_priv_obs={k: jnp.array(v) for k, v in self._last_priv.items()},
            actions=actions,
            behav_log_probs=lp,
            rewards=jnp.array(self._buf_rewards),
            done=jnp.array(self._buf_done),
            phase=phase,
            needs_action=needs,
        )
        return batch, key


# ---------------------------------------------------------------------------
# Playable Arena / Live Pokémon Showdown Unified R-NaD Actor
# ---------------------------------------------------------------------------


class RNaDActor:
    """Unified Team Preview (`60`) + In-Battle (`16`) `Actor` backed by a trained R-NaD checkpoint.

    Compatible with `Arena` and `ShowdownServerBot` directly (no `SplitActor` needed).
    Supports `.reset()`, `.clone()` (sharing immutable params & JIT fn with isolated carry), and
    `.snapshot_state()` / `.restore_state()` for rollback on rejected Showdown choices.
    """

    def __init__(
        self,
        actor_params: Dict[str, Any],
        dex_tables: DexStaticTables,
        config: BattleNetConfig,
        *,
        greedy: bool = False,
        temperature: float = 1.0,
        _jit_step: Any = None,
    ):
        self.actor_params = actor_params
        self.dex_tables = dex_tables
        self.config = config
        self.greedy = bool(greedy)
        self.temperature = float(max(temperature, 1e-4))
        self.carry = init_carry((), config)
        self._last_turn = -1
        self._last_ev_count = 0

        self._jit_step = (
            _jit_step
            if _jit_step is not None
            else jax.jit(
                lambda p, h, ob, upd: actor_step(
                    p, h, ob, self.dex_tables, self.config, update_carry_mask=upd
                )
            )
        )

    def clone(self) -> "RNaDActor":
        """Return an independent sibling with fresh GRU carry sharing immutable params & JIT fn."""
        return RNaDActor(
            self.actor_params,
            self.dex_tables,
            self.config,
            greedy=self.greedy,
            temperature=self.temperature,
            _jit_step=self._jit_step,
        )

    def reset(self) -> None:
        self.carry = init_carry((), self.config)
        self._last_turn = -1
        self._last_ev_count = 0

    def snapshot_state(self) -> Tuple[jnp.ndarray, int, int]:
        """Snapshot recurrent state so a rejected Showdown choice can roll back cleanly."""
        return (self.carry, self._last_turn, self._last_ev_count)

    def restore_state(self, state: Tuple[jnp.ndarray, int, int]) -> None:
        carry, last_turn, last_ev_count = state
        self.carry = carry
        self._last_turn = last_turn
        self._last_ev_count = last_ev_count

    def _select_from_logits(
        self, raw_logits: np.ndarray, legal: np.ndarray, rng: np.random.Generator
    ) -> int:
        logits = raw_logits[legal].astype(np.float64) / self.temperature
        if self.greedy or len(legal) == 1:
            return int(legal[int(np.argmax(logits))])
        shifted = logits - np.max(logits)
        probs = np.exp(shifted)
        probs /= probs.sum()
        return int(rng.choice(legal, p=probs))

    def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
        phase = int(obs.get("phase", 1))
        if phase == 0:
            self.carry = init_carry((), self.config)
            self._last_turn = -1
            self._last_ev_count = 0
            jax_obs = {k: jnp.asarray(obs[k]) for k in _CTS_OBS_KEYS}
            _, _, preview_raw, _, _ = self._jit_step(
                self.actor_params, self.carry, jax_obs, jnp.asarray(False)
            )
            pmask_60 = np.asarray(obs["preview_mask"], dtype=np.bool_)[_CANONICAL_TO_FULL_120]
            legal_c = np.flatnonzero(pmask_60)
            if len(legal_c) == 0:
                return int(_CANONICAL_TO_FULL_120[0])
            c_idx = self._select_from_logits(np.asarray(preview_raw), legal_c, rng)
            return int(_CANONICAL_TO_FULL_120[c_idx])

        turn_est = int(round(float(obs["global"][0]) * 50.0))
        ev_count = int(np.sum(np.asarray(obs["event_ids"])[:, 0] > 0))
        if turn_est < self._last_turn or (
            turn_est <= 1
            and self._last_turn >= 1
            and ev_count <= self._last_ev_count
            and self._last_ev_count > 0
        ):
            self.carry = init_carry((), self.config)
        self._last_turn = turn_est
        self._last_ev_count = ev_count

        jax_obs = {k: jnp.asarray(obs[k]) for k in _CTS_OBS_KEYS}
        _, battle_masked, _, new_carry, _ = self._jit_step(
            self.actor_params, self.carry, jax_obs, jnp.asarray(True)
        )
        self.carry = new_carry

        mask = np.asarray(obs["battle_mask"], dtype=np.bool_)
        legal = np.flatnonzero(mask)
        if len(legal) == 0:
            return 15  # BattleAction.NOOP
        return self._select_from_logits(np.asarray(battle_masked), legal, rng)


# Backwards-compatible alias for battle-only callers (RNaDActor handles both Preview & Battle).
RNaDBattleActor = RNaDActor

__all__ = [
    "DoubleBufferedVecRunner",
    "RNaDActor",
    "RNaDBattleActor",
]
