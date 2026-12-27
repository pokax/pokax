"""Double-buffered Rayon VecEngine rollout collector + Arena/Showdown-playable R-NaD Actors.

When `num_buffers=2` and `num_envs >= 2`, environments are split across two independent
Rayon `Singles63VecEnv` slots (`B0 = B // 2`, `B1 = B - B0`). At every rollout step `t`,
Rust Rayon stepping (GIL-released) on slot `0` runs concurrently on CPU worker threads
while JAX runs `@jax.jit` policy sampling on slot `1`, and vice versa — achieving true
CPU/accelerator overlap with zero stale-policy lag and zero extra rollout buffer memory.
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
    PreviewNetConfig,
    actor_step,
    init_carry,
    preview_forward,
)
from pokax.rl.rnad import RolloutBatch, sample_battle_step
from pokax.singles_63.constants import CANONICAL_60_INDICES, PREVIEW_ACTION_DIM
from pokax.singles_63.env import Singles63VecEnv
from pokax.singles_63.preview_game import solve_zero_sum_qre

_CANONICAL_TO_FULL_120 = np.asarray(CANONICAL_60_INDICES, dtype=np.int32)
_FULL_120_TO_CANONICAL = np.full(PREVIEW_ACTION_DIM, -1, dtype=np.int32)
for _c_i, _f_i in enumerate(_CANONICAL_TO_FULL_120):
    _FULL_120_TO_CANONICAL[int(_f_i)] = _c_i

_CTS_OBS_KEYS = (
    "global",
    "pokemon_entities",
    "pokemon_ids",
    "move_entities",
    "move_ids",
    "move_physics",
    "event_history",
    "battle_mask",
)
_PRIV_OBS_KEYS = (
    "global",
    "pokemon_entities",
    "pokemon_ids",
    "move_entities",
    "move_ids",
    "move_physics",
    "event_history",
)


class PreviewExperienceBuffer:
    """Bounded ring buffer collecting `(preview_obs, own_c60, opp_c60, win)` from live rollouts."""

    def __init__(self, capacity: int = 8192):
        self.capacity = int(capacity)
        self._items: List[Tuple[Dict[str, np.ndarray], int, int, float]] = []
        self._pos = 0

    def __len__(self) -> int:
        return len(self._items)

    def add(self, obs_p0: Dict[str, np.ndarray], c0: int, c1: int, win0: float) -> None:
        item = (obs_p0, int(c0), int(c1), float(win0))
        if len(self._items) < self.capacity:
            self._items.append(item)
        else:
            self._items[self._pos] = item
        self._pos = (self._pos + 1) % self.capacity

    def sample_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> Optional[Tuple[Dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        n = len(self._items)
        if n == 0:
            return None
        k = min(int(batch_size), n)
        idx = rng.choice(n, size=k, replace=False)
        obs_batch = {
            key: jnp.asarray(np.stack([self._items[i][0][key] for i in idx]))
            for key in ("pokemon_entities", "pokemon_ids", "move_entities", "move_ids")
        }
        c0 = jnp.asarray([self._items[i][1] for i in idx], dtype=jnp.int32)
        c1 = jnp.asarray([self._items[i][2] for i in idx], dtype=jnp.int32)
        y = jnp.asarray([self._items[i][3] for i in idx], dtype=jnp.float32)
        return obs_batch, c0, c1, y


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
        self.vec.observe_into(self.cur_cts, privileged=False)
        self.vec.observe_into(self.cur_priv, privileged=True)
        self.carry = init_carry((self.size, 2), net_cfg)
        self.pending_carry: Optional[jnp.ndarray] = None
        self.pending_preview: List[Optional[Tuple[Dict[str, np.ndarray], int, int]]] = [
            None for _ in range(self.size)
        ]

    def step_and_observe(self, actions_i64: np.ndarray) -> None:
        """GIL-released Rust Rayon step + dual CTS/privileged zero-copy observation."""
        self.vec.step_into(actions_i64, self.cur_cts, privileged=False)
        self.vec.observe_into(self.cur_priv, privileged=True)


class DoubleBufferedVecRunner:
    """Step-overlapped double-buffered Rayon `VecEngine` rollout collector for JAX R-NaD."""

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
        preview_cfg: Optional[PreviewNetConfig] = None,
        preview_buffer_size: int = 8192,
    ):
        self.num_envs = int(num_envs)
        self.horizon = int(horizon)
        self.net_cfg = net_cfg
        self.dex_tables = dex_tables
        self.preview_cfg = preview_cfg
        self.num_buffers = 2 if (int(num_buffers) >= 2 and self.num_envs >= 2) else 1
        self.rng = np.random.default_rng(seed)
        self.preview_buffer = PreviewExperienceBuffer(capacity=preview_buffer_size)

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

        # Pre-allocate ONE shared (T, B, ...) rollout staging arena (zero concat copy!)
        sample_cts = self._slots[0].cur_cts
        sample_priv = self._slots[0].cur_priv
        self._buf_cts = {
            k: np.empty(
                (self.horizon, self.num_envs, *sample_cts[k].shape[1:]), dtype=sample_cts[k].dtype
            )
            for k in _CTS_OBS_KEYS
        }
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
        self._buf_actions = np.empty((self.horizon, self.num_envs, 2), dtype=np.int32)
        self._buf_behav_lp = np.empty((self.horizon, self.num_envs, 2), dtype=np.float32)
        self._buf_rewards = np.empty((self.horizon, self.num_envs, 2), dtype=np.float32)
        self._buf_done = np.empty((self.horizon, self.num_envs), dtype=np.bool_)
        self._buf_phase = np.empty((self.horizon, self.num_envs), dtype=np.int32)
        self._buf_needs = np.empty((self.horizon, self.num_envs, 2), dtype=np.bool_)

        self._jit_sample = jax.jit(
            lambda params, carry, obs, key, eps, upd_mask: sample_battle_step(
                params,
                carry,
                obs,
                key,
                self.dex_tables,
                self.net_cfg,
                explore_eps=eps,
                update_carry_mask=upd_mask,
            )
        )
        self._jit_preview_logits = (
            jax.jit(
                lambda p_params, p_obs: preview_forward(
                    p_params, p_obs, self.dex_tables, self.preview_cfg
                )[1]
            )
            if self.preview_cfg is not None
            else None
        )

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)

    def _sample_preview_actions(
        self,
        slot: _EnvSlot,
        preview_params: Optional[Dict[str, Any]],
        key: jax.Array,
        b_indices: np.ndarray,
        explore_eps: float,
    ) -> np.ndarray:
        if preview_params is not None and self._jit_preview_logits is not None:
            sub_obs = {
                k: jnp.asarray(slot.cur_cts[k][b_indices])
                for k in ("pokemon_entities", "pokemon_ids", "move_entities", "move_ids")
            }
            logits_60 = self._jit_preview_logits(preview_params, sub_obs)
            probs = (1.0 - explore_eps) * jax.nn.softmax(logits_60, axis=-1) + explore_eps / 60.0
            c60 = np.asarray(
                jax.random.categorical(key, jnp.log(jnp.maximum(probs, 1e-12)), axis=-1),
                dtype=np.int32,
            )
        else:
            c60 = self.rng.integers(0, len(_CANONICAL_TO_FULL_120), size=(len(b_indices), 2))
        return _CANONICAL_TO_FULL_120[c60].astype(np.int64)

    def _finish_slot_step(self, slot: _EnvSlot, t: int) -> None:
        """Record rewards/done after `slot.step_and_observe` finishes and reset ended carries."""
        s, e = slot.start, slot.end
        rew = slot.cur_cts["rewards"]
        done = slot.cur_cts["terminated"]
        self._buf_rewards[t, s:e] = rew
        self._buf_done[t, s:e] = done
        assert slot.pending_carry is not None
        slot.carry = jnp.where(jnp.asarray(done)[:, None, None], 0.0, slot.pending_carry)
        slot.pending_carry = None

        if np.any(done):
            for local_i in np.flatnonzero(done):
                self.episodes_completed += 1
                pend = slot.pending_preview[local_i]
                if pend is not None:
                    p_obs, c0, c1 = pend
                    r0 = float(rew[local_i, 0])
                    win0 = 1.0 if r0 > 0.0 else (0.0 if r0 < 0.0 else 0.5)
                    self.preview_buffer.add(p_obs, c0, c1, win0)
                    slot.pending_preview[local_i] = None

    def _prepare_and_sample_slot(
        self,
        slot: _EnvSlot,
        t: int,
        actor_params: Dict[str, Any],
        preview_params: Optional[Dict[str, Any]],
        key: jax.Array,
        explore_eps: float,
    ) -> Tuple[np.ndarray, jax.Array]:
        s, e = slot.start, slot.end
        phase = slot.cur_cts["phase"]
        needs = slot.cur_cts["needs_action"]
        is_preview = phase == 0
        update_carry_mask = jnp.asarray((~is_preview)[:, None] & needs)

        for k in _CTS_OBS_KEYS:
            self._buf_cts[k][t, s:e] = slot.cur_cts[k]
        for k in _PRIV_OBS_KEYS:
            self._buf_priv[k][t, s:e] = slot.cur_priv[k]
        self._buf_phase[t, s:e] = phase
        self._buf_needs[t, s:e] = needs

        key, k_bat, k_prev = jax.random.split(key, 3)
        jax_obs_t = {k: jnp.asarray(slot.cur_cts[k]) for k in _CTS_OBS_KEYS}
        b_acts_j, b_lp_j, next_carry = self._jit_sample(
            actor_params,
            slot.carry,
            jax_obs_t,
            k_bat,
            jnp.asarray(explore_eps, dtype=jnp.float32),
            update_carry_mask,
        )
        acts_i64 = np.array(b_acts_j, dtype=np.int64, copy=True)
        lp_f32 = np.asarray(b_lp_j, dtype=np.float32)
        slot.pending_carry = next_carry

        if np.any(is_preview):
            b_indices = np.flatnonzero(is_preview)
            prev_acts = self._sample_preview_actions(
                slot, preview_params, k_prev, b_indices, explore_eps
            )
            for row_i, local_i in enumerate(b_indices):
                a0, a1 = int(prev_acts[row_i, 0]), int(prev_acts[row_i, 1])
                acts_i64[local_i, 0] = a0
                acts_i64[local_i, 1] = a1
                c0 = int(_FULL_120_TO_CANONICAL[a0])
                c1 = int(_FULL_120_TO_CANONICAL[a1])
                if c0 >= 0 and c1 >= 0:
                    slot.pending_preview[local_i] = (
                        {
                            k: slot.cur_cts[k][local_i, 0].copy()
                            for k in ("pokemon_entities", "pokemon_ids", "move_entities", "move_ids")
                        },
                        c0,
                        c1,
                    )

        self._buf_actions[t, s:e] = np.where(is_preview[:, None], 0, acts_i64).astype(np.int32)
        self._buf_behav_lp[t, s:e] = np.where(is_preview[:, None], 0.0, lp_f32).astype(np.float32)
        return acts_i64, key

    def collect_rollout(
        self,
        actor_params: Dict[str, Any],
        key: jax.Array,
        *,
        explore_eps: float = 0.05,
        preview_params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[RolloutBatch, jax.Array]:
        """Collect one `(T, B, 2)` on-policy rollout overlapping Rust stepping with JAX JIT."""
        if self._executor is None:
            slot = self._slots[0]
            for t in range(self.horizon):
                acts, key = self._prepare_and_sample_slot(
                    slot, t, actor_params, preview_params, key, explore_eps
                )
                slot.step_and_observe(acts)
                self._finish_slot_step(slot, t)
        else:
            pending: List[Optional[Tuple[Future[None], int]]] = [None, None]
            for t in range(self.horizon):
                for s_idx, slot in enumerate(self._slots):
                    # Wait for this slot's previous step (which ran while the other slot ran JAX!)
                    if pending[s_idx] is not None:
                        fut, prev_t = pending[s_idx]
                        fut.result()
                        self._finish_slot_step(slot, prev_t)
                        pending[s_idx] = None

                    acts, key = self._prepare_and_sample_slot(
                        slot, t, actor_params, preview_params, key, explore_eps
                    )
                    # Launch GIL-released Rust Rayon step immediately in background thread!
                    pending[s_idx] = (self._executor.submit(slot.step_and_observe, acts), t)

            # Drain the final in-flight steps for both slots
            for s_idx, slot in enumerate(self._slots):
                if pending[s_idx] is not None:
                    fut, prev_t = pending[s_idx]
                    fut.result()
                    self._finish_slot_step(slot, prev_t)

        for slot in self._slots:
            for k in _PRIV_OBS_KEYS:
                self._last_priv[k][slot.start : slot.end] = slot.cur_priv[k]

        batch = RolloutBatch(
            obs={k: jnp.asarray(v) for k, v in self._buf_cts.items()},
            priv_obs={k: jnp.asarray(v) for k, v in self._buf_priv.items()},
            last_priv_obs={k: jnp.asarray(v) for k, v in self._last_priv.items()},
            actions=jnp.asarray(self._buf_actions),
            behav_log_probs=jnp.asarray(self._buf_behav_lp),
            rewards=jnp.asarray(self._buf_rewards),
            done=jnp.asarray(self._buf_done),
            phase=jnp.asarray(self._buf_phase),
            needs_action=jnp.asarray(self._buf_needs),
        )
        return batch, key


# ---------------------------------------------------------------------------
# Playable Arena / Live Pokémon Showdown Actors
# ---------------------------------------------------------------------------


class RNaDBattleActor:
    """In-battle `Actor` powered by a trained R-NaD Entity-Transformer + GRU checkpoint.

    Compatible with `SplitActor`, `Arena`, and `ShowdownServerBot`. Supports `.reset()`,
    `.clone()` (sharing compiled JIT callable & immutable params with isolated carry), and
    `.snapshot_state()` / `.restore_state()` for rollback on rejected PS choices.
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
            else jax.jit(lambda p, h, ob: actor_step(p, h, ob, self.dex_tables, self.config))
        )

    def clone(self) -> "RNaDBattleActor":
        """Return an independent sibling with fresh GRU carry sharing immutable params & JIT fn."""
        return RNaDBattleActor(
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

    def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
        turn_est = int(round(float(obs["global"][0]) * 50.0))
        ev_count = int(np.sum(np.asarray(obs["event_history"])[:, 0] > 0.0))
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
        _, masked_logits, new_carry, _ = self._jit_step(self.actor_params, self.carry, jax_obs)
        self.carry = new_carry

        mask = np.asarray(obs["battle_mask"], dtype=np.bool_)
        legal = np.flatnonzero(mask)
        if len(legal) == 0:
            return 15  # BattleAction.NOOP
        logits = np.asarray(masked_logits, dtype=np.float64)[legal] / self.temperature
        if self.greedy or len(legal) == 1:
            return int(legal[int(np.argmax(logits))])
        shifted = logits - np.max(logits)
        probs = np.exp(shifted)
        probs /= probs.sum()
        return int(rng.choice(legal, p=probs))


class PreviewPolicyActor:
    """Canonical-60 Team Preview `Actor` sampling directly from `PreviewNet` policy logits.

    Matches training rollout sampling (used in Batch 0/1 eval to eliminate train/eval mismatch).
    """

    def __init__(
        self,
        preview_params: Dict[str, Any],
        dex_tables: DexStaticTables,
        config: PreviewNetConfig,
        *,
        greedy: bool = False,
        temperature: float = 1.0,
        _jit_logits: Any = None,
    ):
        self.preview_params = preview_params
        self.dex_tables = dex_tables
        self.config = config
        self.greedy = bool(greedy)
        self.temperature = float(max(temperature, 1e-4))
        self._jit_logits = (
            _jit_logits
            if _jit_logits is not None
            else jax.jit(
                lambda p, ob: preview_forward(p, ob, self.dex_tables, self.config)[1]
            )
        )

    def clone(self) -> "PreviewPolicyActor":
        return PreviewPolicyActor(
            self.preview_params,
            self.dex_tables,
            self.config,
            greedy=self.greedy,
            temperature=self.temperature,
            _jit_logits=self._jit_logits,
        )

    def reset(self) -> None:
        pass

    def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
        jax_obs = {
            k: jnp.asarray(obs[k])
            for k in ("pokemon_entities", "pokemon_ids", "move_entities", "move_ids")
        }
        logits = np.asarray(self._jit_logits(self.preview_params, jax_obs), dtype=np.float64)
        logits = logits / self.temperature
        if self.greedy:
            c_idx = int(np.argmax(logits))
        else:
            shifted = logits - np.max(logits)
            probs = np.exp(shifted)
            probs /= probs.sum()
            c_idx = int(rng.choice(len(probs), p=probs))
        return int(_CANONICAL_TO_FULL_120[c_idx])


class PreviewQREActor:
    """Standalone 6-choose-3 Team Preview `Actor` backed by 2-layer `PreviewNet` + QRE solver.

    Retained as an analysis tool (not used in default Batch 1 training/evaluation).
    """

    def __init__(
        self,
        preview_params: Dict[str, Any],
        dex_tables: DexStaticTables,
        config: PreviewNetConfig,
        *,
        temperature: float = 0.08,
        qre_iters: int = 150,
    ):
        self.preview_params = preview_params
        self.dex_tables = dex_tables
        self.config = config
        self.temperature = float(temperature)
        self.qre_iters = int(qre_iters)

        self._jit_payoff = jax.jit(
            lambda p, ob: preview_forward(p, ob, self.dex_tables, self.config)[0]
        )

    def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
        jax_obs = {
            k: jnp.asarray(obs[k])
            for k in ("pokemon_entities", "pokemon_ids", "move_entities", "move_ids")
        }
        U = np.asarray(self._jit_payoff(self.preview_params, jax_obs), dtype=np.float64)
        p_row, _, _ = solve_zero_sum_qre(U - 0.5, temperature=self.temperature, iters=self.qre_iters)
        c_idx = int(rng.choice(len(p_row), p=p_row / p_row.sum()))
        return int(_CANONICAL_TO_FULL_120[c_idx])


__all__ = [
    "DoubleBufferedVecRunner",
    "PreviewExperienceBuffer",
    "PreviewPolicyActor",
    "PreviewQREActor",
    "RNaDBattleActor",
]
