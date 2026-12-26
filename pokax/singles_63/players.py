"""Baseline actors for 6-choose-3 Singles (including SplitActor preview/battle separation)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from pokax.singles_63.action import BattleAction
from pokax.singles_63.constants import CANONICAL_60_MASK


class RandomPreviewActor:
    """Uniform random legal 6-choose-3 selector (optionally restricted to canonical 60)."""

    def __init__(self, *, canonical_60_only: bool = True):
        self.canonical_60_only = canonical_60_only

    def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
        mask = np.asarray(obs["preview_mask"], dtype=np.bool_)
        if self.canonical_60_only:
            c_mask = mask & CANONICAL_60_MASK
            if c_mask.any():
                mask = c_mask
        legal = np.flatnonzero(mask)
        return int(rng.choice(legal))


class RandomBattleActor:
    """Uniform random legal battle action selector."""

    def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
        mask = np.asarray(obs["battle_mask"], dtype=np.bool_)
        legal = np.flatnonzero(mask)
        return int(rng.choice(legal))


class MaxDamageBattleActor:
    """Analytical-physics baseline using `obs['move_physics']` (zero hidden info!).

    Prefers Mega Evolution when available, picks the move with highest expected KO probability
    and max damage fraction, and switches to the healthiest bench mon on force-switch.
    """

    def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
        mask = np.asarray(obs["battle_mask"], dtype=np.bool_)
        if not obs.get("needs_action", True):
            return int(BattleAction.NOOP)

        phys = np.asarray(obs["move_physics"], dtype=np.float32)  # (4, 12)
        best_action = -1
        best_score = -1e9

        for slot in range(4):
            # Prefer Mega + move when legal
            for act_id, mega_bonus in ((4 + slot, 0.15), (slot, 0.0)):
                if not mask[act_id]:
                    continue
                min_dmg = float(phys[slot, 2])
                max_dmg = float(phys[slot, 3])
                ko_prob = float(phys[slot, 4])
                acc = float(phys[slot, 5])
                score = (0.5 * (min_dmg + max_dmg) + 1.5 * ko_prob) * acc + mega_bonus
                if score > best_score:
                    best_score = score
                    best_action = act_id

        if best_action >= 0 and best_score > 0.0:
            return best_action

        # Fallback: highest-HP legal switch or any legal move/struggle
        mon_ent = np.asarray(obs["pokemon_entities"], dtype=np.float32)
        best_sw = -1
        best_hp = -1.0
        for mid in range(6):
            act_id = 8 + mid
            if mask[act_id]:
                hp = float(mon_ent[0, mid, 6])
                if hp > best_hp:
                    best_hp = hp
                    best_sw = act_id
        if best_sw >= 0 and (best_action < 0 or best_score <= 0.0):
            return best_sw

        legal = np.flatnonzero(mask)
        return int(rng.choice(legal))
