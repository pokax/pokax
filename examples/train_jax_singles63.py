#!/usr/bin/env python3
"""Colab GPU + JAX starter training script for pokax (6-choose-3 Singles, Reg M-D).

Demonstrates the complete end-to-end RL + Team Preview + Offline Imitation pipeline
with pure JAX (`jax`, `jax.numpy` — zero Flax/Optax dependencies required):

1. **Rayon VecEnv -> `@jax.jit` Battle Policy/Value Network**:
   - Feeds zero-copy fixed-shape NumPy batches from `pokax.make("champions_singles_regmd", num_envs=...)`
     into an entity-centric JAX policy/value network with masked action logits (`battle_mask`).
   - Performs batched REINFORCE / Advantage Actor-Critic + entropy regularization updates with Adam.
2. **Standalone Thin 2-Layer Team Preview Payoff-Matrix Network + Zero-Sum QRE Solver**:
   - Encodes both 6-Pokémon teams (`pokemon_entities (2, 6, 36)`), forms all 60 canonical
     (lead, unordered bench pair) lineup embeddings, and predicts the `60x60` pairwise win-rate
     payoff matrix `U`.
   - At inference, solves `solve_zero_sum_qre(U)` in `<1 ms` for an unexploitable mixed
     6-choose-3 selection strategy, plugged into `SplitActor(preview_actor, battle_actor)`.
3. **Offline Behavioral Cloning via Native Rust Rayon `ReplayLoader`**:
   - Records `.pkai.jsonl.zst` episodes via `Arena`, loads them in parallel in Rust with
     `ReplayLoader`, and runs a `@jax.jit` supervised cross-entropy BC update.

Usage:
    # Fast local CPU smoke test (~3s)
    python examples/train_jax_singles63.py --steps 5 --num-envs 8 --bc-games 2 --eval-games 2

    # Colab GPU / multi-core training run
    python examples/train_jax_singles63.py --steps 200 --num-envs 128 --bc-games 16 --eval-games 10
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

import pokax
from pokax.arena import Arena, SplitActor
from pokax.pkai import ReplayLoader
from pokax.singles_63 import solve_zero_sum_qre
from pokax.singles_63.constants import (
    BATTLE_ACTION_DIM,
    CANONICAL_60_INDICES,
    GLOBAL_DIM,
    MON_FEAT_DIM,
    MOVE_PHYSICS_DIM,
    PREVIEW_ACTION_DIM,
    PREVIEW_ORDERS,
)
from pokax.singles_63.observation import decode_single_obs
from pokax.singles_63.players import MaxDamageBattleActor, RandomBattleActor, RandomPreviewActor

# ---------------------------------------------------------------------------
# Sample Reg M-D Legal Team Pool (Champions 66-SP, Lv.50, Item/Species Clause)
# ---------------------------------------------------------------------------

TEAM_POOL: List[str] = [
    """
Charizard @ Charizardite Y
Ability: Blaze
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Flamethrower
- Air Slash
- Solar Beam
- Protect

Garchomp @ Focus Sash
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Rock Slide
- Swords Dance

Incineroad_placeholder
""".replace(
        "Incineroad_placeholder",
        """Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 32 HP / 2 Atk / 32 Def
Impish Nature
- Flare Blitz
- Knock Off
- Fake Out
- Parting Shot

Gholdengo @ Choice Specs
Ability: Good as Gold
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Make It Rain
- Shadow Ball
- Thunderbolt
- Trick

Dragonite @ Heavy-Duty Boots
Ability: Multiscale
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Extreme Speed
- Earthquake
- Fire Punch
- Dragon Dance

Rotom-Wash @ Leftovers
Ability: Levitate
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Bold Nature
- Hydro Pump
- Volt Switch
- Will-O-Wisp
- Protect
""",
    ).strip(),
    """
Kangaskhan @ Kangaskhanite
Ability: Scrappy
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Fake Out
- Body Slam
- Crunch
- Earthquake

Pelipper @ Damp Rock
Ability: Drizzle
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Bold Nature
- Hurricane
- Weather Ball
- U-turn
- Roost

Basculegion @ Choice Band
Ability: Swift Swim
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Wave Crash
- Last Respects
- Aqua Jet
- Flip Turn

Heatran @ Air Balloon
Ability: Flash Fire
Level: 50
EVs: 32 HP / 32 SpA / 2 Spe
Modest Nature
- Heat Wave
- Earth Power
- Flash Cannon
- Protect

Rillaboom @ Assault Vest
Ability: Grassy Surge
Level: 50
EVs: 32 HP / 32 Atk / 2 SpD
Adamant Nature
- Grassy Glide
- Wood Hammer
- Knock Off
- U-turn

Sneasler @ Focus Sash
Ability: Unburden
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Close Combat
- Dire Claw
- Fake Out
- Swords Dance
""".strip(),
]

# Precomputed (60, 3) index table mapping canonical preview id 0..59 -> (lead, bench1, bench2)
_CANONICAL_TO_FULL_120 = np.asarray(CANONICAL_60_INDICES, dtype=np.int32)  # (60,)
_CANONICAL_ORDERS_JNP = jnp.asarray(
    [PREVIEW_ORDERS[int(i)] for i in _CANONICAL_TO_FULL_120], dtype=jnp.int32
)  # (60, 3)
_FULL_120_TO_CANONICAL = np.full(PREVIEW_ACTION_DIM, -1, dtype=np.int32)
for _c_idx, _f_idx in enumerate(_CANONICAL_TO_FULL_120):
    _FULL_120_TO_CANONICAL[int(_f_idx)] = _c_idx


# ---------------------------------------------------------------------------
# Pure-JAX Adam Optimizer (zero external dependencies)
# ---------------------------------------------------------------------------


def adam_init(params: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], jnp.ndarray]:
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    return m, v, jnp.asarray(0, dtype=jnp.int32)


def adam_update(
    params: Dict[str, Any],
    grads: Dict[str, Any],
    opt_state: Tuple[Dict[str, Any], Dict[str, Any], jnp.ndarray],
    lr: float = 3e-4,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> Tuple[Dict[str, Any], Tuple[Dict[str, Any], Dict[str, Any], jnp.ndarray]]:
    m, v, step = opt_state
    step = step + 1
    m = jax.tree_util.tree_map(lambda m_, g: b1 * m_ + (1.0 - b1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda v_, g: b2 * v_ + (1.0 - b2) * (g * g), v, grads)
    bc1 = 1.0 - b1**step
    bc2 = 1.0 - b2**step
    new_params = jax.tree_util.tree_map(
        lambda p, m_, v_: p - lr * (m_ / bc1) / (jnp.sqrt(v_ / bc2) + eps),
        params,
        m,
        v,
    )
    return new_params, (m, v, step)


def _glorot(key: jax.Array, fan_in: int, fan_out: int) -> jnp.ndarray:
    limit = jnp.sqrt(6.0 / (fan_in + fan_out))
    return jax.random.uniform(key, (fan_in, fan_out), minval=-limit, maxval=limit)


# ---------------------------------------------------------------------------
# 1. Entity-Centric Battle Policy / Value Network (Pure JAX)
# ---------------------------------------------------------------------------


def init_battle_net(key: jax.Array, hidden: int = 128) -> Dict[str, jnp.ndarray]:
    keys = jax.random.split(key, 8)
    mon_d = 48
    # Flat trunk input: global (44) + own_pooled (48) + opp_pooled (48) + move_physics (4*12=48)
    trunk_in = GLOBAL_DIM + 2 * mon_d + 4 * MOVE_PHYSICS_DIM
    return {
        "mon_w": _glorot(keys[0], MON_FEAT_DIM, mon_d),
        "mon_b": jnp.zeros((mon_d,)),
        "fc1_w": _glorot(keys[1], trunk_in, hidden),
        "fc1_b": jnp.zeros((hidden,)),
        "fc2_w": _glorot(keys[2], hidden, hidden),
        "fc2_b": jnp.zeros((hidden,)),
        "pi_w": _glorot(keys[3], hidden, BATTLE_ACTION_DIM),
        "pi_b": jnp.zeros((BATTLE_ACTION_DIM,)),
        "v_w": _glorot(keys[4], hidden, 1),
        "v_b": jnp.zeros((1,)),
    }


def battle_net_forward(
    params: Dict[str, jnp.ndarray],
    global_feat: jnp.ndarray,
    mon_entities: jnp.ndarray,
    move_physics: jnp.ndarray,
    battle_mask: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Forward pass over arbitrary leading batch shape `(...,)`.

    Inputs:
        global_feat:  `(..., 44)`
        mon_entities: `(..., 2, 6, 36)`
        move_physics: `(..., 4, 12)`
        battle_mask:  `(..., 16)` bool
    Returns:
        masked_logits: `(..., 16)`
        value:         `(...,)` in `[-1, 1]`
    """
    mon_emb = jax.nn.gelu(mon_entities @ params["mon_w"] + params["mon_b"])  # (..., 2, 6, 48)
    own_pool = jnp.mean(mon_emb[..., 0, :, :], axis=-2)  # (..., 48)
    opp_pool = jnp.mean(mon_emb[..., 1, :, :], axis=-2)  # (..., 48)
    phys_flat = move_physics.reshape(*move_physics.shape[:-2], 4 * MOVE_PHYSICS_DIM)
    x = jnp.concatenate([global_feat, own_pool, opp_pool, phys_flat], axis=-1)
    h = jax.nn.gelu(x @ params["fc1_w"] + params["fc1_b"])
    h = jax.nn.gelu(h @ params["fc2_w"] + params["fc2_b"])
    raw_logits = h @ params["pi_w"] + params["pi_b"]
    masked_logits = jnp.where(battle_mask, raw_logits, -1e9)
    value = jnp.tanh((h @ params["v_w"] + params["v_b"])[..., 0])
    return masked_logits, value


@jax.jit
def battle_sample_actions(
    params: Dict[str, jnp.ndarray],
    key: jax.Array,
    global_feat: jnp.ndarray,
    mon_entities: jnp.ndarray,
    move_physics: jnp.ndarray,
    battle_mask: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    logits, value = battle_net_forward(params, global_feat, mon_entities, move_physics, battle_mask)
    actions = jax.random.categorical(key, logits, axis=-1).astype(jnp.int32)
    return actions, value


@jax.jit
def battle_rl_step(
    params: Dict[str, jnp.ndarray],
    opt_state: Any,
    global_feat: jnp.ndarray,
    mon_entities: jnp.ndarray,
    move_physics: jnp.ndarray,
    battle_mask: jnp.ndarray,
    actions: jnp.ndarray,
    returns: jnp.ndarray,
    active_mask: jnp.ndarray,
) -> Tuple[Dict[str, jnp.ndarray], Any, jnp.ndarray]:
    """One masked Advantage Actor-Critic + entropy update step."""

    def loss_fn(p: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        logits, values = battle_net_forward(p, global_feat, mon_entities, move_physics, battle_mask)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        probs = jnp.exp(log_probs)
        chosen_lp = jnp.take_along_axis(log_probs, actions[..., None], axis=-1)[..., 0]
        adv = jax.lax.stop_gradient(returns - values)
        pg_loss = -(chosen_lp * adv)
        v_loss = 0.5 * (returns - values) ** 2
        entropy = -jnp.sum(jnp.where(battle_mask, probs * log_probs, 0.0), axis=-1)
        denom = jnp.maximum(jnp.sum(active_mask), 1.0)
        return jnp.sum(active_mask * (pg_loss + 0.5 * v_loss - 0.01 * entropy)) / denom

    loss, grads = jax.value_and_grad(loss_fn)(params)
    new_params, new_opt = adam_update(params, grads, opt_state, lr=3e-4)
    return new_params, new_opt, loss


@jax.jit
def battle_bc_step(
    params: Dict[str, jnp.ndarray],
    opt_state: Any,
    global_feat: jnp.ndarray,
    mon_entities: jnp.ndarray,
    move_physics: jnp.ndarray,
    battle_mask: jnp.ndarray,
    expert_actions: jnp.ndarray,
) -> Tuple[Dict[str, jnp.ndarray], Any, jnp.ndarray]:
    """One supervised Behavioral Cloning step over Rust `ReplayLoader` trajectories."""

    def loss_fn(p: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        logits, _ = battle_net_forward(p, global_feat, mon_entities, move_physics, battle_mask)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        chosen_lp = jnp.take_along_axis(log_probs, expert_actions[..., None], axis=-1)[..., 0]
        return -jnp.mean(chosen_lp)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    new_params, new_opt = adam_update(params, grads, opt_state, lr=1e-3)
    return new_params, new_opt, loss


# ---------------------------------------------------------------------------
# 2. Thin 2-Layer Team Preview Payoff-Matrix Network (60x60) + QRE Solver
# ---------------------------------------------------------------------------


def init_preview_payoff_net(key: jax.Array, dim: int = 32) -> Dict[str, jnp.ndarray]:
    """Ultra-lightweight 2-layer neural predictor for the 60x60 6-choose-3 payoff matrix `U`."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return {
        "enc_w": _glorot(k1, MON_FEAT_DIM, dim),
        "enc_b": jnp.zeros((dim,)),
        # Lead embedding + mean(bench pair) + opp team context -> lineup embedding
        "lineup_w": _glorot(k2, 3 * dim, dim),
        "lineup_b": jnp.zeros((dim,)),
        # Bilinear payoff interaction head M[i, j] = sigmoid(e_own[i]^T W e_opp[j])
        "bilin_w": _glorot(k3, dim, dim),
        "bias": jnp.zeros((1,)),
        "opp_ctx_w": _glorot(k4, dim, dim),
    }


@jax.jit
def preview_payoff_matrix(
    params: Dict[str, jnp.ndarray],
    mon_entities: jnp.ndarray,
) -> jnp.ndarray:
    """Predict the `60x60` win-probability payoff matrix `U` in `[0, 1]` for a single preview obs.

    `mon_entities`: shape `(2, 6, 36)` (side 0 = own 6 mons, side 1 = opp 6 mons).
    """
    # Layer 1: shared Pokémon encoder (2, 6, D)
    emb = jax.nn.gelu(mon_entities @ params["enc_w"] + params["enc_b"])
    own_emb, opp_emb = emb[0], emb[1]  # each (6, D)

    own_ctx = jnp.mean(own_emb, axis=0) @ params["opp_ctx_w"]  # (D,)
    opp_ctx = jnp.mean(opp_emb, axis=0) @ params["opp_ctx_w"]  # (D,)

    def _encode_60(team_emb: jnp.ndarray, foe_ctx: jnp.ndarray) -> jnp.ndarray:
        leads = team_emb[_CANONICAL_ORDERS_JNP[:, 0]]  # (60, D)
        bench = 0.5 * (
            team_emb[_CANONICAL_ORDERS_JNP[:, 1]] + team_emb[_CANONICAL_ORDERS_JNP[:, 2]]
        )  # (60, D)
        ctx = jnp.broadcast_to(foe_ctx[None, :], leads.shape)
        x = jnp.concatenate([leads, bench, ctx], axis=-1)  # (60, 3D)
        return jax.nn.gelu(x @ params["lineup_w"] + params["lineup_b"])  # (60, D)

    # Layer 2: 60 canonical lineup embeddings for own & opp -> 60x60 win-rate matrix
    e_own = _encode_60(own_emb, opp_ctx)  # (60, D)
    e_opp = _encode_60(opp_emb, own_ctx)  # (60, D)
    logits = (e_own @ params["bilin_w"]) @ e_opp.T + params["bias"]  # (60, 60)
    return jax.nn.sigmoid(logits)


@jax.jit
def preview_net_step(
    params: Dict[str, jnp.ndarray],
    opt_state: Any,
    mon_entities_batch: jnp.ndarray,
    own_pick_c60: jnp.ndarray,
    opp_pick_c60: jnp.ndarray,
    outcomes: jnp.ndarray,
) -> Tuple[Dict[str, jnp.ndarray], Any, jnp.ndarray]:
    """Train the 60x60 Team Preview payoff network via BCE on observed `(pick0, pick1, win)` tuples."""

    def loss_fn(p: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        def single_bce(mons: jnp.ndarray, i: jnp.ndarray, j: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
            U = preview_payoff_matrix(p, mons)
            pred = jnp.clip(U[i, j], 1e-6, 1.0 - 1e-6)
            return -(y * jnp.log(pred) + (1.0 - y) * jnp.log(1.0 - pred))

        losses = jax.vmap(single_bce)(mon_entities_batch, own_pick_c60, opp_pick_c60, outcomes)
        return jnp.mean(losses)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    new_params, new_opt = adam_update(params, grads, opt_state, lr=1e-3)
    return new_params, new_opt, loss


class JaxQREPreviewActor:
    """Standalone neural 6-choose-3 Team Preview actor backed by 60x60 QRE equilibrium solving."""

    def __init__(self, params: Dict[str, jnp.ndarray], *, temperature: float = 0.08):
        self.params = params
        self.temperature = temperature

    def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
        mons = jnp.asarray(obs["pokemon_entities"], dtype=jnp.float32)
        U = np.asarray(preview_payoff_matrix(self.params, mons), dtype=np.float64)
        p_row, _, _ = solve_zero_sum_qre(U - 0.5, temperature=self.temperature, iters=150)
        c_idx = int(rng.choice(len(p_row), p=p_row / p_row.sum()))
        return int(_CANONICAL_TO_FULL_120[c_idx])


class JaxBattleActor:
    """In-battle actor backed by `@jax.jit` `battle_net_forward`."""

    def __init__(self, params: Dict[str, jnp.ndarray], *, greedy: bool = False):
        self.params = params
        self.greedy = greedy

    def __call__(self, obs: Dict[str, Any], rng: np.random.Generator) -> int:
        logits, _ = battle_net_forward(
            self.params,
            jnp.asarray(obs["global"], dtype=jnp.float32),
            jnp.asarray(obs["pokemon_entities"], dtype=jnp.float32),
            jnp.asarray(obs["move_physics"], dtype=jnp.float32),
            jnp.asarray(obs["battle_mask"], dtype=jnp.bool_),
        )
        logits_np = np.asarray(logits, dtype=np.float64)
        if self.greedy:
            return int(np.argmax(logits_np))
        shifted = logits_np - np.max(logits_np)
        probs = np.exp(shifted)
        probs /= probs.sum()
        return int(rng.choice(len(probs), p=probs))


# ---------------------------------------------------------------------------
# Main End-to-End Training & Evaluation Driver
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU + JAX starter for pokax Singles 63")
    parser.add_argument("--steps", type=int, default=10, help="Number of batched RL update steps")
    parser.add_argument("--rollout-len", type=int, default=16, help="Env steps per RL update")
    parser.add_argument("--num-envs", type=int, default=16, help="Rayon VecEnv batch size")
    parser.add_argument("--bc-games", type=int, default=4, help="Offline ReplayLoader BC games")
    parser.add_argument("--eval-games", type=int, default=4, help="Arena duplicate eval games")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print(f"[JAX] Devices: {jax.devices()} (backend={jax.default_backend()})")
    vec = pokax.make("champions_singles_regmd", num_envs=args.num_envs, team_pool=TEAM_POOL, seed=args.seed)
    env = pokax.make("champions_singles_regmd")
    rep = env.support_report()
    print(
        f"[pokax] Format={rep['format_id']} | Moves={rep['supported_moves']}/{rep['total_moves']} "
        f"| Items={rep['supported_items']}/{rep['total_items']} "
        f"| Abilities={rep['supported_abilities']}/{rep['total_abilities']}"
    )

    key = jax.random.PRNGKey(args.seed)
    key, k_b, k_p = jax.random.split(key, 3)
    battle_params = init_battle_net(k_b, hidden=128)
    battle_opt = adam_init(battle_params)
    preview_params = init_preview_payoff_net(k_p, dim=32)
    preview_opt = adam_init(preview_params)

    # ---- Stage 1: Offline Behavioral Cloning via Rust Rayon ReplayLoader ----
    if args.bc_games > 0:
        arena = Arena(env)
        teacher = SplitActor(RandomPreviewActor(canonical_60_only=True), MaxDamageBattleActor())
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = []
            winners: List[int | None] = []
            preview_samples: List[Tuple[np.ndarray, int, int, float]] = []
            for g in range(args.bc_games):
                p = Path(tmpdir) / f"ep_{g}.pkai.jsonl.zst"
                res = arena.play_match(
                    (teacher, teacher), (TEAM_POOL[0], TEAM_POOL[1]), seed=1000 + g, record_pkai_path=p
                )
                paths.append(str(p))
                winners.append(res.winner)

            loader = ReplayLoader(env.dex)
            eps_p0 = loader.load_files(paths, viewer_side=0)
            eps_p1 = loader.load_files(paths, viewer_side=1)

            bc_globals, bc_mons, bc_phys, bc_masks, bc_acts = [], [], [], [], []
            for ep0, ep1, winner in zip(eps_p0, eps_p1, winners):
                # Pair team preview decisions & winner for the 60x60 Team Preview network
                if ep0["decision_obs"] and ep1["decision_obs"]:
                    o0 = decode_single_obs(ep0["decision_obs"][0])
                    a0 = int(ep0["chosen_actions"][0])
                    a1 = int(ep1["chosen_actions"][0])
                    c0 = int(_FULL_120_TO_CANONICAL[a0]) if 0 <= a0 < PREVIEW_ACTION_DIM else -1
                    c1 = int(_FULL_120_TO_CANONICAL[a1]) if 0 <= a1 < PREVIEW_ACTION_DIM else -1
                    if c0 >= 0 and c1 >= 0:
                        win0 = 1.0 if winner == 0 else (0.0 if winner == 1 else 0.5)
                        preview_samples.append((o0["pokemon_entities"].copy(), c0, c1, win0))

                for raw_ob, act_id in zip(ep0["decision_obs"], ep0["chosen_actions"]):
                    ob = decode_single_obs(raw_ob)
                    if ob["phase"] != 0 and 0 <= act_id < BATTLE_ACTION_DIM and ob["battle_mask"][act_id]:
                        bc_globals.append(ob["global"])
                        bc_mons.append(ob["pokemon_entities"])
                        bc_phys.append(ob["move_physics"])
                        bc_masks.append(ob["battle_mask"])
                        bc_acts.append(act_id)

            if bc_acts:
                battle_params, battle_opt, bc_loss = battle_bc_step(
                    battle_params,
                    battle_opt,
                    jnp.asarray(np.stack(bc_globals), dtype=jnp.float32),
                    jnp.asarray(np.stack(bc_mons), dtype=jnp.float32),
                    jnp.asarray(np.stack(bc_phys), dtype=jnp.float32),
                    jnp.asarray(np.stack(bc_masks), dtype=jnp.bool_),
                    jnp.asarray(np.asarray(bc_acts), dtype=jnp.int32),
                )
                print(f"[Stage 1: Rust ReplayLoader BC] {len(bc_acts)} battle decisions | loss={float(bc_loss):.4f}")

            if preview_samples:
                p_mons = jnp.asarray(np.stack([x[0] for x in preview_samples]), dtype=jnp.float32)
                p_c0 = jnp.asarray([x[1] for x in preview_samples], dtype=jnp.int32)
                p_c1 = jnp.asarray([x[2] for x in preview_samples], dtype=jnp.int32)
                p_y = jnp.asarray([x[3] for x in preview_samples], dtype=jnp.float32)
                preview_params, preview_opt, prev_loss = preview_net_step(
                    preview_params, preview_opt, p_mons, p_c0, p_c1, p_y
                )
                print(
                    f"[Stage 1: 60x60 Preview Payoff Net] {len(preview_samples)} preview samples | bce={float(prev_loss):.4f}"
                )

    # ---- Stage 2: Batched Self-Play RL Rollout on Rayon VecEnv ----
    np_rng = np.random.default_rng(args.seed)
    obs = vec.observe()
    t0 = time.perf_counter()
    total_env_steps = 0

    for update in range(1, args.steps + 1):
        buf_g, buf_m, buf_p, buf_mask, buf_act, buf_rew, buf_actv = [], [], [], [], [], [], []
        for _ in range(args.rollout_len):
            phase = obs["phase"]  # (B,)
            needs = obs["needs_action"]  # (B, 2)
            # Sample battle actions for all (B, 2) via @jax.jit
            key, k_s = jax.random.split(key)
            b_acts_j, _ = battle_sample_actions(
                battle_params,
                k_s,
                jnp.asarray(obs["global"]),
                jnp.asarray(obs["pokemon_entities"]),
                jnp.asarray(obs["move_physics"]),
                jnp.asarray(obs["battle_mask"]),
            )
            acts = np.asarray(b_acts_j, dtype=np.int32).copy()  # (B, 2)
            # For envs currently in TeamPreview (phase == 0), pick canonical 60 action
            is_preview = phase == 0
            if np.any(is_preview):
                for b_i in np.flatnonzero(is_preview):
                    for s_i in (0, 1):
                        if needs[b_i, s_i]:
                            acts[b_i, s_i] = int(np_rng.choice(_CANONICAL_TO_FULL_120))

            # Record battle decisions for RL update
            is_battle_act = (~is_preview[:, None]) & needs
            buf_g.append(obs["global"].copy())
            buf_m.append(obs["pokemon_entities"].copy())
            buf_p.append(obs["move_physics"].copy())
            buf_mask.append(obs["battle_mask"].copy())
            buf_act.append(np.where(is_battle_act, acts, 0))
            buf_actv.append(is_battle_act.astype(np.float32))

            obs = vec.step(acts)
            buf_rew.append(obs["rewards"].copy())
            total_env_steps += args.num_envs

        # Discounted Monte-Carlo returns across rollout window (T, B, 2)
        T = args.rollout_len
        rets = np.zeros((T, args.num_envs, 2), dtype=np.float32)
        running = np.zeros((args.num_envs, 2), dtype=np.float32)
        for t in reversed(range(T)):
            running = buf_rew[t] + 0.99 * running
            rets[t] = running

        battle_params, battle_opt, rl_loss = battle_rl_step(
            battle_params,
            battle_opt,
            jnp.asarray(np.stack(buf_g)),
            jnp.asarray(np.stack(buf_m)),
            jnp.asarray(np.stack(buf_p)),
            jnp.asarray(np.stack(buf_mask)),
            jnp.asarray(np.stack(buf_act)),
            jnp.asarray(rets),
            jnp.asarray(np.stack(buf_actv)),
        )
        if update == 1 or update == args.steps or update % max(args.steps // 5, 1) == 0:
            elapsed = time.perf_counter() - t0
            sps = total_env_steps / max(elapsed, 1e-6)
            print(
                f"[Stage 2: RL Update {update:3d}/{args.steps}] loss={float(rl_loss):.4f} "
                f"| throughput={sps:,.0f} env-steps/s"
            )

    # ---- Stage 3: Duplicate Arena Evaluation of SplitActor(JaxQREPreview + JaxBattle) ----
    if args.eval_games > 0:
        jax_agent = SplitActor(
            JaxQREPreviewActor(preview_params, temperature=0.08),
            JaxBattleActor(battle_params, greedy=False),
        )
        baseline = SplitActor(RandomPreviewActor(), RandomBattleActor())
        arena = Arena(env)
        pairs = [(TEAM_POOL[0], TEAM_POOL[1]) for _ in range(max(1, args.eval_games // 2))]
        tr = arena.play_duplicate_matchup(jax_agent, baseline, pairs, base_seed=5000)
        print(
            f"[Stage 3: Arena Eval vs Random] wins={tr.p0_wins}/{tr.total_games} "
            f"(wr={tr.p0_win_rate:.1%}, avg_turns={tr.avg_turns:.1f})"
        )


if __name__ == "__main__":
    main()
