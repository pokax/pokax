#!/usr/bin/env python3
"""Colab GPU / TPU Pure-JAX R-NaD Training Entrypoint for Pokémon Champions Singles 6-3 (Reg M-D).

Trains:
1. **BattleNet** (Hierarchical Entity-Transformer + Event Cross-Attention + Single-Layer GRU
   + Asymmetric Privileged Critic + Aux-Belief Head) via exact **R-NaD** (Regularized Nash
   Dynamics: NeuRD + V-trace + moving KL anchor `pi_reg`) using a **double-buffered Rust Rayon
   `VecEngine`**.
2. **PreviewNet** (Standalone thin 2-layer Cross-Team Set-Transformer predicting the `60x60`
   win-probability matrix `U` + QRE equilibrium solver) continuously from completed self-play
   episode outcomes.

Usage:
    # Fast local CPU smoke test
    python examples/train_jax_rnad.py --updates 5 --num-envs 8 --horizon 16 --d-model 64 --eval-games 4

    # Colab GPU / multi-core run
    python examples/train_jax_rnad.py --updates 2000 --num-envs 128 --horizon 32 --d-model 128 \\
        --save-checkpoint checkpoints/rnad_regmd.npz
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from typing import List

import jax
import numpy as np

import pokax
from pokax.arena import Arena, SplitActor
from pokax.rl import (
    BattleNetConfig,
    DoubleBufferedVecRunner,
    PreviewNetConfig,
    PreviewQREActor,
    RNaDBattleActor,
    RNaDConfig,
    adamw_init,
    build_dex_tables,
    count_params,
    init_preview_params,
    init_rnad_state,
    preview_update_step,
    rnad_update,
    save_checkpoint,
)
from pokax.singles_63.players import MaxDamageBattleActor, RandomBattleActor, RandomPreviewActor

# Reg M-D Showdown-validated starter teams (66-SP, Lv.50, Species & Item Clause)
DEFAULT_TEAM_POOL: List[str] = [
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

Incineroar @ Sitrus Berry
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
""".strip(),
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


def load_team_pool(teams_dir: str | None) -> List[str]:
    if not teams_dir:
        return list(DEFAULT_TEAM_POOL)
    root = Path(teams_dir)
    teams = [p.read_text(encoding="utf-8").strip() for p in sorted(root.glob("*.txt")) if p.is_file()]
    if not teams:
        raise SystemExit(f"No .txt Showdown export teams found in {root}")
    return teams


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-JAX R-NaD trainer for pokax Singles 6-3")
    parser.add_argument("--updates", type=int, default=20, help="Number of R-NaD updates")
    parser.add_argument("--num-envs", type=int, default=16, help="Total parallel battles `B`")
    parser.add_argument("--horizon", type=int, default=16, help="Rollout horizon `T` per update")
    parser.add_argument("--num-buffers", type=int, default=2, help="Double-buffer slots (1 or 2)")
    parser.add_argument("--d-model", type=int, default=128, help="Entity Transformer hidden dim")
    parser.add_argument("--num-layers", type=int, default=3, help="Entity Transformer depth")
    parser.add_argument("--num-heads", type=int, default=4, help="Attention heads")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate")
    parser.add_argument("--eta", type=float, default=0.2, help="R-NaD KL regularization eta")
    parser.add_argument("--m-period", type=int, default=500, help="Anchor rotation period T_reg")
    parser.add_argument("--explore-eps", type=float, default=0.05, help="Behavior exploration floor")
    parser.add_argument("--teams-dir", type=str, default=None, help="Directory of .txt export teams")
    parser.add_argument("--eval-games", type=int, default=4, help="Duplicate Arena eval games")
    parser.add_argument("--save-checkpoint", type=str, default=None, help="Output .npz path")
    parser.add_argument("--seed", type=int, default=42, help="Master PRNG seed")
    args = parser.parse_args()

    print(f"[JAX] devices={jax.devices()} backend={jax.default_backend()}")
    env = pokax.make("champions_singles_regmd")
    rep = env.support_report()
    print(
        f"[pokax] format={rep['format_id']} | moves={rep['supported_moves']}/{rep['total_moves']} "
        f"| items={rep['supported_items']}/{rep['total_items']} "
        f"| abilities={rep['supported_abilities']}/{rep['total_abilities']}"
    )

    dex_tables, vocab = build_dex_tables(env.dex)
    team_pool = load_team_pool(args.teams_dir)
    print(f"[Teams] loaded {len(team_pool)} teams | vocab={vocab}")

    net_cfg = BattleNetConfig(
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        critic_d_model=args.d_model,
        critic_num_heads=args.num_heads,
        critic_num_layers=args.num_layers,
    )
    preview_cfg = PreviewNetConfig()
    rnad_cfg = RNaDConfig(
        eta=args.eta,
        m_period=args.m_period,
        lr=args.lr,
        explore_eps=args.explore_eps,
    )

    key = jax.random.PRNGKey(args.seed)
    key, k_bat, k_prev = jax.random.split(key, 3)
    state = init_rnad_state(k_bat, vocab, net_cfg)
    preview_params = init_preview_params(k_prev, vocab, preview_cfg)
    preview_opt = adamw_init(preview_params)

    print(
        f"[Models] BattleActor={count_params(state.params['actor']):,} params | "
        f"PrivCritic={count_params(state.params['critic']):,} params | "
        f"PreviewNet={count_params(preview_params):,} params"
    )

    jit_rnad_update = jax.jit(lambda st, b: rnad_update(st, b, dex_tables, net_cfg, rnad_cfg))
    jit_preview_update = jax.jit(
        lambda p, opt, ob, c0, c1, y: preview_update_step(
            p, opt, ob, c0, c1, y, dex_tables, preview_cfg
        )
    )

    runner = DoubleBufferedVecRunner(
        team_pool,
        num_envs=args.num_envs,
        horizon=args.horizon,
        net_cfg=net_cfg,
        dex_tables=dex_tables,
        seed=args.seed,
        num_buffers=args.num_buffers,
        dex=env.dex,
        preview_cfg=preview_cfg,
    )
    np_rng = np.random.default_rng(args.seed + 999)

    try:
        t0 = time.perf_counter()
        total_env_steps = 0
        log_every = max(args.updates // 10, 1)

        for upd in range(1, args.updates + 1):
            batch, key = runner.collect_rollout(
                state.params["actor"],
                key,
                explore_eps=rnad_cfg.explore_eps,
                preview_params=preview_params if len(runner.preview_buffer) >= 32 else None,
            )
            state, metrics = jit_rnad_update(state, batch)
            total_env_steps += args.num_envs * args.horizon

            # Train standalone 2-layer PreviewNet whenever completed episode outcomes exist
            prev_bce = float("nan")
            prev_batch = runner.preview_buffer.sample_batch(64, np_rng)
            if prev_batch is not None:
                p_obs, p_c0, p_c1, p_y = prev_batch
                preview_params, preview_opt, p_met = jit_preview_update(
                    preview_params, preview_opt, p_obs, p_c0, p_c1, p_y
                )
                prev_bce = float(p_met["preview_bce"])

            if upd == 1 or upd == args.updates or upd % log_every == 0:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                sps = total_env_steps / elapsed
                print(
                    f"[R-NaD {upd:4d}/{args.updates}] "
                    f"loss={float(metrics['loss_total']):.4f} "
                    f"(neurd={float(metrics['loss_neurd']):+.4f}, "
                    f"v={float(metrics['loss_critic']):.4f}, "
                    f"belief={float(metrics['loss_belief']):.4f}) "
                    f"| H={float(metrics['entropy']):.3f} "
                    f"| |KL|={float(metrics['mean_abs_kl']):.3f} "
                    f"| gnorm={float(metrics['grad_norm']):.2f} "
                    f"| prev_bce={prev_bce:.3f} "
                    f"| eps={runner.episodes_completed} | {sps:,.0f} env-steps/s"
                )
    finally:
        runner.close()

    if args.save_checkpoint:
        out = save_checkpoint(
            args.save_checkpoint,
            {
                "battle_params": state.params,
                "battle_target": state.params_target,
                "preview_params": preview_params,
            },
            metadata={
                "format_id": rep["format_id"],
                "step": int(state.step),
                "m_step": int(state.m_step),
                "net_cfg": asdict(net_cfg),
                "preview_cfg": asdict(preview_cfg),
                "rnad_cfg": asdict(rnad_cfg),
            },
        )
        print(f"[Checkpoint] saved to {out}")

    if args.eval_games > 0:
        arena = Arena(env)
        rnad_agent = SplitActor(
            PreviewQREActor(preview_params, dex_tables, preview_cfg, temperature=0.08),
            RNaDBattleActor(state.params_target["actor"], dex_tables, net_cfg, greedy=False),
        )
        pairs = [
            (team_pool[i % len(team_pool)], team_pool[(i + 1) % len(team_pool)])
            for i in range(max(1, args.eval_games // 2))
        ]
        for label, opp_battle in (
            ("Random", RandomBattleActor()),
            ("MaxDamage", MaxDamageBattleActor()),
        ):
            opp = SplitActor(RandomPreviewActor(canonical_60_only=True), opp_battle)
            tr = arena.play_duplicate_matchup(rnad_agent, opp, pairs, base_seed=5000)
            print(
                f"[Arena Eval vs {label:9s}] wins={tr.p0_wins}/{tr.total_games} "
                f"(wr={tr.p0_win_rate:.1%}, avg_turns={tr.avg_turns:.1f})"
            )


if __name__ == "__main__":
    main()
