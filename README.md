# pokax

Pokémon Champions battle simulator featuring a **Rust exact core**, the **`PkAI v1.0`** canonical event/action protocol, and a **Mahjax-style** modular Python/JAX architecture.

## Highlights

- **Format-Family & Frozen Ruleset Architecture** (modeled after `mahjax`):
  - Structural format subpackages: `pokax/singles_63/` (6-choose-3 Singles, Lv.50) with clean sibling slots for future `doubles_64/` (VGC) and `singles_66/`.
  - Static frozen `RulesetConfig` presets (`CHAMPIONS_REG_MD` CTS, `CHAMPIONS_REG_MD_OTS` OTS, `SV_BSS`) mapped 1:1 to Rust.
- **Rust Exact Core + Static-Shape Zero-Copy JAX Batches** (inspired by `Ninjask`):
  - Data-driven `Dex` exported from pinned Pokémon Showdown (`gen9championsbssregmd`).
  - Exact `SodiumRNG` (ChaCha20) for bit-exact differential verification against `refsim/server.js`.
  - Explicit `SupportStatus` honesty gate (`support_report()`) — zero silent approximations.
  - Rayon-parallel `Singles63VecEnv` outputting fixed-shape NumPy / `jax.Array` dicts (`global`, `pokemon_entities`, `move_entities`, `move_physics`, `event_history`, `preview_mask`, `battle_mask`).
- **`PkAI v1.0` Protocol** (inspired by MJAI + AlphaStar):
  - Viewer-isolated JSONL / `.pkai.jsonl.zst` event streams (`p1`, `p2`, `spectator`, `omniscient`).
  - Stable `mon_id ∈ {0..5}` identity invariant to Pokémon Showdown's swap-on-switch party mutations.
  - Bidirectional `ShowdownToPkAIAdapter` allowing the same `Actor` to play offline in Rust or live on Pokémon Showdown.
- **Decoupled Team Preview & In-Battle Policies**:
  - `SplitActor(preview_actor, battle_actor)` cleanly separates 6-choose-3 selection from turn-by-turn combat.
  - `pokax/singles_63/preview_game.py` provides zero-sum Nash and Quantal Response Equilibrium (QRE) solvers for neural Team Preview payoff-matrix predictors.

## Quickstart

```bash
# 1. Build pinned Pokémon Showdown oracle & export Reg M-D format data
./scripts/setup_showdown.sh
./scripts/bundle_data.sh

# 2. Build Rust PyO3 extension into .venv
maturin develop --release

# 3. Run Rust tests, Python/JAX/Showdown tests, and differential parity verification
cargo test
pytest -v
python scripts/verify_parity.py
```

See [docs/pkai_spec.md](docs/pkai_spec.md) and [docs/architecture.md](docs/architecture.md) for full specifications.
