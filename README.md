# pokax

[![CI](https://github.com/pokax/pokax/actions/workflows/ci.yml/badge.svg)](https://github.com/pokax/pokax/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pokémon Champions battle simulator featuring a **Rust exact core**, the **[`PkAI v3.0`](https://crates.io/crates/pkai)** strongly-typed multi-mode canonical event/action protocol, a **Mahjax-style** modular Python/JAX architecture, and a **live local Pokémon Showdown WebSocket bridge**.

## Highlights

- **Format-Family & Frozen Ruleset Architecture** (modeled after `mahjax`):
  - Structural format subpackages: `pokax/singles_63/` (6-choose-3 Singles, Lv.50, **Regulation Set M-D**) with clean sibling slots for future `doubles_64/` (VGC) and `singles_66/`.
  - Static frozen `RulesetConfig` presets (`CHAMPIONS_REG_MD` CTS, `CHAMPIONS_REG_MD_OTS` OTS) mapped 1:1 to Rust.
- **Rust Exact Core + Static-Shape Zero-Copy JAX Batches** (inspired by `Ninjask`):
  - Data-driven `Dex` exported from pinned Pokémon Showdown (`gen9championsbssregmd`, commit `54ec6f086812`) with zero-shot static attribute feature tables (`species_features[N+1, 27]`, `move_features[M+1, 48]`, `item_features[I+1, 5]`, `ability_features[A+1, 4]`, `type_chart[18, 18]`).
  - Exact `SodiumRNG` (ChaCha20) for bit-exact differential verification against `refsim/server.js`, plus counter-based ChaCha20 key derivation `Rng::from_key(root_seed, env_id, episode_id, domain)` in `VecEngine` (cycle-free over $2^{64}$ episodes/env).
  - Explicit `SupportStatus` honesty gate (`support_report()`) — zero silent skips or inflated counts:
    - **Moves**: `520 / 520` supported (**100.0%**)
    - **Items**: `178 / 178` supported (**100.0%**)
    - **Abilities**: `236 / 236` supported (**100.0%**)
  - Verified **2,000 / 2,000** bit-exact battles vs pinned Pokémon Showdown (structured feature suites + full random-pool fuzz battles across all eligible Reg M-D species, 520 moves, 178 items, and 236 abilities) with **PRNG seed / HP / status / boost / faint / winner parity**, official 200-turn Judge tiebreaker (`alive brought → HP% → total raw HP`), **3-way 0-error observation parity** (`engine.observe` == `tracker_from_pkai_replay.observe` == `tracker_from_showdown.observe`), and legal action mask parity **except** Showdown's intentionally hidden `maybeDisabled` (Imprison) disables in CTS `|request|` payloads (handled at deployment via `[Unavailable choice]` + updated `|request|` retry in `ps_bridge.py`; in Reg M-D `Shadow Tag` exists only on `Gengar-Mega` — publicly inferable after Mega Evolution and aligned against `maybeTrapped` in `ps_bridge.py`).
  - Rayon-parallel `Singles63VecEnv` outputting fixed-shape zero-copy NumPy / `jax.Array` dicts (`OBS_SCHEMA_VERSION = 2`: `global[44]`, `pokemon_entities[2,6,52]`, `pokemon_ids[2,6,4]`, `move_entities[2,6,4,12]`, `move_ids[2,6,4]`, `move_physics[4,12]`, `event_ids[64,4]`, `event_feats[64,8]`, `preview_mask[120]`, `battle_mask[16]`).
- **Pure-JAX Unified R-NaD Training Stack (`pokax/rl/`)**:
  - **Unified BattleNet**: 3-level Hierarchical Entity-Transformer (Intra-Mon Move Encoder + Pre-LN RMSNorm/QK-Norm/SwiGLU Entity Transformer over `17` tokens + permutation-equivariant structured Event Cross-Attention with categorical type/side/move embeddings & entity-token gather + Single-Layer GRU) with BOTH a **canonical-60 Team Preview lineup head** and **16-action Entity-Pointer battle heads**, **History-Aware Asymmetric Privileged Critic** (`none` / `gru` / `actor_carry`), and **Aux-Belief Head** (predicting hidden opponent ability/item/moves/speed).
  - **OpenSpiel-style Unified R-NaD**: Team Preview (`phase=0`) and In-Battle (`phase!=0`) inside a single game with zero-sum regularized rewards, log-space moving KL anchor $\pi_{\text{reg}}$, backward V-trace (`gamma=1.0`), per-action `1/mu` NeuRD with analytical KL regularization across all legal actions, learner-side GRU carry continuation (`online`, `prev`, `prev_`, `critic`, `critic_target`), separate actor/critic AdamW optimizers, and `obs_schema_version`-validated checkpoints (zero Flax/Optax deps).
  - **Double-Buffered Rollout Runner (`DoubleBufferedVecRunner`)**: overlaps GIL-released Rust Rayon CPU stepping with JAX GPU/TPU inference.
- **`PkAI v3.0` Standalone Pure-Rust Protocol Crate (`crates/pkai` → [`pokax/pkai`](https://github.com/pokax/pkai) / [`crates.io/crates/pkai`](https://crates.io/crates/pkai))** (inspired by `equim-chan/mortal` + AlphaStar):
  - Zero-simulator-dependency Rust crate (`serde`, `serde_json`, `zstd`, `flate2` only) mounted as Git submodule at `crates/pkai` — supports Singles, Doubles (`active_slots=2`, joint actions), Champions Mega / Mega-Z, SV Terastallization, Revival Blessing (`Revive`), Transform (`MoveSetChange`), Illusion `|replace|`, and strict viewer isolation (`p1`, `p2`, `spectator`, `omniscient`).
  - Native Rust Zstd/Gzip `.pkai.jsonl.zst` writer & Rayon-parallel `ReplayLoader` pairing every actionable `Request` with its recorded `Choice` for Behavioral Cloning / Offline RL.
  - Native Rust `ShowdownAdapter` + `Tracker` maintaining stable `mon_id ∈ {0..5}` identity invariant to Showdown's swap-on-switch party mutations.
- **Decoupled Team Preview & In-Battle Policies**:
  - `SplitActor(preview_actor, battle_actor)` separates 6-choose-3 selection from turn-by-turn combat.
  - `pokax/singles_63/preview_game.py` provides zero-sum Nash and Quantal Response Equilibrium (QRE) solvers for lightweight neural Team Preview `60×60` payoff-matrix predictors.
- **Live Local Pokémon Showdown Private Server Bridge**:
  - `pokax.common.ps_bridge.ShowdownServerBot` connects over zero-dependency RFC-6455 async WebSockets (`ws://127.0.0.1:8000/showdown/websocket`) to play live matches using the exact same `Actor` / `SplitActor` and native Rust `ShowdownAdapter` + `Tracker`.

## Quickstart

```bash
# 0. Initialize the standalone `pkai` protocol submodule & local Git hooks (Husky + Commitlint)
git submodule update --init --recursive
npm install

# 1. Build pinned Pokémon Showdown oracle & export Reg M-D format data
./scripts/setup_showdown.sh
./scripts/bundle_data.sh

# 2. Build Rust PyO3 extension into .venv
maturin develop --release

# 3. Run Rust tests, linter, Python/JAX/Showdown/WebSocket tests, and parity suites
cargo test
ruff check .
pytest -v
python scripts/verify_parity.py --games 50
python scripts/fuzz_parity.py --games 200 --seed 2000

# 4. Verify real Pokémon Showdown replays and optionally export `.pkai.jsonl.zst`
python scripts/verify_replays.py --inputs path/to/replays/ --export-dir pkai_replays/

# 5. Run Colab GPU / JAX pure-JAX R-NaD self-play trainer (BattleNet + 2-Layer PreviewNet)
python examples/train_jax_rnad.py --updates 10 --num-envs 16 --horizon 16 --eval-games 4
```

## Live Local Pokémon Showdown Server Usage

```python
import asyncio
from pokax import SplitActor
from pokax.common.ps_bridge import ShowdownServerBot
from pokax.singles_63.players import MaxDamageBattleActor, RandomPreviewActor

bot = ShowdownServerBot(
    username="PokaxAgent",
    actor=SplitActor(RandomPreviewActor(), MaxDamageBattleActor()),
    team=TEAM_EXPORT_STR,
    server_url="ws://127.0.0.1:8000/showdown/websocket",
    format_id="gen9championsbssregmd",
)
# Accept incoming challenges or challenge a target user on your local PS private server:
results = asyncio.run(bot.run(challenge_user=None, max_games=5))
```

See [`crates/pkai/README.md`](crates/pkai/README.md), [`crates/pkai/docs/pkai_spec.md`](crates/pkai/docs/pkai_spec.md), [`docs/architecture.md`](docs/architecture.md), and [`CONTRIBUTING.md`](CONTRIBUTING.md) for full specifications and org development standards.

## License

[MIT](LICENSE)
