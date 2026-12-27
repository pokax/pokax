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
  - The [throughput audit](docs/throughput.md) now passes all 200 seeds with tracker checks enabled. The seven previously failing seeds remain regression cases.
  - A previous validation run reported **2,000 / 2,000** bit-exact battles vs pinned Pokémon Showdown (structured feature suites + full random-pool fuzz battles across all eligible Reg M-D species, 520 moves, 178 items, and 236 abilities) with **PRNG seed / HP / status / boost / faint / winner parity**, official 200-turn Judge tiebreaker (`alive brought → HP% → total raw HP`), **3-way 0-error observation parity** (`engine.observe` == `tracker_from_pkai_replay.observe` == `tracker_from_showdown.observe`), and legal action mask parity **except** Showdown's intentionally hidden `maybeDisabled` (Imprison) disables in CTS `|request|` payloads (handled at deployment via `[Unavailable choice]` + updated `|request|` retry in `ps_bridge.py`; in Reg M-D `Shadow Tag` exists only on `Gengar-Mega` — publicly inferable after Mega Evolution and aligned against `maybeTrapped` in `ps_bridge.py`).
  - Rayon-parallel `Singles63VecEnv` outputting fixed-shape zero-copy NumPy / `jax.Array` dicts (`OBS_SCHEMA_VERSION = 2`: `global[44]`, `pokemon_entities[2,6,52]`, `pokemon_ids[2,6,4]`, `move_entities[2,6,4,12]`, `move_ids[2,6,4]`, `move_physics[4,12]`, `event_ids[64,4]`, `event_feats[64,8]`, `preview_mask[120]`, `battle_mask[16]`).
- **Pure-JAX Unified R-NaD Training Stack (`pokax/rl/`)**:
  - **Unified BattleNet**: 3-level Hierarchical Entity-Transformer (Intra-Mon Move Encoder + Pre-LN RMSNorm/QK-Norm/SwiGLU Entity Transformer over `17` tokens + permutation-equivariant structured Event Cross-Attention with categorical type/side/move embeddings & entity-token gather + Single-Layer GRU) with BOTH a **120-order Team Preview lineup head** (legacy checkpoints retain canonical-60 scoring) and **16-action Entity-Pointer battle heads**, **History-Aware Asymmetric Privileged Critic** (`none` / `gru` / `actor_carry`), and **Aux-Belief Head** (predicting hidden opponent ability/item/moves/speed).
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

# 5. Run Colab GPU / JAX pure-JAX R-NaD self-play trainer (BattleNet with ordered preview)
python examples/train_jax_rnad.py --updates 10 --num-envs 16 --horizon 16 --eval-pairs 2
```

## Timed local Singles

After building the Python extension, run `python -m pokax.singles_63.play` in a Unix terminal. The defaults use two bundled teams. Pass `--team my.txt --opponent other.txt --seed 42` to change them. Enter three different team numbers in order, for example `1 3 5`. Then enter the displayed action number each turn. The bot submits after five seconds on simultaneous requests. While your choice is pending, enter `c` to cancel or press Enter to finish early. Enter `q` to forfeit.

```python
from pathlib import Path
from pokax.singles_63.env import Singles63Env

env = Singles63Env()
env.reset(Path("my.txt").read_text(), Path("other.txt").read_text(), official=True)
env.advance_time(1500)  # elapsed milliseconds supplied by the host
env.submit_choice(0, 0)
env.cancel_choice(0)
env.submit_choice(0, 1)
result = env.submit_choice(1, 0)
print(result.needs_action, env.clock)
```

The Rust entry point is `BattleEngine::new_official`. It checks both teams against the pinned Reg M-D export before sampling genders. Checks cover roster size, base species, items, nicknames, forms, abilities, individual learnsets, gender, nature, IVs and SP. Levels are adjusted to 50. This uses exported data and does not execute arbitrary Showdown validator hooks. The original training and fixture APIs keep their permissive team construction and paired steps.

For official matches, advance elapsed time before processing input and while idle. Only players awaiting a decision spend time. Preview has 90 seconds of grace, followed by a 420-second personal bank with 55 seconds per request. A decision timeout picks the default lineup, first legal move or first eligible party replacement. Personal timeout loses the game. Simultaneous exhaustion draws. `env.set_connected(side, False)` spends a separate cumulative 300-second disconnect bank until reconnection. `env.forfeit(side)` ends the match immediately. No extra action indices are required.

The clock uses exact elapsed milliseconds. Showdown's server polls in ticks. An optional whole-match deadline (`match_ms` or CLI `--match-seconds`) invokes the existing alive-count, HP fraction and total HP judge. The pinned VGC timer has no such deadline by default.

## Complete battle throughput

See the [throughput milestones](docs/throughput.md) for the measurement protocol and optimization plan.

For a single-chip TPU use the [Colab notebook](examples/colab_tpu.ipynb) with the archive generated by `python scripts/package_colab.py`. Full training keeps the Rust rules engine. The optional [M5 benchmark](docs/throughput.md#m5-reusing-the-engine-and-testing-device-execution) runs seven restricted fixtures in both orientations on JAX or IREE Vulkan.

Run from the repository root with the Reg M-D training teams and uniformly sampled legal actions.

```bash
cargo build --release --example throughput
target/release/examples/throughput 1000000 headless
target/release/examples/throughput 1000000 outcome
```

Timing includes team sampling, reset, preview, every decision through termination and winner counting. It excludes startup, observation encoding, Python and model inference. A step can be a preview, a turn or a forced switch. Only terminal games count toward games/s.

The default `headless` mode maintains both player trackers. Rust callers needing only state and results can construct `OutcomeEngine::new_headless_from_templates` and use `step_with_policy` or `step_random`. This specialization has zero tracker slots. Keep the default mode for RL observations.

Use `RAYON_NUM_THREADS` to control parallelism. The optional third argument sets the first game ID (default 0). For independent shards of a million games each, start them at 0, 1000000, 2000000 and so on.

Python can run a complete batch in one call. The simulator releases the GIL and returns aggregate statistics. It samples from the vector environment's compiled team pool with a separate seed, leaving the current episodes and observations unchanged.

```python
from pathlib import Path
import pokax

teams = [p.read_text() for p in sorted(Path("pokax/data/teams/regmd_train").glob("*.txt"))]
vec = pokax.make("champions_singles_regmd", team_pool=teams, num_envs=16)
print(vec.simulate_random(1_000_000, seed=42, first_game_id=0))
```

For a host-specific build, install the Rust toolchain's matching profiling tools and run the following commands on Linux.

```bash
rustup component add llvm-tools-preview
PYO3_PYTHON="$PWD/.venv/bin/python" scripts/build_throughput.sh --python
target/throughput/throughput 1000000 outcome
target/throughput/throughput 1000000 headless
```

The script trains the compiler on two separate ranges of 50,000 battles each, starting at ID 100,000,000. Omit `--python` for the Rust executable alone. With `--python`, a separate 50,000-game sample trains the Python extension with the same features it uses at runtime. The Linux extension is written to `target/throughput/_core.abi3.so`. To use it locally, copy it to `pokax/_core.abi3.so` while Python is stopped. These builds use the host CPU's instruction set. Use the portable release build for distribution.

## Live Pokémon Showdown

Guest login is the default. For registered accounts, pass a trusted `wss://` server URL and `password=os.environ["SHOWDOWN_PASSWORD"]` to the constructor. The client posts the challenge to the Showdown HTTPS login endpoint. Use `bot.run(search=True, timer=True, reconnects=3)` for ladder search with the room timer and up to three reconnect attempts. The server must offer the chosen format. Search and a direct challenge are mutually exclusive.

Reconnects reauthenticate, rejoin known active rooms and rebuild the tracker from the room history. The actor starts with fresh recurrent state. Already submitted choices marked by the server are skipped.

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

## Reg M-D training and deployment

The curated pool has 28 training and 10 held-out teams, including both Zoroark forms. These are hand-built strategies. Their frequencies do not estimate ladder usage. Run `python scripts/validate_teams.py` after edits.

```sh
python examples/train_jax_rnad.py --require-tpu --updates 2000 --num-envs 128 --horizon 16 \
  --d-model 128 --num-layers 3 --rollout-staging device --num-buffers 2 \
  --metrics-jsonl checkpoints/run1/metrics.jsonl --checkpoint-dir checkpoints/run1 \
  --checkpoint-every 100 --eval-pairs 45 --eval-every 500
python -m pokax.singles_63.play --checkpoint checkpoints/run1/step_002000.npz
```

Use the notebook timings to choose staging and buffer count. Set `use_drive = True` before benchmarking to write periodic checkpoints and metrics to Drive. Use a separate directory per experiment. With `--resume PATH`, updates are additional and intervals use the global step. The sampling key is restored for new checkpoints. Rust episodes and recurrent carries restart. JSONL elapsed time and episode counts restart with each process.

### Local browser matches

On a fresh clone (requires `git`, `curl`, `Node.js 22+` / `24`, `Python 3.11+`, and `Rust/cargo` on first build):

```bash
git clone --recurse-submodules https://github.com/pokax/pokax.git
cd pokax
./play-local
```

On first run, `./play-local` automatically initializes submodules, bootstraps `.venv` and builds the Rust extension via `maturin`, sets up the pinned Showdown server, exports Reg M-D format data, caches the Showdown Preact client, downloads the default checkpoint (`dist/cpu-smoke/step_000500.npz`, SHA-256 verified) from the private `pokax/weights` release (requires `gh auth login` or `GH_TOKEN` with access to `pokax/weights`), and opens [the modern Preact client](http://127.0.0.1:8000/) (also served at `/newclient`; classic UI remains at `/oldclient`). Pass `--checkpoint PATH` to use another local checkpoint without accessing `pokax/weights`. Sprites and battle audio load from the Showdown CDN.

The client signs in as Player without a password (auto-falling back to Player2..20 across multiple tabs). Select a preset or custom Teambuilder team, hover over the icons to inspect moves, click **挑战 Pokax** and pick three in order. Return to **Home** to play again. The bot rotates training teams and plays greedily. Use `--sample` to sample actions, `--team FILE_OR_DIR` to set the bot pool, or `--port 8010 --no-browser` to open the page manually. Press Ctrl+C to stop both processes.

Only the local loopback interface is used for battles. Keep the guest server private. Room logs under `battle-logs/local/<timestamp>/` include the bot's private requests. After a match ends, use **Export .pkai.gz** (compressed, default) or **Export .pkai** (plain JSONL) in the battle panel, or run `python scripts/convert_replay.py <file.html|file.log|file.pkai.gz>` to convert between Showdown `.html`/`.json`/`.log` and `.pkai`/`.pkai.gz` (legacy `.pkai.jsonl[.zst]` also supported). You can also import and play back Showdown (`.html`/`.json`/`.log`) or PkAI (`.pkai`, `.pkai.gz`, `.pkai.zst`, `.pkai.jsonl[.gz|.zst]`) logs directly in the browser via **导入日志播放**, pasting raw log text, or dragging and dropping files onto the window. Run `python scripts/verify_replays.py --inputs battle-logs/local/<timestamp>/` to verify logs or downloaded Showdown `.html` replays.

### Public Showdown

The terminal game and public Showdown bot sample by default. Add `--greedy` to match greedy checkpoint evaluation.

Set `PS_PASSWORD` outside the command line. Choose one of `--challenge-user NAME`, `--accept` (any incoming challenge for this format), or `--search`. The bot rotates directory entries in filename order. A single export also works.

```sh
python scripts/showdown_bot.py --username TestBot --checkpoint checkpoints/run1/step_002000.npz \
  --team pokax/data/teams/regmd_eval --challenge-user TestOpponent --timer
python scripts/verify_replays.py --inputs battle-logs/
```

Keep raw room logs private. They include player requests and may include chat. Login messages are excluded. Use separate log directories for different accounts.

- [ ] TODO Public integration with two test accounts on `wss://sim3.psim.us/showdown/websocket`. Confirm the live format ID, challenges, timer, Mega, Imprison retries and Shadow Tag.
- [ ] TODO After challenge verification, play 10–20 ladder games with a dedicated account and review saved logs.
