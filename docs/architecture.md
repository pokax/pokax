# Pokax Architecture & Roadmap

## 1. Architectural Synthesis

`pokax` combines four proven design paradigms from different domains:

1. **Mahjax Two-Layer Rule-Variant Architecture** (from `/home/myo/Desktop/mahjax`):
   - **Format-family subpackages** for structural differences: `pokax/singles_63/` now, leaving sibling slots `pokax/doubles_64/` (VGC) and `pokax/singles_66/` (OU) with zero refactoring of shared code.
   - **Frozen static `RulesetConfig`** (`pokax/common/config.py`, mirrored 1:1 in `rust/src/ruleset.rs`) for rule switches: Champions SP (`66/32`) vs Mainline EV/IV, Champions status timers (`par 1/8`, `slp [2,3,3]`, `frz 1/4 & turn-3 thaw`) vs Gen 9 mainline, Mega vs Tera, CTS vs OTS, PP cap 20, screen multipliers.
   - **Uniform factory & lifecycle**: `pokax.make("champions_singles_regmd")`, `observe()` vs `observe_privileged()`, decoupled `Arena`.
2. **Ninjask Showdown-Exact Rust Core & Honesty Gate** (from `/home/myo/Desktop/Ninjask`):
   - Data-driven `Dex` exported from pinned Pokémon Showdown (`refsim/export_format.js`).
   - Exact Showdown `SodiumRNG` (ChaCha20) for bit-exact differential verification against `refsim/server.js`.
   - Explicit `Support::{Generic, Implemented, Unsupported}` honesty audit (`support_report`)—never silently approximate an unimplemented move/ability/item.
   - Rust Rayon `VecEngine` outputting fixed-shape static NumPy/JAX-compatible buffers (eliminating ragged variable-length action lists and copy overhead).
3. **MJAI → `PkAI` Unified Protocol + Sovereign-V6 Analytical Physics & Belief Split**:
   - All offline training, replay storage (`.pkai.jsonl.zst`), and live local Showdown private server matches share one typed `PkAI` protocol (`docs/pkai_spec.md`).
   - **Analytical Physics Layer (`rust/src/physics.rs`)**: computes deterministic battle physics strictly from visible `Tracker` state (exact 18×18 type effectiveness, STAB, weather/terrain/screen/burn multipliers, Lv.50 damage bounds `[min_pct, max_pct]` against opponent HP, and speed-tier bounds) directly into `obs["move_physics"]`, so policy networks do not waste parameters memorizing arithmetic tables.
   - **CTS Belief Supervision**: paired `(p1_stream, omniscient_stream)` logs give direct ground-truth labels for training a `BeliefNet` over hidden opponent items/abilities/moves/SP.
4. **AlphaStar Entity-Pointer Observations + ReBeL/Cicero Simultaneous Team Preview Game**:
   - Structured `Dict[str, Array]` entity tensors (`global`, `pokemon_entities (2, 6, F)`, `move_entities (2, 6, 4, F)`, `move_physics (4, F_phys)`, `event_history (H, F_ev)`) with stable `mon_id ∈ 0..5` pointer-aligned switch actions (`SWITCH_0..5`).
   - Clean decoupling of **Team Preview (`PreviewActor`)** and **In-Battle Policy (`BattleActor`)** via `SplitActor`.

---

### Battle execution and complete-game rollouts

- `Dex::from_json` compiles canonical IDs into the dispatch enums in `rust/src/dispatch.rs` and builds tables for move restrictions and Mega Stone candidates. Enum discriminants stay internal. Event payloads use canonical strings and observation tensors retain the dex indices. Treat the loaded dex as immutable. Reload it after changing rule data so the tables stay synchronized.
- `ActiveMove` borrows the immutable move data and holds the fields a battle can override. When adding an override, route all consumers through that field, including damage and secondary effects. A delayed Future Sight hit can still supply a separate attacker snapshot.
- `BattleEngine::legal_battle_bits` uses one bit per singles action in codec order. Both the array API and the random policy use this representation. Uniform selection consumes one policy draw per side even for a forced no-op. Preview still uses the 120-entry mask.
- `VecEngine::simulate_random` shares the compiled team pool and gives each Rayon task its own reusable battle engine. Game IDs determine independent battle and team sampling streams. After the two team draws, the team stream supplies policy draws. Workers only merge counts at the end of their chunks.
- `BattleEngine` is the two-tracker specialization of `BattleCore`. `OutcomeEngine` has zero tracker slots. Public events are built lazily so event closures must never advance RNG, update state or consume an item. Keep those mutations outside the closure.
- A `MoveSlot` stores a checked `u16` dex index. Use `slot.index()` for indexing. A singles side holds the Transform backup for its active Pokémon. Switch-out, fainting and reset clear the backup. Multiple simultaneous transformed Pokémon would require one backup per active slot.
- Residual dispatch groups the existing per-side handler bits into passes. The original bits still control shared speed ties. Earlier passes can cure status, so dispatched handlers recheck their conditions. Even skipped late passes must run Emergency Exit.
- `OutcomeOnly` skips event delivery and tracker updates. Use `Headless` for policies that need private observations and `Full` for replay logs. The [throughput benchmark](../README.md#complete-battle-throughput) measures random play through termination.

## 2. Dedicated Team Preview Neural Network: Technical Assessment & Design

**Can 6-choose-3 Team Preview use a separate specialized neural network?**
Yes—and decoupling it from the in-battle policy is structurally superior:
- Input has no turn history or battle state: strictly `(own_6_full_sets, opp_6_preview_species)`.
- Inference runs **once per battle** instead of 20–40 times per battle.

**Honest constraint on network depth ("a single very thin layer")**:
- A literally 1-layer linear/MLP network **cannot** capture 2nd/3rd-order team synergies or counter-matchups (e.g., Weather setter + abuser + defensive pivot covering a specific opponent core), nor prevent rock-paper-scissors lead exploitation under deterministic `argmax`.
- **Recommended lightweight architecture** (still tiny: ~0.2M–1M params, < 0.3 ms/game):
  1. **Pokemon Encoder**: embeds each of the 6 own sets + 6 opponent preview species (with meta priors) into `d`-dim tokens (`12` tokens total).
  2. **2-Layer Set/Cross-Attention + 6×6 Pairwise Matchup Block**: captures synergy among your 3 picks and counter-matchups against opponent's 6.
  3. **Game-Theoretic Head (`pokax/singles_63/preview_game.py`)**:
     - Either direct stochastic policy `π(pick_3 | 6v6)` + value `V(6v6)` over `60` (or `120`) picks, **OR**
     - **Payoff-Matrix Predictor** `M[i, j] ≈ P(win | own_pick=i, opp_pick=j)` (shape `60×60`) paired with a fast **Zero-Sum Nash / Quantal Response Equilibrium (QRE) solver** (`solve_zero_sum_qre(M)` in `preview_game.py`). Solving QRE/Nash over `M` maximizes worst-case / population-weighted win rate without deterministic lead exploitability and allows zero-shot opponent-prior adaptation.

---

## 3. Implementation Milestones & Verification Boundaries

| Milestone | Scope | Hard Acceptance Criteria |
|---|---|---|
| **M1 (Current)** | Repo scaffold, pinned Showdown (`gen9championsbssregmd`), `PkAI v1.0` spec & schema, Rust 63 Singles core (Team Preview, exact `SodiumRNG`, Champions SP/PP/Status/Damage/Mega/Hazards/Weather/Terrain/Screens/Pivots/Priority/Struggle), `Tracker`, `physics.rs`, `VecEngine`, Mahjax-style Python package (`core`, `common`, `singles_63`, `pkai`, `arena`, `preview_game`), `refsim/server.js` harness, local PS bridge | 1. `cargo test` 100% pass (SodiumRNG bit-exact vs PS, Champions formulas, PkAI/Tracker zero-leakage)<br>2. `pytest` 100% pass (Env/VecEnv/JAX interop, PkAI JSONL round-trip, QRE preview solver, Arena)<br>3. `scripts/verify_parity.py`: **100% exact HP/status/faint/winner/legal-mask parity** vs pinned Showdown `gen9championsbssregmd` on implemented M1 subset + full Reg M-D `support_report` printed honestly |
| **M2** | Complete Reg M-D Core Moves, Items & Abilities (including Reg M-D v1.3 additions: Choice Band/Specs, Assault Vest, Weakness Policy, Toxic/Flame/Adrenaline Orbs, Mirror Herb, Flash Fire persisting through Mega Heatran, Water Compaction, Special Order, Stalwart ignoring Substitute, Rock Slide 95/20, etc.) | `support_report` reaches >= 85% Reg M-D coverage; 500+ randomized Showdown differential games 100% exact |
| **M3 (Complete)** | 100% Reg M-D Mechanics Closure (520/520 moves, 178/178 items, 236/236 abilities), 200-turn official Judge tiebreaker (`alive brought → HP% → raw HP`), counter-based ChaCha20 PRNG (`Rng::from_key`), 3-way 0-error observation parity (`engine == pkai == showdown`; note: `maybeDisabled` / Imprison CTS disables are intentionally hidden by Showdown and handled by `[Unavailable choice]` retry in `ps_bridge.py`) | `support_report` = **100% Supported** on `gen9championsbssregmd`; 2,000/2,000 bit-exact differential games + 200/200 3-way tracker parity (excluding `maybeDisabled` mask path) |
| **M4 (Complete)** | Live Local Pokémon Showdown WebSocket Bridge + Static Dex Feature Tables + Pure-JAX **Unified R-NaD** Stack (`pokax/rl/`: Hierarchical Entity-Transformer + Permutation-Equivariant Structured Event Cross-Attention + Single-Layer GRU + Ordered 120-action Preview (legacy 60-action checkpoints supported) & 16-action Battle Heads + History-Aware Asymmetric Privileged Critic + Aux-Belief + Double-Buffered `VecEngine` + `OBS_SCHEMA_VERSION=2` checkpoints) + Real Replay Verifier (`scripts/verify_replays.py`) | Live WebSocket bot passes end-to-end; Schema v2 3-way tracker parity, non-empty event-history permutation equivariance, RPS/Biased-RPS/2-step Preview->Battle R-NaD Nash convergence, critic history modes, and checkpoint schema validation all pass in CI |
| **M5 (Next)** | Large-scale Colab GPU/TPU R-NaD training on curated Reg M-D ladder team pools, Elo/exploitability tracking, and `doubles_64/` (VGC) format-family extension | Trained R-NaD checkpoint outperforms heuristics + live local Showdown ladder benchmarks |
