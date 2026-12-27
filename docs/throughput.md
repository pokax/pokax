# Complete battle throughput milestones

The target is one million completed Reg M-D singles battles per second on the Ryzen 7 5800H laptop. The intermediate CPU target is 400,000. These are engineering targets. Measure elapsed time through termination, including preview, forced switches, replacement teams and policy draws. For historical comparisons use the first 20 sorted training teams, seed 42 and game IDs 0 through 999999. Report outcome-only and tracker-enabled results separately.

| Milestone | Deliverable | Acceptance check |
| --- | --- | --- |
| M0 | Reproducible baseline and R-NaD stage timings | Warm up JAX, synchronize outputs, report simulation, dual encoding, actor, collection, update and end-to-end rates |
| M1 | Compact per-Pokémon state and separate infrequent data | Measure sizes, validate index bounds and compare full seeded trajectories including RNG |
| M2 | Sparse residual dispatch | Skip inactive effect groups, preserve tie draws, order, Emergency Exit and Showdown parity |
| M3 | Allocation and event costs | Measure allocations per game, eliminate hot temporary allocations and compare specialized event sinks against all three modes |
| M4 | Batch layout and SIMD | Prototype AoSoA for independent lanes, check every lane against scalar execution, benchmark packing and divergence costs |
| M5 | GPU and TPU feasibility | Prototype a device-resident batch, verify per-step parity and measure transfer, compaction and kernel time before porting further rules |
| M6 | Integrated training | Recheck samples/s and full R-NaD updates/s at fixed model and batch sizes, including the cost of observation encoding |

## M5 Reusing the engine and testing device execution

Keep full Reg M-D training on the Rust engine with JAX for the actor and learner. The device experiment covers seven restricted fixtures, each in both seat orders. It does not cover the 20-team training pool. The results below do not count toward the full-battle target.

### Speed ties, gender and exhausted PP

`sample_pool(teams, games, seed)` draws two independent team indices per game on the host and compiles each sampled pair once. Unsupported interactions still raise during compilation. A fixed default male gender preserves the existing benchmark seeds. Set `Member.gender=""` for species defaults and per-game random draws. Explicit `"F"` and `"N"` are accepted where applicable.

The device kernel now resolves equal speeds during preview, switches, attack ordering, hit updates and residuals. It skips the extra sorting logic for tables with no possible opposing tie. Each member has one to four selectable moves. The compiler appends Struggle to attack tables while keeping the original four PP slots. Exhausted members can use action 14 or switch.

### What is shared

- At preview the existing Rust team compiler and dex supply HP, speed, PP, move properties and type matchups. Damage tables use the engine's integer damage and boost functions. The Python compiler still checks which interactions are safe for the restricted kernel. The timing results below predate the addition of Struggle to attack tables.
- The same JAX functions run via XLA on CPU or TPU, or via [IREE's Vulkan backend](https://iree.dev/guides/deployment-configurations/gpu-vulkan/) on a compatible GPU. The Vulkan path consumes exported StableHLO. No Python callback runs inside the device loop, and the TPU install does not need IREE.
- The pinned Pokémon Showdown simulator remains the independent reference for Rust. [Chronoquazicalar](https://github.com/TurboRx/chronoquazicalar/blob/c6c636a9abbe8448bddb30ec4e2c66da03627026/engine/jax_battle_engine.py#L88) uses a level-80 damage factor and [resets active PP on switch](https://github.com/TurboRx/chronoquazicalar/blob/c6c636a9abbe8448bddb30ec4e2c66da03627026/engine/jax_battle_engine.py#L242). [Ninjask](https://github.com/dcabatin/Ninjask) targets M-C doubles. [Jaxcalibur](https://jaxcalibur.github.io/) describes its approach without distributing the engine on the project page. None was used as a substitute for Reg M-D singles.

### Device measurements

On an RX 9070 XT with driver 26.9.1, IREE 3.15.0 and JAX 0.12.2, 512 GPU games matched Rust at all 10,257 decisions including battle RNG and legal actions. For each timed size, the entire resident terminal state also matched JAX on CPU. Both queue schedules agreed per game on winner, decisions and invalid flags. The 8,192 games took 162,851 decisions, and the 65,536 games took 1,302,497.

| Device | Games | Queue lanes | Repeats | Resident ms | Waves ms | Refill ms | Assignment replay ms | Upload ms | Download ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RX 9070 XT | 8,192 | 512 | 7 | 82.37 | 775.64 | 491.12 | 105.45 | 2.31 | 0.67 |
| Ryzen 7 9700X | 8,192 | 512 | 7 | 109.65 | 148.20 | 95.00 | 0.42 | 0.84 | 0.14 |
| RX 9070 XT | 65,536 | 8,192 | 5 | 605.73 | 1,214.44 | 649.83 | 229.66 | 2.79 | 0.90 |
| Ryzen 7 9700X | 65,536 | 8,192 | 5 | 600.22 | 742.93 | 447.02 | 3.87 | 1.11 | 0.18 |

Times are synchronized medians after compilation and warm-up. Resident runs every game at once. Waves wait for the slowest lane, while refill assigns new games to free lanes. The separate compaction replay uses the same assignment function and recorded decision counts. It includes counters and length gathers, excludes state initialization and result writes, and reproduced 324 and 178 refill rounds. Do not subtract this microbenchmark from kernel time. Upload covers seeds and matchup tables. Download covers the refill results. Both are outside the execution timings.

For 8,192 games the resident GPU batch was fastest. At 65,536 games the CPU refill queue reached 146,607 games/s, ahead of both GPU resident (108,194) and GPU refill (100,851). Assignment alone is expensive on this Vulkan backend. These measurements do not justify a full rule port. Measure both single-chip TPUs before extending the subset. All 17 TPU export checks passed on the development host. They establish StableHLO export only.

Separately, Rust matched Showdown on 25 games per orientation and fixture (350 games, seeds 6000–6349) and all 200 tracker regression games from seed 2000. On the full training pool, one million games in each Rust mode reproduced 500,284 player-one wins, 499,716 player-two wins and 23,463,024 decisions. Single runs measured 289,588 games/s outcome-only and 178,647 games/s with trackers on the 9700X. These use different teams and policies from the device experiment.

### Reproduction

Rebuild the Python extension after updating the submodule and generated dex. Omit `--vulkan-target` for JAX. The [Colab notebook](../examples/colab_tpu.ipynb) requires a single TPU and saves both M5 reports in `pokax-m5.zip`.

```sh
maturin develop --release --locked
python scripts/check_tpu_lowering.py
python scripts/benchmark_device_battles.py --suite --verify 512 --games 8192 --lanes 512 --repeats 7 --out cpu.json
python scripts/benchmark_device_battles.py --suite --verify 512 --games 65536 --lanes 8192 --repeats 5 --out cpu-wide.json

# Optional Vulkan run. Choose the device index and target for your GPU.
python -m pip install -e ".[vulkan]"
python scripts/benchmark_device_battles.py --suite --vulkan-target gfx1201 --vulkan-device 0 --verify 512 --games 8192 --lanes 512 --repeats 7 --out gpu.json
python scripts/benchmark_device_battles.py --suite --vulkan-target gfx1201 --verify 512 --games 65536 --lanes 8192 --repeats 5 --out wide.json
```

## M5 Attack stages and switching

The `--stages` fixture adds Swords Dance and Intimidate. The two active members each carry Attack and Special Attack stages. Leaving the field or fainting clears them. Inner Focus blocks Intimidate and Competitive raises Special Attack only on a successful drop. A critical hit ignores negative Attack stages and keeps positive ones. The host compiles 13 damage levels per move and target for batches with stage changes. The device selects the level at execution time, including for suspended attacks.

Voluntary switches resolve in the outgoing members' speed order. In seed 37, the faster Intimidate user enters before the other switch, so the drop disappears with the outgoing target. Leads and simultaneous KO replacements instead enter together. Replay now compares both stages for all six members on each side as well as HP, PP, items, order, phase, turn, winner, masks and battle RNG.

All 512 Rust replays matched (11,121 decisions). Independent Rust versus Showdown tests matched for 100 games starting at seed 4300. The three schedules agreed on 175,968 decisions, 4,418 player-one wins and 3,774 player-two wins across 8,192 games. On the Ryzen 7 9700X, seven synchronized JAX CPU calls gave medians of 69.16 ms resident, 109.61 ms in waves and 67.03 ms with refill at 512 lanes. Refill used 93.36% of lanes after preview. A mixed queue with and without stage effects exported to TPU StableHLO. Neither single-chip TPU has been timed.

```sh
python scripts/benchmark_device_battles.py --stages --verify 512 --games 8192 --lanes 512 --repeats 7
python scripts/check_tpu_lowering.py
```

## M5 defensive abilities

The `--abilities` pair adds Garchomp with Rough Skin and Rocky Helmet, Flygon with Levitate and Dragonite with Multiscale. Contact damage is precomputed per target using independent rounding for the ability and item. Levitate removes Ground attacks from hit checks before RNG consumption. Multiscale uses the current HP at the time of the hit.

The 512 Rust replays matched all 10,110 decisions. A separate 100-game Rust versus Showdown sweep passed from seed 4000. All three schedules agreed on 163,177 decisions across 8,192 games. On the development CPU, seven synchronized calls gave medians of 60.11 ms resident, 97.25 ms in waves and 61.42 ms with refill at width 512. Mixed batches with defensive abilities exported to TPU StableHLO.

```sh
python scripts/benchmark_device_battles.py --abilities --verify 512 --games 8192 --lanes 512 --repeats 7
```

## M5 Champions stat builds

The host compiler accepts a nature ID and six stat points in HP, Atk, Def, SpA, SpD, Spe order. It applies the level-50 Champions formula and integer nature rounding before computing speed, damage and item effects. Each stat accepts 0–32 points, with at most 66 overall. Opposing speed ties are checked after these adjustments.

`--stats` uses the held-item teams with 66 points per member and non-neutral natures. The device replay matched Rust across 512 games and 9,746 decisions. Separately, 100 Rust games starting at seed 3700 matched Showdown with these builds. On 8,192 seeds all three schedules agreed on 157,285 decisions, 3,722 player-one wins and 4,470 player-two wins. Seven synchronized CPU calls gave median times of 60.39 ms resident, 91.69 ms in waves and 61.59 ms with refill at 512 lanes. A mixed batch containing neutral, invested and item-free teams exported to TPU StableHLO. Hardware timing remains open.

```sh
python scripts/benchmark_device_battles.py --stats --verify 512 --games 8192 --lanes 512 --repeats 7
```

### Remaining training coverage

With Protect and Detect, the original 20 training teams match the device allowlists in 43/120 item slots, 38/120 ability slots and 119/480 move slots. The expanded 28-team pool matches 61/168 items, 55/168 abilities and 168/672 moves. These are individual name counts before interaction and speed checks. No complete training team is supported yet. Keep full Reg M-D rollouts on Rust.

Protect and Detect share a consecutive-use counter. The kernel checks remaining opposing moves, draws only for repeated attempts, blocks contact and pivots, and preserves residual handler ordering. Shadow Ball still needs secondary effects and Special Defense stages. Recheck Rust replay and the single-chip Colab benchmark after each expansion.

## M5 permanent held items

The `--held` fixture adds Rocky Helmet, Shell Bell and Leftovers to the consumable and pivot teams. The kernel uses actual damage before berry healing for Shell Bell. Helmet retaliation can cancel a pivot, trigger an attacker berry or cause a double KO. Leftovers applies once after the final pivot and before ordinary KO replacement, unless the game has ended. These effects use per-member tables and assume items cannot be removed or exchanged. Batches without the relevant items omit each new path at compile time.

The 512-game Rust replay matched on all 10,115 decisions. Independently, the same teams passed 100 Rust versus Showdown games starting at seed 3400. The teams use Hardy to declare intentional zero stat points. Across 8,192 games, all three schedules agreed on 4,190 player-one wins, 4,002 player-two wins and 164,151 decisions. On the development CPU, seven timed repetitions gave medians of 63.49 ms resident, 97.24 ms in waves and 65.30 ms for refill at width 512. The separate consumable-only control took 50.86 ms for refill. The mixed held-item queue exported to TPU StableHLO.

```sh
python scripts/benchmark_device_battles.py --held --verify 512 --games 8192 --lanes 512 --repeats 7
```

## M5 consumables

The optional `--items` pair combines pivots with Focus Sash, Sitrus Berry and Oran Berry. Full-HP survival resolves before deciding whether an attack is still pending. Healing requires a surviving target at or below half HP. Items stay with their original team member through switches and reset on lane refill. Item-free batches omit the held-item array at compile time. The prototype rejects unsupported held items, duplicate items, consumables on Unburden users and berry matchups against Unnerve.

The Rust replay checks both parties' held items after every decision. All 512 games passed (10,188 decisions). The resident, wave and refill runs agreed for 8,192 games (165,080 decisions). On the development CPU, 512-lane refill took 50.98 ms versus 74.42 ms for waves, using five synchronized repetitions. These are restricted fixtures. Use full Rust rules for training.

```sh
python scripts/benchmark_device_battles.py --items --verify 512 --games 8192 --lanes 512 --repeats 5
```

## M5 mixed matchups and on-demand preview

The queue now initializes preview, HP, PP and both random streams only for the current batch of lanes. Seeds, matchup IDs and output records still scale with game count. The per-game ID indexes shared matchup tables even after lanes refill. The host rejects invalid schedules before XLA gathers. The default benchmark still compares both queue schedules with a resident batch. Use `--queue-only` for large runs to avoid allocating that full reference batch.

For the pivot fixture with 512 lanes and 131,072 seeds, the CPU compiler's temporary memory estimate for refill fell from 48,925,520 bytes at `ab4cea2` to 1,869,536 bytes. These figures exclude input and output buffers. On 8,192 pivot games the new refill median was 50.69 ms over seven calls, close to the previous 49.60 ms. The main gain here is memory use.

The mixed schedule rotates direct and pivot teams through both orientations. Rust matched all 4,962 decisions on seeds 0–255, including battle RNG and PP. All three schedules agreed across 8,192 games. The two queues also agreed game by game across one million seeds (501,312 player-one wins, 498,688 player-two wins, 19,149,731 decisions). Only the smaller replay sample is compared directly with Rust.

| Mixed pairs, 512 lanes, JAX CPU | Synchronized median | Games/s | Active lanes after preview |
| --- | ---: | ---: | ---: |
| 1,000,000 games, wait for each wave | 8.704 s | 114,896 | 60.61% |
| 1,000,000 games, refill on completion | 6.006 s | 166,512 | 99.95% |

The million-game run used three timed calls per schedule after warm-up on a Ryzen 7 9700X. Refill used an estimated 12,300,776 temporary bytes, 68,015,072 input bytes and 9,000,036 output bytes. These restricted battles are excluded from the full Reg M-D target. Mixed refill also exported to TPU StableHLO. Use the notebook's optional experiments to measure actual single-chip behavior.

```sh
python scripts/benchmark_device_battles.py --mixed --verify 256 --games 8192 --lanes 512 --repeats 7
python scripts/benchmark_device_battles.py --mixed --queue-only --verify 64 --games 1000000 --lanes 512 --repeats 3
python scripts/benchmark_device_battles.py --pivots --queue-only --verify 32 --games 131072 --lanes 512 --repeats 3
```

## M5 and Showdown parity follow-up to dd96751

### Full engine

The 200-game sweep starting at 2000 now passes 200/200 with and without player trackers (5,884 turns, 6,788 decisions). The previous builds passed 193/200 with trackers. Keep these seeds in the regression suite.

| Seeds | Corrected behavior |
| --- | --- |
| 2036, 2042 | Reveal Own Tempo and Limber when they prevent the corresponding direct status effect |
| 2048 | A broken guard resets the consecutive protection counter |
| 2070 | Chained Round spends PP. Round called by Sleep Talk stays free |
| 2095 | A capped boost-only move fails without extra speed-tie draws |
| 2158 | Smack Down cancels the grounded target's queued airborne attack |
| 2163 | Refund free move PP before Mummy breaks the attacker's Illusion |

Seed 2070 depends on the adapter correction in [pkai PR #1](https://github.com/pokax/pkai/pull/1). The submodule pins `16cfc4a`, which passed upstream CI. Update submodules before rebuilding the extension or packaging Colab sources.

After the rule fixes, one million games in each of OutcomeOnly and Headless yielded identical totals across modes. Player 1 won 500,284, player 2 won 499,716, and there were zero draws, 18,138,244 turns and 23,463,024 decisions. The older controls below predate these fixes. These single runs check totals only.

### Device pivots

The fixed-shape kernel accepts U-turn, Volt Switch and Flip Turn. It stores the waiting move slot across a replacement decision and resumes against the incoming target. A KO cancels the queued attack. The pivot user replaces first if both sides need to switch. Immunity and an empty bench suppress the pivot. The original direct-damage fixture remains available without `--pivots`.

Rust replay matched the device kernel on 256 games per fixture, covering 4,851 decisions with pivots and 4,910 without. Each step checks all four battle RNG words, HP, PP, party order, turn, phase, winner and both nonterminal action masks. Rebuild the extension with `maturin develop --release --locked` to include the private RNG diagnostic. It stays out of player observations.

On a Ryzen 7 9700X using JAX on CPU, all three schedules agreed on winners, decision counts and invalid flags for 8,192 games (156,845 decisions). Five timed calls per schedule followed warm-up. With 512 lanes, refill raised utilization from 59.3% to 94.9% and reduced median time from 73.30 ms to 49.60 ms. Running all games together took 46.66 ms. These measurements cover the restricted pair only. Both single-chip TPU targets still need hardware runs.

```sh
python scripts/fuzz_parity.py --games 200 --seed 2000 --check-tracker --workers 4
python scripts/benchmark_device_battles.py --pivots --verify 256 --games 8192 --lanes 512 --repeats 5
python scripts/check_tpu_lowering.py
```

## M4–M6 update on top of 219f378

### Full-game CPU control

The Rust export parser now accepts LF, CRLF and whitespace-only member separators. A Windows checkout previously collapsed a six-member team into one entry. After this fix, the portable release binary on a Ryzen 7 9700X with 16 Rayon threads ran three alternating million-game trials per mode. All six runs matched the reference counts below. Outcome-only measured 407,781 games/s (401,512–408,874) and two trackers measured 262,657 games/s (250,772–271,322). These are controls on a different processor. The 5800H target remains open.

### Single-chip Colab TPU workflow

Use [colab_tpu.ipynb](../examples/colab_tpu.ipynb) with a v5e-1 or v6e-1 runtime. From a checkout with the pkai submodule and both generated format JSON files, run `python scripts/package_colab.py`. Upload the resulting `dist/pokax-colab.zip` when prompted. The archive includes the local training sources, teams and format data. The notebook builds the Rust extension in an isolated Linux environment with Python 3.12 and [JAX's TPU extra](https://docs.jax.dev/en/latest/installation.html#tpu-google-cloud-tpu-vm). It checks for a single TPU, compares the two rollout modes, trains for 20 updates, resumes for five and downloads the checkpoint and timings.

Rust executes full Reg M-D rules on the host. The actor and learner run on the selected JAX device. Each decision still requires a host synchronization for the Rust action. The optional M5 experiment below runs a restricted matchup separately.

The CPU development check `python scripts/check_tpu_lowering.py` uses [JAX cross-platform export](https://docs.jax.dev/en/latest/export/export.html) with JAX 0.12.2. Selection, direct-damage simulation, queue refill, packed inference, trajectory assembly and the complete R-NaD update all lowered to TPU StableHLO. TPU compilation, available memory, numerical behavior and throughput still need verification on both chip generations. Use `--require-tpu` to catch CPU fallback. Keep model, environment count, horizon and buffer count fixed while comparing staging modes.

```sh
python scripts/benchmark_lanes.py --lanes 128 --require-tpu
python scripts/benchmark_device_battles.py --games 8192 --lanes 512 --verify 64 --repeats 5 --require-tpu
for staging in host device; do
  python scripts/benchmark_training.py --envs 128 --horizon 8 --width 32 --updates 20 --buffers 2 --rollout-staging "$staging" --require-tpu
done
```

### M4 and M5 measurements

Development measurements used JAX 0.12.2 on Windows x86-64, Ryzen 7 9700X. Both 16- and 128-lane selection replayed all 31,090 Rust decisions and the padded tail. The TPU selection path widens packed words to uint32. The action space remains 16.

For M5, 64 fixed-pair games matched Rust on 1,226 decisions. The queue initializes preview and both RNG streams per game, stores results by original ID and uses prefix ranks to assign waiting games to freed lanes. The working width stays fixed. The preview pool and results still scale with total games. In both queue modes every winner, decision count and invalid flag matched the original resident kernel for all 8,192 seeds.

| Restricted direct damage | Rounds after preview | Active lanes | Median synchronized call | Games/s |
| --- | ---: | ---: | ---: | ---: |
| All 8,192 games resident together | 31 | 58.5% | 31.84 ms | 257,252 |
| 512 lanes, wait for each wave | 463 | 62.7% | 64.01 ms | 127,979 |
| 512 lanes, refill on completion | 306 | 94.8% | 45.45 ms | 180,249 |

Five timed repetitions followed warm-up. The 18.56 ms difference at width 512 includes both scheduling cost and the work saved by earlier refill. The benchmark also times input placement and result retrieval separately. CPU timings do not estimate accelerator bandwidth. These restricted rates are excluded from the full-game target.

### M6 measurements

`--rollout-staging device` packs each slot's public observations into one int32 array with lossless float bitcasts. It retains the actor inputs, policy actions and log probabilities on device. Only environment actions return to Rust per slot step. The next sample resets recurrent state using the previous terminal flags. Privileged observations, rewards and termination flags still upload once per rollout. The packed frames consume device memory proportional to horizon and batch size.

The following are medians of three alternating host/device runs with the parameters above on CPU, including dual encoding. Some runs shared the host with validation work. Both modes completed 897 games per timed run and ended at the same loss (0.310395). The CPU tests compare each tensor and the next random key over three rollouts with one or two buffers, including an uneven split.

| Staging | Rollout env steps/s | Learner ms/update | End-to-end env steps/s | Updates/s |
| --- | ---: | ---: | ---: | ---: |
| Host | 9,030 | 712.6 | 1,239 | 1.210 |
| Device | 10,399 | 737.4 | 1,225 | 1.196 |

Collection improved by 15.2% on this machine. The learner dominated runtime and the end-to-end ranges overlap. Host staging remains the default. The next measurement is to repeat the comparison on each TPU with one and two buffers, then scale the batch while recording memory and synchronized update time.

## Reproduction

Run from the repository root. Use the same toolchain and CPU profile for comparisons. Alternate baseline and candidate binaries and report medians. Diagnostic builds do not count toward the target.

```sh
cargo build --release --example throughput
target/release/examples/throughput 1000000 outcome
target/release/examples/throughput 1000000 headless
PYO3_PYTHON="$PWD/.venv/bin/python" scripts/build_throughput.sh --python
target/throughput/throughput 1000000 outcome
target/throughput/throughput 1000000 headless
.venv/bin/python scripts/benchmark_training.py
```

The pre-M1 reference is 500292 P1 wins, 499708 P2 wins, 0 draws, 18138097 turns and 23462880 decisions. Aggregate agreement alone cannot establish parity. Run the Rust tests, Python singles differential tests and a per-step comparison on fixed seeds before accepting changes.

## 2026-12-27 checkpoint

The following rates are the medians of three one-million-game runs per build on a Ryzen 7 5800H with 16 Rayon threads. The Rust binaries were alternated. Both used host CPU instructions and profile-guided optimization. The ranges overlap, so hardware load and temperature limit how precisely these results predict a sustained speedup.

| Path | Before M1, games/s | After M3, games/s | After M3 range |
| --- | ---: | ---: | ---: |
| Rust outcome | 201,820 | 249,142 | 222,781–251,416 |
| Rust with two trackers | 148,299 | 153,699 | 138,023–160,544 |
| Python `simulate_random` | — | 259,944 | 243,200–261,525 |

The Python run used a separately profiled extension, the same teams and 16 live environments. It includes one call into Rust and the return of aggregate counts. These rates exclude model inference and observation encoding. The 400,000 and 1,000,000 games/s targets remain open.

### M0–M3 implemented

- On this x86-64 build a move slot went from 16 to 6 bytes, and a Pokémon from 576 to 448 bytes. A side grew from 104 to 160 bytes because it now owns the singles Transform backup. The outcome engine occupies 672 bytes inline versus 13,576 bytes for the previous shared engine. These sizes exclude heap-backed arrays.
- The allocation diagnostic counted 154 requests for 10,000 complete outcome games with one worker, including chunk initialization. The original measurement was 413,056 requests. Uncommon rules can still allocate.
- The new and previous extension produced matching checksums of both observation buffers for 1,200 batches of 128 environments (6,496 completed games). All nine Rust tests passed in portable and native builds. All 18 singles tests passed on the rebuilt Python extension.
- An extended 200-seed Showdown comparison with tracking enabled passed 193 games on both builds. Seeds 2048, 2095 and 2158 diverged in battle RNG. Seeds 2036, 2042, 2070 and 2163 differed in player observations. Each mismatch reproduced at the same step with the same values on the previous extension. The M5 follow-up above covers all seven regressions.

### M4–M5 prototype

`scripts/benchmark_lanes.py` packs legal masks and policy ranks in blocks of 16 and selects the rank-th set bit in four fixed passes. Both XLA CPU and CUDA replayed 31,090 battle decisions exactly. CPU code generation was checked for AVX2 vector instructions. One 50-iteration CUDA run took 117 µs per synchronized resident call and 1,375 µs with host packing and round-trip transfer. These timings include dispatch. This prototype covers selection only. The Rust engine still owns the complete battle, and uses BMI2 selection on supported native builds. A GPU battle port would need to keep state resident across turns and handle fainting, pivot switches and variable episode lengths.

### M6 measured

With 128 environments, horizon 8, width 32, one layer and 20 timed updates on an RTX 3060 Laptop GPU, JAX 0.12.1 measured 4,686 training environment steps/s with one buffer and 4,794 with two. Different buffer counts use different episode streams. This small gap is insufficient to establish an optimal setting. These measurements used `XLA_FLAGS=--xla_gpu_autotune_level=0` because default autotuning logged XLA layout check failures while completing the run. No global JAX settings were changed.

### Additional checks

Use a CUDA-enabled Python environment for the last two commands. Run after installing the current extension. JAX CPU training also works without CUDA.

```sh
RAYON_NUM_THREADS=1 cargo run --release --example rollout_allocations
cargo test --lib
python -m pytest -q tests/test_singles_63.py
python scripts/fuzz_parity.py --games 200 --seed 2000 --check-tracker --workers 4
JAX_PLATFORMS=cpu python scripts/benchmark_lanes.py
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/benchmark_lanes.py
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_autotune_level=0 python scripts/benchmark_training.py --envs 128 --horizon 8 --width 32 --updates 20 --buffers 2
```

### Compiler profile sensitivity

LLVM partially ignored one multithreaded profile for the tracked legal-mask function. A one-worker profile eliminated the warning. Two alternating 500,000-game runs per profile showed no consistent gain across modes. The measured million-game binaries retain the multithreaded profiles. To train with one worker, prefix the build script with `RAYON_NUM_THREADS=1` and run the resulting binaries separately with the normal thread count.

### Rust API changes

`MoveSlot.move_idx` is a `u16`. Use `MoveSlot::index()` to index the dex. The reason for termination is an `Option<&'static str>`. The Transform backup lives in `SideState`, so use `SideState::clear_volatiles_on_switch_out(mon_id)` for switch cleanup. The Python step and observation interfaces keep their previous shapes.
