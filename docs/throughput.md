# Complete battle throughput milestones

The target is one million completed Reg M-D singles battles per second on the Ryzen 7 5800H laptop. The intermediate CPU target is 400,000. These are engineering targets. Measure elapsed time through termination, including preview, forced switches, replacement teams and policy draws. Use the 20 sorted training teams, seed 42 and game IDs 0 through 999999. Report outcome-only and tracker-enabled results separately.

| Milestone | Deliverable | Acceptance check |
| --- | --- | --- |
| M0 | Reproducible baseline and R-NaD stage timings | Warm up JAX, synchronize outputs, report simulation, dual encoding, actor, collection, update and end-to-end rates |
| M1 | Compact per-Pokémon state and separate infrequent data | Measure sizes, validate index bounds and compare full seeded trajectories including RNG |
| M2 | Sparse residual dispatch | Skip inactive effect groups, preserve tie draws, order, Emergency Exit and Showdown parity |
| M3 | Allocation and event costs | Measure allocations per game, eliminate hot temporary allocations and compare specialized event sinks against all three modes |
| M4 | Batch layout and SIMD | Prototype AoSoA for independent lanes, check every lane against scalar execution, benchmark packing and divergence costs |
| M5 | GPU feasibility | Prototype a device-resident batch, verify per-step parity and measure transfer, compaction and kernel time before porting further rules |
| M6 | Integrated training | Recheck samples/s and full R-NaD updates/s at fixed model and batch sizes, including the cost of observation encoding |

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
- An extended 200-seed Showdown comparison with tracking enabled passed 193 games on both builds. Seeds 2048, 2095 and 2158 diverged in battle RNG. Seeds 2036, 2042, 2070 and 2163 differed in player observations. Each mismatch reproduced at the same step with the same values on the previous extension. Keep these as open parity issues.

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
