#!/usr/bin/env bash
# Build a host-specific complete-battle benchmark using profile-guided optimization.
set -euo pipefail
cd "$(dirname "$0")/.."
host=$(rustc -vV | sed -n 's/^host: //p')
profdata="$(rustc --print sysroot)/lib/rustlib/$host/bin/llvm-profdata"
if [[ ! -x "$profdata" ]]; then
    echo "Install the matching tool with rustup component add llvm-tools-preview" >&2
    exit 1
fi
export CARGO_TARGET_DIR="$PWD/target/throughput"
mkdir -p "$CARGO_TARGET_DIR"
profiles=$(mktemp -d "$CARGO_TARGET_DIR/profiles.XXXXXXXX")
bin="$CARGO_TARGET_DIR/$host/release/examples/throughput"
build=(cargo build --locked --release --target "$host" --example throughput)
flags="${RUSTFLAGS:-} -Ctarget-cpu=native"
RUSTFLAGS="$flags -Cprofile-generate=$profiles" "${build[@]}"
# Use disjoint training IDs so default benchmarks measure unseen games.
"$bin" 50000 outcome 100000000
"$bin" 50000 headless 100050000
"$profdata" merge -o "$profiles/merged.profdata" "$profiles"/*.profraw
RUSTFLAGS="$flags -Cprofile-use=$profiles/merged.profdata" "${build[@]}"
cp "$bin" "$CARGO_TARGET_DIR/throughput"
echo "Run target/throughput/throughput 1000000 outcome"

# Optional local Linux extension. Keep the installed module untouched.
if [[ "${1:-}" == --python ]]; then
    # PyO3 changes symbol identities. Train the extension itself in a fresh
    # interpreter so the existing installed module cannot affect the profile.
    py_build=(cargo build --locked --target "$host" --release --features python-module --lib)
    extension="$CARGO_TARGET_DIR/$host/release/libpokax.so"
    mkdir "$profiles/python"
    RUSTFLAGS="$flags -Cprofile-generate=$profiles" "${py_build[@]}"
    LLVM_PROFILE_FILE="$profiles/python/%m.profraw" "${PYO3_PYTHON:-python3}" - "$extension" <<'PYTHON'
import importlib.util
import sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("pokax._core", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

import pokax

teams = [p.read_text() for p in sorted(Path("pokax/data/teams/regmd_train").glob("*.txt"))]
env = pokax.make("champions_singles_regmd", team_pool=teams, num_envs=16)
print(env.simulate_random(50000, seed=42, first_game_id=100100000))
PYTHON
    "$profdata" merge -o "$profiles/python.profdata" "$profiles/python"/*.profraw
    RUSTFLAGS="$flags -Cprofile-use=$profiles/python.profdata" "${py_build[@]}"
    cp "$extension" "$CARGO_TARGET_DIR/_core.abi3.so"
    echo "Built target/throughput/_core.abi3.so"
fi
