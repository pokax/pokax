# Contributing to `pokax/pokax`

This repository follows the shared **`pokax` organization standards** defined in [`pokax/.github/STANDARDS.md`](https://github.com/pokax/.github/blob/main/STANDARDS.md) (Conventional Commits, `rustfmt`, `clippy -D warnings`, `ruff`, Husky + Commitlint hooks, and reusable org CI + standards drift check).

## Local Setup

```bash
git submodule update --init --recursive
npm install
```

- `pre-commit`: `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `ruff check .`
- `commit-msg`: `commitlint --edit "$1"`
- `pre-push`: `cargo test`, `cargo test -p pkai`

## Recommended Commit Scopes

`engine`, `tracker`, `encode`, `physics`, `dex`, `bridge`, `jax`, `pkai`, `tests`, `submodule`, `ci`

## Repository-Specific Rules

- **Upstream protocol first**: Protocol changes belong in [`pokax/pkai`](https://github.com/pokax/pkai) first; bump the `crates/pkai` submodule pointer here after upstream CI passes.
- **Parity & honesty gate**: Never weaken Pokémon Showdown differential checks or hide unsupported moves/items/abilities in `rust/src/dex.rs`.
- **Pre-PR battle verification**:
  ```bash
  maturin develop --release
  pytest -v
  python scripts/verify_parity.py --games 50
  python scripts/fuzz_parity.py --games 50 --seed 2000
  ```
