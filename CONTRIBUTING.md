# Contributing to `pokax/pokax`

This repository follows the shared **`pokax` organization engineering standards** (`rustfmt`, `clippy -D warnings`, `ruff`, Conventional Commits via Husky + Commitlint, and GitHub Actions CI).

## 1. Local Setup

```bash
# Initialize the standalone pkai protocol submodule
git submodule update --init --recursive

# Install Husky Git hooks + commitlint (requires Node.js >= 20)
npm install
```

| Hook | Runs | Purpose |
|---|---|---|
| `pre-commit` | `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `ruff check .` | Rust + Python formatting and zero-warning lints |
| `commit-msg` | `commitlint --edit "$1"` | Enforces Conventional Commits |
| `pre-push` | `cargo test` + `cargo test -p pkai` | Fast Rust verification before push |

## 2. Commit Convention

All commits must follow [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<optional-scope>): <short imperative summary>
```

- **Allowed types**: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`
- **Recommended scopes for `pokax`**: `engine`, `tracker`, `encode`, `physics`, `dex`, `bridge`, `jax`, `pkai`, `tests`, `submodule`, `ci`
- **Header length**: ≤ 100 characters

## 3. Parity & Honesty Gate

- Protocol changes belong in [`pokax/pkai`](https://github.com/pokax/pkai) first, then bump the `crates/pkai` submodule pointer here.
- Never weaken Showdown differential checks or hide unsupported moves/items/abilities in `rust/src/dex.rs`.
- Before opening a PR affecting battle logic or observations, run:

```bash
maturin develop --release
pytest -v
python scripts/verify_parity.py --games 50
python scripts/fuzz_parity.py --games 50 --seed 2000
```
