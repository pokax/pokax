"""Prepare a portable training snapshot including the pinned pkai source and generated data."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def package(dst: Path) -> None:
    required = [
        "Cargo.toml",
        "Cargo.lock",
        "LICENSE",
        "README.md",
        "pyproject.toml",
        "crates/pkai/Cargo.toml",
        "crates/pkai/LICENSE",
        "crates/pkai/README.md",
        "crates/pkai/src/lib.rs",
        "rust/tests/fixtures/mini_regmd_dex.json",
        "refsim/SHOWDOWN_COMMIT",
        "examples/train_jax_rnad.py",
        "pokax/data/formats/gen9championsbssregmd.json",
        "pokax/data/formats/gen9championsbssregmdots.json",
    ]
    paths = {ROOT / name for name in required}
    for pattern in (
        "rust/src/**/*.rs",
        "crates/pkai/src/**/*.rs",
        "pokax/**/*.py",
        "pokax/data/teams/regmd_*/*.txt",
        "scripts/benchmark*.py",
        "scripts/eval_checkpoint.py",
    ):
        paths.update(ROOT.glob(pattern))
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing {path}. Initialize submodules and build the format data first.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(dst, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(f"{len(paths)} training files in {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/pokax-colab.zip")
    package(parser.parse_args().out)
