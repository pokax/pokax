"""Export a slim inference-only `actor` checkpoint from a full R-NaD `.npz`."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from pokax.common.constants import OBS_SCHEMA_VERSION
from pokax.rl.rnad import export_actor_checkpoint, load_actor_checkpoint


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="Source full R-NaD (or actor_only) .npz checkpoint")
    parser.add_argument("dst", type=Path, help="Destination slim actor_only .npz path")
    parser.add_argument(
        "--online",
        action="store_true",
        help="Export params/actor instead of params_target/actor",
    )
    parser.add_argument(
        "--no-schema-check",
        action="store_true",
        help="Skip obs_schema_version validation when exporting",
    )
    args = parser.parse_args()

    if not args.src.is_file():
        parser.error(f"Source checkpoint not found: {args.src}")

    require_schema = None if args.no_schema_check else OBS_SCHEMA_VERSION
    out = export_actor_checkpoint(
        args.src,
        args.dst,
        use_target=not args.online,
        require_schema_version=require_schema,
    )
    _, meta = load_actor_checkpoint(out, require_schema_version=require_schema)
    src_bytes = args.src.stat().st_size
    dst_bytes = out.stat().st_size
    ratio = src_bytes / dst_bytes if dst_bytes else 0.0
    report = {
        "src": str(args.src),
        "dst": str(out),
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "reduction_x": round(ratio, 2),
        "checkpoint_format": meta.get("checkpoint_format"),
        "obs_schema_version": meta.get("obs_schema_version"),
        "step": meta.get("step"),
        "sha256": _sha256(out),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
