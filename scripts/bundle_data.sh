#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/pokax/data/formats"
FORMATS="gen9championsbssregmd gen9championsbssregmdots"

mkdir -p "$OUT"
for f in $FORMATS; do
  node "$ROOT/refsim/export_format.js" "$f" > "$OUT/$f.json.tmp"
  mv "$OUT/$f.json.tmp" "$OUT/$f.json"
  echo "exported $f -> $OUT/$f.json"
done
