#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMMIT="$(tr -d '[:space:]' < "$ROOT/refsim/SHOWDOWN_COMMIT")"
DEST="${POKAX_SHOWDOWN:-$ROOT/third_party/pokemon-showdown}"

if [ ! -d "$DEST/.git" ]; then
  mkdir -p "$(dirname "$DEST")"
  git clone --filter=blob:none --depth=1 https://github.com/smogon/pokemon-showdown.git "$DEST"
fi

cd "$DEST"
if [ "$(git rev-parse HEAD)" != "$COMMIT" ]; then
  git fetch --quiet origin "$COMMIT" || git fetch --quiet origin
  git checkout --quiet --detach "$COMMIT"
fi

node build
echo "Showdown ready at $DEST ($(git rev-parse --short HEAD))"
