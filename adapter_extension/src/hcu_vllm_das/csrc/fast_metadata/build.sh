#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEST="${1:-${HOME}/.local/lib/vllm-hcu/libfast_metadata_v1.so}"
mkdir -p "$(dirname "$DEST")"
/opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared \
  "$HERE/fast_metadata.hip" -o "${DEST}.tmp"
mv "${DEST}.tmp" "$DEST"
echo "built: $DEST"
