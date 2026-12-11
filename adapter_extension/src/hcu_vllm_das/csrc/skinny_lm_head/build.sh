#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEST="${1:-${HOME}/.local/lib/vllm-hcu/libskinny_lm_head_v1.so}"
mkdir -p "$(dirname "$DEST")"
/opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared \
  "$HERE/skinny_lm_head.hip" -o "${DEST}.tmp"
mv "${DEST}.tmp" "$DEST"
echo "built: $DEST"
