#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEST="${1:-${HOME}/.local/lib/vllm-hcu/libipc_agrs_v1.so}"
mkdir -p "$(dirname "$DEST")"
# Workers can share a cold cache. Publish only a complete library on this filesystem.
STAGE="$(mktemp -d "${DEST}.XXXXXX")"
trap 'rm -f -- "$STAGE/libipc_agrs_v1.so"; rmdir -- "$STAGE"' EXIT
"${HIPCC:-/opt/dtk/bin/hipcc}" -x hip --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared \
  "$HERE/ipc_agrs.hip" -o "$STAGE/libipc_agrs_v1.so"
mv -f -- "$STAGE/libipc_agrs_v1.so" "$DEST"
echo "built: $DEST"
