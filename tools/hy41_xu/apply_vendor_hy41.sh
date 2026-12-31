#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SRC=${HY41_XU_VENDOR_ROOT:-$ROOT/vendor/hy41_xu}
DST=${HY41_XU_RUNTIME_ROOT:-$ROOT/adapter_extension/src}
MODE=${1:-dry-run}
[[ -d "$SRC/adapter_extension/src" ]] || { echo "missing vendor source: $SRC" >&2; exit 2; }
if [[ "$MODE" == dry-run ]]; then
  echo "would overlay $SRC/adapter_extension/src -> $DST"
  diff -qr "$SRC/adapter_extension/src" "$DST" || true
  echo "required runtime mounts are in HY41_MIGRATION_MANIFEST.json"
  exit 0
fi
[[ "$MODE" == apply ]] || { echo "usage: $0 [dry-run|apply]" >&2; exit 2; }
mkdir -p "$DST"
backup="$ROOT/.hy41_xu_backup_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$backup"
cp -a "$DST" "$backup/adapter_extension_src"
rsync -a --exclude='__pycache__' --exclude='*.pyc' "$SRC/adapter_extension/src/" "$DST/"
echo "applied HY4.1 Xu adapter to $DST"
echo "rollback copy: $backup/adapter_extension_src"
