#!/usr/bin/env bash
# Execute in an isolated process on a single explicitly reserved card.
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export FP8_GOLDEN_DIR
FP8_GOLDEN_DIR=$(mktemp -d "${TMPDIR:-/tmp}/hy4-fp8-gold.XXXXXXXX")
trap 'rm -f -- "$FP8_GOLDEN_DIR"/*.pt; rmdir "$FP8_GOLDEN_DIR"' EXIT
unset FLASH_MLA_FP8_FIXED_SPLITS FLASH_MLA_FP8_KERNEL FLASH_MLA_FP8_DISABLE_FIXED_SPLIT FLASH_MLA_FP8_SPLIT_POLICY
export FLASH_MLA_FP8_SPLIT_LOG=1
for cfg in gold ${FP8_CONFIGS:-split1 split2 split4 generic gpf hs8 dynamic}; do
  (
    export FP8_SETTING="$cfg"
    case $cfg in
     gold|again) ;;
     split*) export FLASH_MLA_FP8_FIXED_SPLITS="${cfg#split}" ;;
     dynamic) export FLASH_MLA_FP8_DISABLE_FIXED_SPLIT=1 ;;
     generic|gpf|hs8) export FLASH_MLA_FP8_KERNEL="$cfg" ;;
     *) echo "Unsupported scan setting $cfg"; exit 1;;
    esac
    echo "== $cfg =="
    python3 -Bu tune_fp8.py "$@"
  ) || { echo "SKIP unsupported/failed $cfg"; if [[ "$cfg" == gold ]]; then exit 1; fi; }
done
