#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside a dedicated DTK container. All outputs must be fresh.
set -euo pipefail
umask 077
: "${DG:?local DeepGEMM git root}"
: "${FLASHMLA_SRC:?local FlashMLA git root}"
: "${LIGHTOP_ROOT:?local LightOp git root}"
: "${BUILD:?new work directory outside the plugin repository}"
: "${DEVICE:?one free physical HCU for kernel checks}"
: "${VARIANT:=rpc}"
t=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$t/../../.." && pwd -P)
[[ $DEVICE =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Select one physical device" >&2; exit 2; }
if ! python3 -B "$t/prepare.py" --list-variants | grep -Fx -- "$VARIANT" >/dev/null; then
    echo "Unknown VARIANT" >&2
    exit 2
fi
DG=$(realpath -e "$DG")
FLASHMLA_SRC=$(realpath -e "$FLASHMLA_SRC")
LIGHTOP_ROOT=$(realpath -e "$LIGHTOP_ROOT")
BUILD=$(realpath -m "$BUILD")
for root in "$repo" "$DG" "$FLASHMLA_SRC" "$LIGHTOP_ROOT"; do
    [[ "$BUILD/" != "$root/"* ]] || { echo "Build outside the source trees" >&2; exit 2; }
done
mkdir -- "$BUILD"
cd "$repo"
export OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES="$DEVICE" PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR="$BUILD/triton"
python3 -B "$t/base/check_env.py"
python3 -B "$t/prepare.py" "$BUILD/plugin" --variant "$VARIANT"
python3 -B "$t/mls/build.py" --deepgemm "$DG" --out "$BUILD/mls"
python3 -B "$t/resident/build.py" "$BUILD/resident" --compile --flashmla "$FLASHMLA_SRC" --aicc "$(command -v aicc)"
python3 -B -u "$t/resident/bench.py" "$BUILD/resident" "$BUILD/resident.json" --rows 5455 10208 --repeat 12 --loops 2
python3 -B -u "$t/mqa/reproduce_mqa.py" --src "$BUILD/plugin" --deepgemm-root "$DG" --work-dir "$BUILD/mqa"
python3 -B -u "$t/topk/reproduce_topk.py" --src "$BUILD/mqa/src" --lightop-root "$LIGHTOP_ROOT" --work-dir "$BUILD/topk"
printf 'Operator checks complete. Use --src %s with --variant %s\n' "$BUILD/topk/src" "$VARIANT"
