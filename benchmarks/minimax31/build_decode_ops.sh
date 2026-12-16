#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the six HiSparse modules and execution arena for the offline replay.
set -euo pipefail
root=$(cd "$(dirname "$0")"/../.. && pwd)
dest=${1:?Pass a fresh artifact directory}
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
dest=$(cd "$dest" && pwd)
mkdir "$dest/ops" "$dest/src" "$dest/tmp"
export PYTORCH_NVCC=aicc PYTORCH_ROCM_ARCH=gfx938 GPU_ARCHS=gfx938
export MAX_JOBS=${MAX_JOBS:-3} HCU_ADAPTER_HOST=none
export HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""

# Build in a copy because HIP conversion writes sibling files.
for component in hisparse_base hisparse_delta_swap hisparse_mirror_commit \
    hisparse_resident_20261121 hisparse_resident_fused_20261121 span_planner
do
    cp -R "$root/csrc/minimax31/$component" "$dest/src/"
    setup=setup.py
    if [[ "$component" == hisparse_base ]]; then setup=setup_hisparse.py; fi
    (cd "$dest/src/$component" && python "$setup" build_ext \
        --build-temp "$dest/tmp/$component" --build-lib "$dest/ops")
done
"${CXX:-g++}" -O3 -std=c++17 -shared -fPIC \
    "$root/benchmarks/decode/minimax31_execution_arena.cpp" \
    -o "$dest/ops/libminimax31_execution_arena_v1.so"
files=("$dest"/ops/*.so)
test "${#files[@]}" -eq 7
sha256sum "${files[@]}" > "$dest/ops/artifacts.sha256"
sha256sum -c "$dest/ops/artifacts.sha256"
