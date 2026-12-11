#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-/root/.local/lib/vllm-hcu}"
mkdir -p "${OUT_DIR}"
OUT_SO="${OUT_DIR}/libfast_qsa_select_v1.so"
HIPCC="${HIPCC:-/opt/dtk/bin/hipcc}"
ARCH="${ARCH:-gfx936}"

"${HIPCC}" -O3 -fPIC -shared --offload-arch="${ARCH}" \
  -std=c++17 \
  "${SCRIPT_DIR}/fast_qsa_select.hip" \
  -o "${OUT_SO}"
ls -lh "${OUT_SO}"
