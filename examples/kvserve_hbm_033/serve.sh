#!/usr/bin/env bash
# Usage: bash serve.sh fp8|mix|g128 DEVICE PORT
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
export HIP_VISIBLE_DEVICES="$2" CUDA_VISIBLE_DEVICES="$2"
export VLLM_SERVER_DEV_MODE=1 OMP_NUM_THREADS=4 PYTHONHASHSEED=0
port=$3
case "$1" in
  fp8)
    export PYTHONPATH="$source_dir/../../adapter_extension/src"
    kv=19327352832 ;;
  g128|mix)
    test -f plugin/hcu_vllm_das/attention/pages.so
    export KVSERVE_HBM_FORMAT="$1" KVSERVE_HCU_NATIVE_DIR="$PWD/native"
    export PYTHONPATH="$PWD/plugin"
    kv=15971909632 ;;
  *) exit 2 ;;
esac
exec vllm serve /model/qwen3/Qwen3-32B.w8a8 \
  --host 127.0.0.1 \
  --port "$port" \
  --enable-prefix-caching \
  --trust-remote-code \
  --gpu-memory-utilization 0.91 \
  --tensor-parallel-size 1 \
  --max-model-len 18432 \
  --kv-cache-dtype fp8_e5m2 \
  --attention-backend FLASH_ATTN \
  --block-size 64 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 12 \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,4,8,12]}' \
  --kv-cache-memory-bytes "$kv" \
  --safetensors-load-strategy eager
