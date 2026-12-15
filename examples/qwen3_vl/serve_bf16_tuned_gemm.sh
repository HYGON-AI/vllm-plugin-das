#!/usr/bin/env bash
# Experimental gfx946/96-CU BF16 route. The package defaults both flags to off.
set -euo pipefail
export VLLM_USE_NN=1
export VLLM_HCU_MLP_DOWN_SPLITK="${VLLM_HCU_MLP_DOWN_SPLITK:-1}"
export VLLM_HCU_ATTN_GEMM_TUNED="${VLLM_HCU_ATTN_GEMM_TUNED:-1}"
export TORCH_BLAS_PREFER_HIPBLASLT=0
export DISABLE_ADDMM_CUDA_LT=1
export VLLM_HCU_USE_FLASH_ATTN=1
export VLLM_HCU_USE_FLASH_ATTN_VARLEN=0
export VLLM_HCU_USE_FLASH_ATTN_UNIFIED=0
# A cached AOT restore stalled in qualification; start with a new cache by default.
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$(mktemp -d "${TMPDIR:-/tmp}/qwen3-vl-gemm.XXXXXX")}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$VLLM_CACHE_ROOT/triton}"
exec vllm serve "${MODEL:-/data1/models/Qwen3-VL-8B-Instruct}" \
  --trust-remote-code --tensor-parallel-size 1 --dtype bfloat16 \
  --kv-cache-dtype auto --gpu-memory-utilization 0.80 \
  --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES:-68719476736}" \
  --safetensors-load-strategy prefetch --gemm-backend AUTO \
  --attention-backend FLASH_ATTN --mm-encoder-attn-backend FLASH_ATTN \
  --block-size 128 --limit-mm-per-prompt '{"image":1,"video":0}' \
  --no-enable-prefix-caching --mm-processor-kwargs '{"max_pixels":200704}' \
  --max-num-batched-tokens 16384 --disable-chunked-mm-input \
  --max-num-seqs 256 --skip-mm-profiling \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-8010}" "$@"
