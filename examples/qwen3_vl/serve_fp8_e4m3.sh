#!/usr/bin/env bash
set -euo pipefail

# Run inside zb_shaobo_bu_20261208 with the matching plugin/FA candidate.
cd "${WORK_DIR:-/home/qwen_smoke/qwen_3_vl_8b_exp_17_bs64}"
unset VLLM_HCU_NATIVE128_SEPARATE_KV PYTORCH_CUDA_ALLOC_CONF
export VLLM_HCU_USE_FLASH_ATTN=1
export VLLM_HCU_USE_FLASH_ATTN_VARLEN=0
export VLLM_HCU_USE_FLASH_ATTN_UNIFIED=0
export TRITON_DISABLE_EBARRIER=1
export TORCH_BLAS_PREFER_HIPBLASLT=0
export DISABLE_ADDMM_CUDA_LT=1
export LD_LIBRARY_PATH="${RUNTIME_LIB_DIR:-/home/qwen_smoke/whl/1207/runtime-lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# FP8 uses 32 GiB here, preserving roughly the token capacity of 64 GiB BF16.
exec vllm serve "${MODEL:-/data1/models/Qwen3-VL-8B-Instruct}" \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --kv-cache-dtype fp8_e4m3 \
  --gpu-memory-utilization 0.80 \
  --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES:-34359738368}" \
  --safetensors-load-strategy prefetch \
  --gemm-backend BOLT_GEEM \
  --attention-backend FLASH_ATTN \
  --mm-encoder-attn-backend FLASH_ATTN \
  --block-size 128 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --no-enable-prefix-caching \
  --mm-processor-kwargs '{"max_pixels":200704}' \
  --max-num-batched-tokens 16384 \
  --disable-chunked-mm-input \
  --max-num-seqs 256 \
  --skip-mm-profiling \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-8010}" \
  "$@"
