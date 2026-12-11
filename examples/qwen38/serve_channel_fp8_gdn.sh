#!/usr/bin/env bash
set -euo pipefail

# Validated on gfx946 with the PR #624 plugin and DTK 27.04 packages.
cd "${WORK_DIR:-$PWD}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export VLLM_KV_CACHE_LAYOUT=HND
export TORCH_BLAS_PREFER_HIPBLASLT=0
export DISABLE_ADDMM_CUDA_LT=1
export TRITON_DISABLE_EBARRIER=1
export VLLM_HCU_USE_FLASH_ATTN=1
export VLLM_HCU_USE_FLASH_ATTN_VARLEN=0
export VLLM_HCU_USE_FLASH_ATTN_UNIFIED=0
export VLLM_HCU_GDN_DECODE_BACKEND=hcu-boltops

unset VLLM_HCU_ATTN_GEMM_TUNED VLLM_HCU_MLP_DOWN_SPLITK
unset VLLM_HCU_TEMP_BOLT_VISION_GEMM VLLM_HCU_TEMP_BOLT_784_1152_1152
unset SBARRIER_DTK LD_PRELOAD HSA_DISABLE_CACHE
unset AMD_SERIALIZE_KERNEL AMD_SERIALIZE_COPY
unset HIP_LAUNCH_BLOCKING CUDA_LAUNCH_BLOCKING HIP_WAIT_TYPE
unset ROCBLAS_DEBUG_GENERALITY ROCBLAS_LAYER ROCBLAS_DISABLE_HANDWRITTEN_KERNEL

exec vllm serve "${MODEL:-/data1/models/Qwen3.8-27B-Channel-FP8}" \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --kv-cache-dtype fp8_e4m3 \
  --attention-backend FLASH_ATTN \
  --block-size 128 \
  --mamba-ssm-cache-dtype float32 \
  --kv-cache-memory-bytes 68719476736 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-seqs 360 \
  --max-num-batched-tokens 16384 \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-30016}"
