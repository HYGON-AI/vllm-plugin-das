#!/usr/bin/env bash
set -euo pipefail
card=${1:?Pass one free gfx936 device ID}
[[ $card =~ ^[0-9]+$ ]] || exit 2
export HIP_VISIBLE_DEVICES="$card" CUDA_VISIBLE_DEVICES="$card"
export VLLM_ENGINE_READY_TIMEOUT_S=3600
ROCBLAS_TENSILE_LIBPATH=$(realpath -e "${2:?Pass tuned library_gpu5 directory}")
export ROCBLAS_TENSILE_LIBPATH
here=$(cd "$(dirname "$0")" && pwd)
(cd "$ROCBLAS_TENSILE_LIBPATH" && sha256sum -c "$here/rocblas.sha256")
unset PYTHONPATH DAS_DMTP_LOCAL_BOUNDARY
export LAB_GDN28=1
export VLLM_SERVER_DEV_MODE=1
export VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1
export VLLM_HCU_QSA_FUSED_PREPARE=flash_attn
export VLLM_HCU_QWEN4_HC_TP1=boltops
export VLLM_HCU_PLE_PREFETCH_STREAM=1
export VLLM_HCU_DPEP_ACT_QUANT=1
exec python "$(command -v vllm)" serve /model/Qwen4-35B-A3B-w8a8-compressed-tensors-ple-mtp \
  --moe-backend aiter \
  --gdn-prefill-backend hcu-aiter \
  --host 127.0.0.1 --port 29887 \
  --served-model-name qwen4 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --trust-remote-code \
  --engram-config.cpu_offload=true \
  --kv-cache-dtype fp8_e5m2 \
  --max-model-len 262144 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 16384 \
  --enable-prefix-caching \
  --speculative-config '{"method":"dflash","model":"/data/models/Qwen4_35B_A3B_dmtp","num_speculative_tokens":3}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128,132,136,140,144,148,152,156,160,164,168,172,176,180,184,188,192,196,200,204,208,212,216,220,224,228,232,236,240,244,248,252,256,320,384,512,640,768,896,1024,1280,1536,1792,2048],"max_cudagraph_capture_size":2048}' \
  --gpu-memory-utilization 0.95
