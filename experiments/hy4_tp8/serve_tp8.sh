#!/usr/bin/env bash
set -euo pipefail

export HCU_ADAPTER_HOST=vllm
export VLLM_PLUGINS=hcu_adapter
required_capabilities=hy4-ct-w4a8,hy4-vl,hy4-tp8
dfly_method_re='"method"[[:space:]]*:[[:space:]]*"dfly"'
for ((index=1; index <= $#; index++)); do
  option="${!index}"
  case "$option" in
    --speculative-config|-sc|--speculative_config)
      next=$((index + 1))
      value="${!next-}"
      ;;
    --speculative-config=*) value="${option#*=}" ;;
    --speculative_config=*) value="${option#*=}" ;;
    --speculative-config.method|--speculative_config.method)
      next=$((index + 1))
      value="${!next-}"
      ;;
    --speculative-config.method=*|--speculative_config.method=*) value="${option#*=}" ;;
    *) continue ;;
  esac
  if [[ "$value" =~ $dfly_method_re || "$value" == dfly ]]; then
    required_capabilities+=,hy4-dfly
    break
  fi
done
export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES="$required_capabilities"
export HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS=das_hcu_hy4_tp8
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_HCU_USE_CUSTOM_OPS="${VLLM_HCU_USE_CUSTOM_OPS-1}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
export GPU_MAX_HW_QUEUES=4
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
export TOKENIZERS_PARALLELISM=false

exec vllm serve /model_copy/Hy4-Channel-INT4-w4a8 \
  --served-model-name Hy4-Channel-INT4-w4a8 \
  --trust-remote-code \
  --dtype bfloat16 \
  --quantization hcu_hy4_tp8_w4a8 \
  --tensor-parallel-size 8 \
  --moe-backend aiter \
  --attention-backend FLASHMLA_SPARSE \
  --max-model-len 8192 --max-num-batched-tokens 2048 --max-num-seqs 8 \
  --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --default-chat-template-kwargs '{"reasoning_effort":"no_think"}' \
  --no-async-scheduling \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  "$@"
