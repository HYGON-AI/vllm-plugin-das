#!/usr/bin/env bash
set -euo pipefail

export HCU_ADAPTER_HOST=vllm
export VLLM_PLUGINS=hcu_adapter
export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=hy4-ct-w4a8,hy4-vl,hy4-tp8
mode=${1-eager}
if (( $# )); then shift; fi
host=10.41.101.126
case "$mode" in
  eager)
    port=29328
    quant=hcu_hy4_tp8_w4a8
    arch=HYV4TP8VLForConditionalGeneration
    args=(--enforce-eager --max-model-len 135168 --max-num-batched-tokens 8192 --max-num-seqs 16)
    ;;
  cudagraph|dfly5)
    port=29329
    quant=hcu_hy4_tp8_graph_w4a8
    arch=HYV4TP8GraphVLForConditionalGeneration
    args=(--cudagraph-metrics --max-model-len 8192 --max-num-batched-tokens 2048 --max-num-seqs 8)
    sizes='[1,2,4,8]'
    if [[ "$mode" == dfly5 ]]; then
      host=127.0.0.1
      port=29339
      HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES+=,hy4-dfly
      sizes='[6,12,24,48]'
      args+=(--speculative-config '{"method":"dfly","num_speculative_tokens":5,"enforce_eager":true}')
    fi
    args+=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":'"$sizes"'}')
    ;;
  *)
    echo "Usage: $0 [eager|cudagraph|dfly5] [vllm options...]" >&2
    exit 2
    ;;
esac

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_HCU_USE_CUSTOM_OPS="${VLLM_HCU_USE_CUSTOM_OPS-1}"
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_HOST_IP=127.0.0.1
export NCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export GPU_MAX_HW_QUEUES=4
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
export TOKENIZERS_PARALLELISM=false

exec vllm serve /model_copy/Hy4-Channel-INT4-w4a8 \
  --served-model-name Hy4-Channel-INT4-w4a8 \
  --trust-remote-code \
  --dtype bfloat16 \
  --quantization "$quant" \
  --hf-overrides '{"architectures":["'"$arch"'"]}' \
  --host "$host" \
  --port "$port" \
  --tensor-parallel-size 8 \
  --moe-backend aiter \
  --attention-backend FLASHMLA_SPARSE \
  --kv-cache-dtype auto \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --default-chat-template-kwargs '{"reasoning_effort":"no_think"}' \
  --no-async-scheduling \
  "${args[@]}" "$@"
