#!/usr/bin/env bash
set -euo pipefail

export HCU_ADAPTER_HOST=vllm
workdir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$workdir:$workdir/..${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PLUGINS=hcu_adapter,hy4_tp8,hy4_tp8_graph
export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=hy4-ct-w4a8,hy4-vl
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
  --quantization hcu_hy4_tp8_graph_w4a8 \
  --hf-overrides '{"architectures":["HYV4TP8GraphVLForConditionalGeneration"]}' \
  --host 10.41.101.126 \
  --port 29329 \
  --tensor-parallel-size 8 \
  --moe-backend aiter \
  --attention-backend FLASHMLA_SPARSE \
  --kv-cache-dtype auto \
  --max-model-len 8192 \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --default-chat-template-kwargs '{"reasoning_effort":"no_think"}' \
  --no-async-scheduling \
  --cudagraph-metrics \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'
