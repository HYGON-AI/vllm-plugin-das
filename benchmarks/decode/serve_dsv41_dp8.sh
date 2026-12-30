#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# DSV4.1 Flash W4A8, single-node DP8/EP8 Decode.
# Fixed low-concurrency benchmark profile. Pass the deployment's --kv-transfer-config and network options after MODEL.
set -euo pipefail
model=${1:?usage: serve_dsv41_dp8.sh MODEL [vllm serve options]}
shift

# HIP reads these at initialization. Keep overrides local to this launch.
export HIP_GRAPH_ACCUMULATE_DISPATCH=${HIP_GRAPH_ACCUMULATE_DISPATCH:-1}
export HIP_GRAPH_USE_CMD_CACHE=${HIP_GRAPH_USE_CMD_CACHE:-1}
export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-3}
export HCU_ADAPTER_HOST=vllm VLLM_USE_V2_MODEL_RUNNER=1
export HCU_DSV41_LL_SHARED_OVERLAP=${HCU_DSV41_LL_SHARED_OVERLAP:-aux}
export HCU_DSV41_SHARED_EXPERT_INT8_FUSION=${HCU_DSV41_SHARED_EXPERT_INT8_FUSION:-1}
export HCU_VLLM_MHC_MEGA=${HCU_VLLM_MHC_MEGA:-1} HCU_INT8_HIP_GEMM=${HCU_INT8_HIP_GEMM:-1}
export DEEPEP_ENABLE_LL_LAYERED_OPT=${DEEPEP_ENABLE_LL_LAYERED_OPT:-1}

exec vllm serve "$model" \
    --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel \
    --api-server-count 1 --renderer-num-workers 4 --numa-bind \
    --moe-backend deep_gemm --all2all-backend deepep_low_latency \
    --async-scheduling --cudagraph-metrics --compilation-config '{"cudagraph_mode":"FULL"}' \
    --cudagraph-capture-sizes 6 12 18 24 30 36 42 48 60 72 84 96 108 120 144 168 192 216 240 252 \
    --max-model-len 204800 --max-num-seqs 256 --block-size 64 --gpu-memory-utilization 0.85 \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":true}' \
    --speculative-config '{
        "method":"dspark", "num_speculative_tokens":5, "moe_backend":"deep_gemm",
        "draft_sample_method":"probabilistic", "rejection_sample_method":"block"
    }' \
    "$@"
