#!/usr/bin/env bash
set -uo pipefail
export VLLM_HCU_QSA_FUSED_PREPARE=flash_attn
export VLLM_HCU_QSA_PAD_G12=1
export VLLM_HCU_QWEN4_W8A8_QSA=1
export VLLM_SERVER_DEV_MODE=1
export VLLM_HCU_QSA_GATE_LIB=/root/.local/lib/vllm-hcu/libqsa_gate_v1.so
export VLLM_HCU_FAST_QSA_SELECT_LIB=/root/.local/lib/vllm-hcu/libfast_qsa_select_v1.so
export VLLM_HCU_FAST_METADATA_LIB=/root/.local/lib/vllm-hcu/libfast_metadata_v1.so
export VLLM_HCU_SKINNY_LM_HEAD_LIB=/root/.local/lib/vllm-hcu/libskinny_lm_head_v1.so
export VLLM_HCU_GDN_CK_LIBRARY=/root/.local/lib/vllm-hcu/libgdn_ck_v1.so
export VLLM_HCU_GDN_PREFILL_BACKEND=hcu-ck
export VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1
export VLLM_HCU_GDN_CHECKPOINT_BACKEND=auto
export VLLM_HCU_QWEN4_FUSED_QSA_GATE=1
export VLLM_HCU_FAST_QSA_SELECT=1
export VLLM_HCU_FAST_METADATA=0
export VLLM_HCU_SKINNY_LM_HEAD=1
export HCU_QWEN4_GFX936_QSA_TOP512_HIP=1
export HCU_QWEN4_QSA_TOP512_MIN_ROWS=1
export HCU_QWEN4_QSA_TOP512_MIN_COLUMNS=1024
export HCU_QWEN4_QSA_TOP512_MAX_COLUMNS=16384
export VLLM_HCU_PLE_PREFETCH_STREAM=0
export VLLM_HCU_QWEN4_MTP_LOCAL_ARGMAX=0
export HIP_VISIBLE_DEVICES=7
cd /pod/workspace/qwen4/models

export VLLM_HCU_QWEN4_DMTP=1
export VLLM_HCU_DMTP_FP8_ATTN=1
export VLLM_HCU_QWEN4_DMTP_KV_DTYPE=fp8_e5m2

vllm serve /model/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors-ple-mtp \
  --served-model-name Qwen4-35B-A3B-GPTQ-W4A8 \
  --host 127.0.0.1 --port 38272 \
  --tokenizer-mode qwen4 --trust-remote-code \
  --enable-prefix-caching --gpu-memory-utilization 0.93 \
  --tensor-parallel-size 1 \
  --numa-bind \
  --disable-flashinfer-autotune \
  --kv-cache-dtype fp8_e5m2 --attention-config.indexer_kv_dtype fp8 \
  --attention-backend FLASH_ATTN --moe-backend aiter \
  --speculative-config '{"method":"dflash","model":"Qwen4_35B_A3B_dmtp","num_speculative_tokens":3}' \
  --max-num-batched-tokens 8192 --max-num-seqs 128 \
  --safetensors-load-strategy eager \
  --engram-config '{"cpu_offload": true}' \
  --prefix-match-unit 32 --prefix-cache-retention-interval 2144 --enable-mamba-shared-prefix-checkpoint \
  --renderer-num-workers 1 \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128,132,136,140,144,148,152,156,160,164,168,172,176,180,184,188,192,196,200,204,208,212,216,220,224,228,232,236,240,244,248,252,256,320,384,512,640,768,896,1024,1280,1536,1792,2048,2176,2304,2432,2560,2688,2816,2944,3072,3200,3328,3456,3584,3712,3840,3968,4096,4224,4352,4480,4608,4736,4864,4992,5120,5248,5376,5504,5632,5760,5888,6016,6144,6272,6400,6528,6656,6784,6912,7040,7168,7296,7424,7552,7680,7808,7936,8064,8192],"max_cudagraph_capture_size":8192}'
