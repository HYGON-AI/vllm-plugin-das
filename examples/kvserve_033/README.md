# KVServe MixHQ4 for Qwen4 W4A8 with DMTP3

This ports the Mooncake Store connector from [#690](https://github.com/HYGON-AI/vllm-plugin-das/pull/690) and the Qwen4 CT expert dispatch from [#664](https://github.com/HYGON-AI/vllm-plugin-das/pull/664) to the 0.33 project branch.
The tested model uses packed INT4 expert weights, INT8 token activations, CPU Engram embeddings and a separate three-token DFlash draft. Select AITER explicitly on a single gfx936. Dense projections and unrelated expert formats keep their Core quantization dispatch.

Only external Store values use the lossy codec. The device pool still contains E5M2 KV.
For a 2176-token BLHNC page, 11 BF16 indexers occupy 1,531,904 bytes. The 10 target, one MTP and five draft attention layers each contain two heads of 512 bytes per token. Each layer uses four 512-token frames and a 128-token tail. The wire value occupies 19,637,504 bytes instead of 37,183,488. The three state groups bypass the codec. Two staging buffers of 16 wire pages each require about 599 MiB more device memory. Allow space for these buffers during graph capture.

The original 1120-token BLNHC format has 11 attention layers. The loader checks layer count, storage offsets, dtype, strides and allocation size before use. Dense full-attention support in the port has a separate layout check. HiSparse host KV and multi-rank setups are excluded. Use an isolated Store instance per model and draft revision. Clear old entries when changing weights.

## Build in a matching DTK 26.10 image

Use Python 3.12, vLLM 0.33, HCU Adapter, AITER, BoltOPs, FlashAttention and RDMA-capable Mooncake. Build from the repository root.

```bash
HCU_BUILD_QWEN4_GFX936=1 python -m pip install --no-deps --no-build-isolation --no-cache-dir --force-reinstall ./adapter_extension
```

The gfx936 wheel includes the codec. No Python path or library path changes are required.

## Reproduce on a dedicated single GPU

Run the master and the server in separate shells. The development endpoints are for a loopback-only benchmark. Set the device to an available card.

```bash
mooncake_master --rpc_address=127.0.0.1 --rpc_port=28744 --metrics_port=28844 --rpc_thread_num=4
```

```bash
export HIP_VISIBLE_DEVICES=4
export CUDA_VISIBLE_DEVICES=4
export OMP_NUM_THREADS=4
export PYTHONHASHSEED=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export MOONCAKE_CONFIG_PATH="$PWD/kvserve-dmtp3.json"
cat > "$MOONCAKE_CONFIG_PATH" <<'JSON'
{"mode":"embedded","metadata_server":"P2PHANDSHAKE","master_server_address":"127.0.0.1:28744","global_segment_size":34359738368,"local_buffer_size":1073741824,"protocol":"rdma","device_name":"","enable_offload":false}
JSON
export VLLM_SERVER_DEV_MODE=1
export VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1
export VLLM_HCU_QSA_FUSED_PREPARE=flash_attn
export VLLM_HCU_QWEN4_HC_TP1=boltops
export VLLM_HCU_PLE_PREFETCH_STREAM=1
export VLLM_HCU_DPEP_ACT_QUANT=1
vllm serve /model/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors-ple-mtp \
  --moe-backend aiter \
  --gdn-prefill-backend hcu-aiter \
  --host 127.0.0.1 --port 28644 \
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
  --gpu-memory-utilization 0.95 --kv-transfer-config '{"kv_connector": "KVServeStoreConnector", "kv_role": "kv_both", "kv_connector_module_path": "hcu_vllm_das.kvserve_store"}'
```

For plain Mooncake replace the final transfer config with `--kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}'`. For device-only KV omit the entire transfer option. Restart with a fresh master between runs.

## Validate

```bash
python examples/kvserve_033/bench_store.py 28644 --batch 8 --input-len 16384 --output-len 128 --repeats 2
python examples/kvserve_033/check_recall.py 28644 --lines 620
```

The first single-request sequence warms the service. The batch uses new inputs, repeats without resetting, then clears only the device prefix cache before each replay. Check the source counters. A replay on a device-only server recomputes the prompt. Digest changes are diagnostics, not functional accuracy scores. The recall test verifies an eight-digit ID across 64 prompts after clearing the device cache and requires external hits.

With the serving process stopped and a dedicated master available, reuse its device and Mooncake environment to test 17 pages across two codec batches.

```bash
python examples/kvserve_033/check_store.py --tokens 2176
python examples/kvserve_033/check_store.py --tokens 1120
```
