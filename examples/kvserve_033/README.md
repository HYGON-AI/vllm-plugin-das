# Qwen4 KVServe MixHQ4 on vLLM 0.33 (experimental)

This is a lossy **Mooncake Store** format, not a model weight format, an
attention kernel, or a smaller GPU KV pool. Select it explicitly via Core's
external connector API. No Core file edits, startup patches or default changes.
Do not run the v0.28 patch scripts.

Supported geometry: gfx936, one GPU, Qwen4-35B-A3B GPTQ W4A8, E5M2 main KV,
BLNHC, 1120 tokens per block, 10 target QSA layers plus one MTP layer. The
Store layout is one shared allocation. Only the QSA group's dense suffix
is compressed. The 788,480-byte index prefix, recurrent and PLE groups stay
raw. Source and destination must use the same build, model and layout. Use a
fresh master or a distinct cache_prefix per checkpoint revision. The connector
prefixes the native Store namespace with kvserve-q4-e5m2-mixhq4-v1:.
Do not mix it with direct MooncakeConnector wire compression or HiSparse.

Per layer, split each 256-D K and V head into two 128-D vectors, use BF16
Hadamard with unit signs, then independently quantize each K or V token row
using MixHQ4. The row cap is 1024, so a page uses 512 + 512 + 96 tokens.
Each frame holds the P1 header, packed codes, BF16 minima and steps. The
receiver verifies the size and headers before P1 decode. The Store worker
serializes staging across send/receive threads; eight slabs need 51,255,424
bytes of persistent device scratch, plus temporaries. The native Store still
reports logical transfer lengths in some metrics. Use the tier summary's
returned bytes and the KVServe page log to measure actual reads.

## Reproduce on a dedicated node

Run from this Plugin checkout in a matching HCU vLLM 0.33 image with the
Adapter, RDMA-capable Mooncake Store and the model already installed. The
optional external operator build is pinned to the tested revision. The
scripts below run against a disposable local master and loopback dev server.

~~~bash
export HIP_VISIBLE_DEVICES=2 CUDA_VISIBLE_DEVICES=2 PYTORCH_ROCM_ARCH=gfx936
python -m pip install --no-deps --no-build-isolation ./adapter_extension
work=$(mktemp -d)
git clone https://github.com/Liuzedooong/kvserve-dcu-release.git "$work/kvserve"
git -C "$work/kvserve" checkout --detach 1b32824c0b031c1085bd039894075bd7a677f25e
export KVSERVE_DCU_NATIVE_DIR="$work/native"
python "$work/kvserve/kvserve/operators/team/operators/build_runtime.py" --out "$KVSERVE_DCU_NATIVE_DIR"
export PYTHONPATH="$work/kvserve/vllm-performance/src:${PYTHONPATH:-}"
export MOONCAKE_CONFIG_PATH="$work/mem.json"
cat > "$MOONCAKE_CONFIG_PATH" <<'JSON'
{"mode":"embedded","metadata_server":"P2PHANDSHAKE","master_server_address":"127.0.0.1:49740","global_segment_size":4294967296,"local_buffer_size":1073741824,"protocol":"rdma","device_name":"","enable_offload":false}
JSON
mooncake_master --rpc_address=127.0.0.1 --rpc_port=49740 --metrics_host=127.0.0.1 --metrics_port=49741 --rpc_thread_num=4 > "$work/master.log" 2>&1 &
master_pid=$!
# After the master is serving:
python -m pytest -q tests/vllm033/test_kvserve_store.py
python examples/kvserve_033/check_store.py
~~~

Run the two arms sequentially, stopping each dedicated server after its client
finishes. Keep the master running. Use a fresh master for a new comparison.

~~~bash
export VLLM_SERVER_DEV_MODE=1 OMP_NUM_THREADS=4 PYTHONHASHSEED=0
export VLLM_MOONCAKE_STORE_TIER_LOG=1
export VLLM_RPC_BASE_PATH=$(mktemp -d)
config='{"kv_connector":"KVServeStoreConnector","kv_connector_module_path":"hcu_vllm_das.kvserve_store","kv_role":"kv_both"}'
port=49744
# For the control replace both variables with:
# config='{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}'
# port=49743
vllm serve /model/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors --host 127.0.0.1 --port "$port" --enable-prefix-caching --kv-transfer-config "$config" \
  --tokenizer-mode qwen4 --limit-mm-per-prompt '{"image":1,"video":0}' --trust-remote-code \
  --gpu-memory-utilization 0.87 --tensor-parallel-size 1 --max-model-len 32768 \
  --disable-flashinfer-autotune --kv-cache-dtype fp8_e5m2 --mamba-ssm-cache-dtype bfloat16 \
  --attention-config.indexer_kv_dtype fp8 --attention-backend FLASH_ATTN --moe-backend aiter \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --max-num-batched-tokens 8192 --max-num-seqs 64 --safetensors-load-strategy eager \
  --engram-config '{"cpu_offload":true}' --num-gpu-blocks-override 2424
~~~

From a second terminal in the checkout, after /health returns 200:

~~~bash
python examples/kvserve_033/bench_store.py 49744  # use 49743 for control
~~~

The client resets **only local** prefix cache on a dedicated test server.
Seed 9120 is warmup. Seeds 9130 and 9140 measure BS1 and BS8 with independent
16,384-token prompts, forced 128-token outputs and temperature zero. Compare
cold, GPU hit and Store restore separately. Check the external token counter:
a local hit or recomputation is not evidence of a successful restore. Stop the
test master after the final server exits (kill -TERM "$master_pid").
