# KVServe MixHQ4 on vLLM 0.33 (experimental)

This is a lossy **Mooncake Store** format, not a model weight format, an
attention kernel, or a smaller GPU KV pool. Select it explicitly via Core's
external connector API. No Core file edits, startup patches or default changes.
Do not run the v0.28 patch scripts.

Admission uses the cache geometry, not a checkpoint name. Requires gfx936,
one GPU and E5M2 device KV. Two layouts are supported:

* Dense GQA/MHA: one group of full attention layers, tight LBHNC or LBNHC
  pages, separate layer regions of equal size, K and V head sizes divisible by
  128. No MLA, padding, split kernel blocks or aliased layers. Each contiguous
  128 values uses its own BF16 Hadamard transform and 4-bit quantizer. Each
  region has a 16-byte header followed by packed codes, minima and steps
  (68 bytes per 128 values). The connector gathers regions into one registered
  wire page per key in Core order; the page limit is 16 MiB. Qwen3-8B uses 36
  regions: 4,718,592 bytes become 2,507,328. Staging is 32 wire pages in total.
  Dense reads longer than 16 pages alternate between two eight-page banks
  within the existing receive allocation. A stream event fences each bank
  before RDMA reuses it. The receiver checks the accumulated header error
  once after the final decode, before returning any results.
* Hybrid QSA (Qwen4-35B-A3B GPTQ W4A8): BLNHC, 1120 tokens per block, 10 target QSA layers plus one MTP layer. The
Store layout is one shared allocation. Only the QSA group's dense suffix
is compressed. The 788,480-byte index prefix, recurrent and PLE groups stay
raw. Source and destination must use the same build, model and layout. Use a
fresh master or a distinct cache_prefix per checkpoint revision. The connector
prefixes the native Store namespace with kvserve-e5m2-mixhq4-v2:.
Do not mix it with direct MooncakeConnector wire compression or HiSparse.

For QSA, split each 256-D K and V head into two 128-D vectors, use BF16
Hadamard with unit signs, then independently quantize each K or V token row
using MixHQ4. The row cap is 1024, so a page uses 512 + 512 + 96 tokens.
Each frame holds the P1 header, packed codes, BF16 minima and steps. The
wire buffer includes a byte-for-byte copy of the index prefix so each slab
uses a single contiguous transfer. The receiver checks lengths before launch and validates headers in the same
kernel using only fixed offsets. The stream completes before the worker
can publish results or reuse buffers. Each direction has its own stream,
lock and 16-slab staging area (230,253,056 bytes combined plus two flags).
A read with at least eight QSA slabs overlaps decoding the first 75% with
loading the rest and any raw groups. The native Store still
reports logical transfer lengths in some metrics. Use the tier summary's
returned bytes and the KVServe page log to measure actual reads.

## Reproduce on a dedicated node

Run from this Plugin checkout in a matching HCU vLLM 0.33 image with the
Adapter, RDMA-capable Mooncake Store and the model already installed. The
fused HIP implementation follows the [KVServe P0/P1 reference](https://github.com/Liuzedooong/kvserve-dcu-release/tree/1b32824c0b031c1085bd039894075bd7a677f25e).
Build it separately for this optional connector. The
scripts below run against a disposable local master and loopback dev server.

~~~bash
export HIP_VISIBLE_DEVICES=2 CUDA_VISIBLE_DEVICES=2 PYTORCH_ROCM_ARCH=gfx936
python -m pip install --no-deps --no-build-isolation ./adapter_extension
work=$(mktemp -d)
export KVSERVE_DCU_NATIVE_DIR="$work/native"
mkdir -p "$KVSERVE_DCU_NATIVE_DIR"
hipcc -O3 -std=c++17 -shared -fPIC --offload-arch=gfx936 csrc/kvserve/mixhq4.hip -o "$KVSERVE_DCU_NATIVE_DIR/libq4.so"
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

Alternatively, for the dense GQA check, use the same setup, exports, port
and connector above. Use a fresh master with global_segment_size=17179869184
(16 GiB) for each accuracy run on either model.

~~~bash
vllm serve /model/Qwen3-8B --host 127.0.0.1 --port "$port" \
  --enable-prefix-caching --kv-transfer-config "$config" --trust-remote-code \
  --gpu-memory-utilization 0.84 --tensor-parallel-size 1 --max-model-len 12288 \
  --kv-cache-dtype fp8_e5m2 --attention-backend FLASH_ATTN --block-size 64 \
  --max-num-batched-tokens 8192 --max-num-seqs 64 --safetensors-load-strategy eager
~~~

Test prefix content, not just a successful transfer. This warms 64 independent
IDs, resets local cache and asks for the exact ID at the beginning of each
prefix. Report exact answers and exact-or-Markdown-bold answers separately.
Check that **64** load summaries show success, zero failures and the
expected external tokens (94,208 for Qwen3, 215,040 for Qwen4). Confirm zero
local hits. Use the correct port for your server.

~~~bash
python examples/kvserve_033/check_recall.py 49744 --lines 134  # Qwen3-8B
# For Qwen4 use --lines 370 instead.
~~~

## Qwen4 capacity and latency only

From a second terminal in the checkout, after /health returns 200:

~~~bash
python examples/kvserve_033/bench_store.py 49744  # use 49743 for control
# Same running server and Store; insert 16 more prefixes and revisit all 24.
python examples/kvserve_033/bench_store.py 49744 --rotate
~~~

The client resets **only local** prefix cache on a dedicated test server.
Seed 9120 is warmup. Seeds 9130 and 9140 measure BS1 and BS8 with independent
16,384-token prompts, forced 128-token outputs and temperature zero. Compare
cold, GPU hit and Store restore separately. Each measured seed runs eight
Store restores after the cold and local GPU runs. Compare medians per batch
size and report variation for the same workload. Check the external token counter:
a local hit or recomputation is not evidence of a successful restore. Stop the
test master after the final server exits (kill -TERM "$master_pid").

The rotation is a separate capacity test, not a full-hit latency test.
Discard its first two batches (inserts), then compare all six revisits,
including misses. Check computed tokens, external hits and local hits per
batch against the same 4 GiB Store budget.

## Optional FP8 prefix for dense attention

Set `KVTransferConfig.kv_connector_extra_config.kvserve_fp8_prefix_blocks`
to a nonnegative integer (default 0). For example, 4 with block size 64
keeps the first 256 tokens in the original E5M2 format in Mooncake, then
compresses later blocks. The cutoff uses absolute prompt positions, even
after partial GPU hits or deduplicated writes. This requires the rank-local
Store layout and a single dense group. Each positive cutoff has its own
cache namespace. Use the same block size and layout for all producers and
consumers. Shorter prefixes save no space. Mixed reads can require an extra
Store call. This is still lossy for later blocks; check accuracy per model.

Example for Qwen3-32B W8A8 on gfx936 with the master and library above:
set `global_segment_size` in the JSON to 25769803776 **before** startup.
For comparison replace the connector JSON with
`{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}` and
use a fresh master. The dev endpoints below are for loopback tests only.

~~~bash
export VLLM_SERVER_DEV_MODE=1 VLLM_MOONCAKE_STORE_TIER_LOG=1
export OMP_NUM_THREADS=4 PYTHONHASHSEED=0
export VLLM_RPC_BASE_PATH=$(mktemp -d)
vllm serve /model/qwen3/Qwen3-32B.w8a8 \
  --host 127.0.0.1 --port 49531 --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"KVServeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"kvserve_fp8_prefix_blocks":4},"kv_connector_module_path":"hcu_vllm_das.kvserve_store"}' \
  --trust-remote-code --gpu-memory-utilization 0.91 --tensor-parallel-size 1 \
  --max-model-len 18432 --kv-cache-dtype fp8_e5m2 --attention-backend FLASH_ATTN \
  --block-size 64 --max-num-batched-tokens 8192 --max-num-seqs 256 \
  --kv-cache-memory-bytes 19327352832 --safetensors-load-strategy eager
~~~

On this model a 23-block restore must report 118,246,400 bytes in the
Mooncake tier summary (4 raw and 19 compressed blocks). Only those 19
appear in the KVServe codec log. A 255-block restore uses 4 raw and 251
compressed blocks. Compare cold, GPU-resident and external hits separately.
