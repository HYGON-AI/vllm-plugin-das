# Qwen4 QSA host-backed decode on gfx936

Use the Plugin's opt-in route with the v0.33 upstream Qwen4Exp implementation.
Keep the model loader, hybrid block tables, prefix ownership, GDN state and
compressed QSA index on Core's existing path. Adapter supplies the residency
resolver and compact gather. The FlashAttention FP8 reader consumes physical
rows from the hot cache with an identity page table. A successful import of
the reader alone does not demonstrate that the service swapped any rows.

## Scope

* BW1000 (gfx936), one device, two KV heads of dimension 256, E5M2 main KV,
  2048 selected tokens plus up to three causal tail positions.
* Each request needs room for the union of all target rows. Round
  `2051 * (1 + num_speculative_tokens)` up to a multiple of 64. MTP3
  needs at least 8256 rows. At 64 sequences each QSA layer requires about
  516 MiB of hot storage, plus LRU metadata and a page reserved for padding.
* With only `device_buffer_size`, the original mode mirrors all target
  and MTP QSA layers in pinned memory. It preserves full GPU pages for
  prefill and adds hot pools. It cannot expand scheduler capacity.
* To offload selected target layers, add both `offload_layers` and
  `resident_size`. Use distinct zero-based `indexed_attention` layer IDs
  from the target config. All remaining layers, including MTP, stay on
  their ordinary GPU path. Keep the same logical manager block size.
  Each offloaded layer uses one allocator state per block. Its packed
  E5M2 rows live in pinned memory, indexed by Core physical slot.
* Choose a resident window per request that aligns with both the final
  manager page and 64-row hot pages. For 1120-token manager blocks, 17920
  rows cover 16384 input and 1024 output tokens. At 64 concurrent sequences
  this costs 1120 MiB per selected layer in addition to its 516 MiB LRU.
  Account for host capacity separately. Read the actual KV capacity and
  high-water mark after startup rather than adding these costs to peak VRAM.
* Resident pages double as the prefill workspace. Decode reuses a 64-row
  page only if both endpoints still map to the same source generations.
  This matters at the 1120-token boundary. For longer prefills and mixed
  batches, the Plugin can use idle slots in the same prefill workspace.
  Its page budget is `max_num_seqs * resident_size / block_size`. Each row
  of the batch block table needs enough columns for the longest sequence
  in the batch, rounded up to full blocks. With 64 slots of 16 pages, 8
  rows of 32K tokens need 240 pages and fit. A full 64-row 32K batch needs
  1920 pages and falls back to mapped host reads, which can be bandwidth
  limited. This does not enlarge the per-request decode window or LRU.
* Leave the option absent for ordinary GPU-only QSA. Keep Core's DSA
  connector disabled for this route. Partial prefix copies are unsupported.

## Mooncake 1P1D with whole-block prefix reuse

Use matching full GPU page layouts on both sides. P can use the stock
Mooncake producer with Mooncake Store for DRAM or SSD prefix restoration.
Do not set HiSparse on P. D must explicitly select the Plugin receiver:

```bash
--kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_connector_module_path":"hcu_vllm_das.attention.qwen4_mooncake"}' \
--additional-config '{"hcu_qwen4_hisparse":{"device_buffer_size":8256,"mirror_layers":[39]}}'
```

Here 39 is a zero-based indexed target layer of Qwen4-35B-A3B. Omit
`mirror_layers` for the full mirror including MTP. Selecting one layer
limits the extra hot pool to about 516 MiB at 64 sequences; neither mode
frees the GPU copy. Do not combine this with `resident_size` or
`offload_layers`: the producer cannot write full blocks into descriptors.

For a cold-receive check, start D with `--enforce-eager` and send the first
request through P, without a local D generation warmup. The receiver binds
each mirror at KV registration, before a forward can run. Verify that the
first pull publishes the transferred blocks. Re-register only with no
pending pulls; the new tensor must replace even a still-live old cache and
invalidate its hot mappings. Ordinary forwards cannot change a live binding.

Verify with a long prompt and a fresh D prefix. Check D's external KV
token counter, the `mirrored ... received Mooncake blocks` log and the
host gather receipt (a later local prefill samples the decode counters).
Check P's disk-key count separately for SSD reads. Compare equal block
counts and MTP acceptance as well as TPOT. Short HumanEval requests
alone cannot demonstrate a long-context transfer or SSD hit.

## Reproduce

Use an installed Plugin wheel and Adapter with HiSparse compact gather.
Adjust only the local model and tokenizer directories and port as needed.

```bash
vllm serve /model/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors \
  --served-model-name Qwen4-35B-A3B-GPTQ-W4A8 --host 127.0.0.1 --port 49846 \
  --tokenizer /model_fast/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors \
  --tokenizer-mode qwen4 --limit-mm-per-prompt '{"image":1,"video":0}' \
  --trust-remote-code --enable-prefix-caching --gpu-memory-utilization 0.97 \
  --tensor-parallel-size 1 --max-model-len 262144 --disable-flashinfer-autotune \
  --kv-cache-dtype fp8_e5m2 --mamba-ssm-cache-dtype bfloat16 \
  --attention-config.indexer_kv_dtype fp8 --attention-backend FLASH_ATTN \
  --moe-backend aiter --enable-auto-tool-choice --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --max-num-batched-tokens 8192 --max-num-seqs 64 --safetensors-load-strategy eager \
  --engram-config '{"cpu_offload":true}' \
  --additional-config '{"hcu_qwen4_hisparse":{"device_buffer_size":8256,"resident_size":17920,"offload_layers":[39]}}'
```

## Verify before reporting

1. Run `tests/vllm033/test_qwen4_hisparse_mapping.py` and, on gfx936,
   `tests/vllm033/test_qwen4_hisparse_hcu.py`. Include graph replay,
   overwrites, padding, cache hits and direct FP8 numerical comparison.
2. Confirm V2 and FULL_AND_PIECEWISE. Run a decode batch with cold host
   rows, then one follow-up prefill. Wait for the asynchronous per-layer
   receipt without sending another request. Verify nonzero host rows
   for the selected layers only. In mirror mode, check both target and
   MTP paths. If the worker warns that gather logs are disabled, restore
   thread availability and restart the worker before validating counters.
   Missing logs in that case do not establish zero host reads.
   Compare a cold lookup, resident hit, overwrite and request reorder.
   Alternate long and short prefills to check borrowed page invalidation.
   Test both sides of the total workspace limit.
3. Under target FULL capture, preserve device-only G12 head padding and
   cropping in both mirror and resident modes. Check the G12 warmup
   log and host gather receipts for a selected layer. Compare both 64-row and 256-row
   shapes. G8 and G12 can agree at one shape and differ at another.
4. Remove only the extra option for the reference. Warm up each service.
   Replay the same 64 distinct 16384-token inputs per round, force 1024
   output tokens with EOS ignored, and compare three rounds. Report
   completed outputs per wall second, TTFT, TPOT, prefix hits, MTP
   acceptance and preemptions. Compare the same HumanEval IDs 0–63 with
   identical generation settings. Keep the route opt-in if it regresses.
