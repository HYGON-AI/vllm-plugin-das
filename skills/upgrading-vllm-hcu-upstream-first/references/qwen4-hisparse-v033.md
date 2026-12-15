# Qwen4 QSA host-backed decode on gfx936

Use the Plugin's opt-in route with the v0.33 AMD Qwen4Exp implementation.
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
* Keep the original hybrid allocation for mixed batches and prefill. Host
  pages mirror the packed main KV. Pure decode resolves misses from pinned
  memory. Expect extra host memory and additional hot-pool VRAM. This mode
  does not increase the scheduler's context capacity.
* Leave the option absent for ordinary GPU-only QSA. Keep Core's DSA
  connector disabled for this route. Review partial prefix copies, KV
  transfers and alternate parallel layouts separately before using them.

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
  --additional-config '{"hcu_qwen4_hisparse":{"device_buffer_size":8256}}'
```

## Verify before reporting

1. Run `tests/vllm033/test_qwen4_hisparse_mapping.py` and, on gfx936,
   `tests/vllm033/test_qwen4_hisparse_hcu.py`. Include graph replay,
   overwrites, padding, cache hits and direct FP8 numerical comparison.
2. Confirm V2 and FULL_AND_PIECEWISE. Run a decode batch, then a second
   prefill. Check the per-layer log for nonzero host rows gathered. Check
   the target and MTP paths with the same model and cache dtype.
3. Remove only the extra option for the reference. Warm up each service.
   Replay the same 64 distinct 16384-token inputs per round, force 1024
   output tokens with EOS ignored, and compare three rounds. Report
   completed outputs per wall second, TTFT, TPOT, prefix hits, MTP
   acceptance and preemptions. Compare the same HumanEval IDs 0–63 with
   identical generation settings. Keep the route opt-in if it regresses.
