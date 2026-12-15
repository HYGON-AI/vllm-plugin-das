# Dense DeepSeek 70B W8A8: clean-Core qualification

## Model and ownership

`hygon/DeepSeek-R1-Distill-Llama-70B-quantized.w8a8` is dense Llama, not the
DeepSeek MoE/MLA family. Its 64 query and 8 KV heads become 32 and 4 per TP2
rank, with head dimension 128. Reuse the official Llama model, compressed-tensors
W8A8 loading/quantization, KV allocation, scheduler and reasoning parser.
Adapter owns platform/runtime admission, checkpoint mirror identity and dense
INT8 execution compatibility; Plugin already owns the E4M3 FlashAttention
writer/reader through the production `adapter_extension` entry point.

This feature adds model-geometry regressions and puts the existing E4M3 suite
in `device-gfx938` selection. It does not add a new attention implementation
or claim a performance improvement. Preserve existing 8-Q/2-KV cases, both
cache layouts and activation dtypes, exact written bytes, non-unit scales,
independent attention/LSE checks, poisoned allocations, changed page tables
and query/KV boundaries during Graph replay. Keep the original tolerances.
CI selection is not evidence that the remote device job has run.

### Review follow-up: distinguish all four KV heads

The four-KV-head fixture must use four different, positive, non-unit K scales
and V scales in each batch row. Repeating two scales as `[a,b,a,b]` cannot
detect a head-index modulo-two bug. `_scale_values` retains the old two-head
values and adds distinct third/fourth values. The provider-free
`test_e4m3_scale_fixture.py` checks both scale kinds and batch rows against an
explicit modulo-two negative control; source CI includes that test.
Keep the native writer-byte, independent attention/LSE and changing-input
Graph assertions and tolerances unchanged. CPU fixture coverage is not a fresh
native run or full-model qualification of these new values.

This PR is the Llama-70B W8A8 TP2 E4M3 qualification companion to Adapter #319,
not the Qwen-32B BF16 NN implementation in Plugin #641. Keep its PR title,
launch recipe and historical 151/164 clean-Core accuracy scoped to Llama.

## Reproduce without changing the contract

Use a matched DTK Core/native/Adapter/Plugin environment on gfx938 BW1100.
Keep Core at its audited clean source SHA and pair the Adapter model branch;
the base fork alone misses the tokenizer mirror and graph-safe INT8 changes.
Do not require unsupported Transformers >=5.21, rewrite checkpoint metadata,
globally override the HF provider, or reintroduce the historical Core patch.

```bash
export VLLM_KV_CACHE_LAYOUT=HND
vllm serve hygon/DeepSeek-R1-Distill-Llama-70B-quantized.w8a8 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --attention-backend FLASH_ATTN \
  --kv-cache-dtype fp8_e4m3 \
  --enable-prefix-caching \
  --max-model-len 131072 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 64 \
  --reasoning-parser deepseek_r1
```

The original project script uses the same checkpoint from its existing local
path and supplies host, port and served-model-name. GPU masks must expose only
the two admitted idle cards; run all target/baseline/native jobs serially.
No eager, alternative attention backend or reduced context/concurrency qualifies.

After native checks, verify real HTTP tokenization, prefix hits, actual 64-way
execution, finite logprobs and the 131072 boundary. Run EvalScope 1.15.1 full
HumanEval 164, batch 8, seed 42, temperature 0, top_p 1, max_tokens 30000,
with the unchanged prompt/parser/extraction and isolated four-second scorer.
Retain per-task predictions, reviews, truncations and protocol/input hashes.
The old modified-Core 152/164 is historical only, not a clean-Core score.
Source-bound measurements follow; raw deployment evidence remains external.

## Verified clean-Core run — 2026-12-10

Core `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d` remains clean. nmz30/BW1100
actual gfx938, TP2 on two physical GPUs only; original launch parameters remain
unchanged. Target Transformers 5.20.2 / tokenizers 0.23.3 are not upgraded.
The final branch combines the scoped mirror aliases and graph-safe dense INT8
port with the paired Plugin; acceptance belongs to this integrated combination.

Fresh HumanEval pass@1: **151/164 (92.0731707317%)**, exit 0, 164 unique
predictions and finalized reviews, matching the preserved 0.28 baseline
**151/164 (92.0731707317%)**. No aggregate decline or claimed improvement;
there are four per-task regressions and four improvements. Target has 10
max_tokens truncations versus baseline 11. Two regressions are truncations,
one is generated Python syntax and one a nonterminating generated algorithm
caught by the unchanged four-second scorer. Do not edit predictions or relax
that timeout. Generation remains seed 42, batch 8, temperature 0, top_p 1,
max_tokens 30000, request timeout 6000 seconds. Benchmark input SHA256:
`037b7319646c84bda46d7572427cb18500acd48697976951fdd044acf63a9034`.

Original service/HTTP tokenizer, prefix hit delta 1536, actual 64-way running,
finite logprobs and 131072-token boundary all pass. Native INT8: 32 passed;
E4M3 model-geometry suite: 101 passed; Plugin portable: 202 passed. No native
component result is substituted for the full 164-task evaluation. Four optional
startup environment-summary diagnostics fail identically on untouched fork base
603274d; they remain documented rather than counted as passing.

Evidence: project `run/clean-core-20261210_101600`, including raw predictions,
reviews, commands, protocol checks and source/native hashes. This is source
Python overlay plus installed native qualification, not a complete rebuilt-wheel
model qualification or a speedup claim. The payload-only Adapter wheel test
passes for both native sources. Historical modified-Core 152/164 is not this
run's score. See the external final delivery receipt for the committed heads.
