# DeepSeek-V4-Flash channel INT8 candidate

For the final frozen-source runs on 2026-12-12, read
[current commands, results and dependency boundaries](deepseek-v4-flash-int8-qualification.md).
The earlier combinations and failures below remain historical evidence and do
not replace that source-bound report.

This is a candidate, not an end-to-end qualified serving recipe. The original
model command and complete HumanEval remain required before publication.

## Ownership and exact scope

Core owns the AMD DeepSeek-V4 model, MTP, checkpoint loading, sparse MLA,
tokenization, routing and reductions. The Plugin only extends its public INT8
expert backend. Adapter retains genuine HCU identity and extension lifecycle.

The additional admitted geometry is BF16, gfx938, TP1 within EP8, 256 logical
experts, 32 local experts, hidden 4096, intermediate 2048, top6, DeepSeek-V4
routing and SiLU clamp limit10. Existing topology, padding, bias, LoRA, shared
expert and activation-parameter exclusions still apply. This does not admit
other V4 variants or gfx936.

The clamp path requests the installed public AITER `triton` plan and forwards
`gemm1_limit=10` to `aiter.moe.aiter_moe`. This is AITER's Triton implementation,
not an ASM qualification. It must retain canonical global-to-local expert
mapping. A missing plan, shuffled layout or different solution fails before
execution; never use Core's unclamped whole-call fallback for this profile.

## Scale loading dependency

The original Core mapper can produce `weight_scale_inv` names while a channel
INT8 method registers `weight_scale`. Both AMD main-model and MTP loading need
registered-name resolution, including fused expert scales. Keep that change in
Core, not a replacement model, `named_parameters` monkeypatch or duplicate
parameter aliases. Resolution only changes names and preserves scale values,
actual parameter identities, storage and official loading/reload ownership.
The candidate Core patch is a separate delivery dependency until published;
installing this Plugin alone cannot supply it.

The real original-command startup also exposed Core's gfx938 sparse-indexer
admission gap. The paired Adapter candidate routes the exact V4 Flash C4
profile through the existing OOT class to Core's native FP8 indexer operator.
It retains the original compressor, metadata and numerical helpers without
pretending gfx938 is CDNA or globally enabling AITER. This is another runtime
dependency; an unchanged Adapter install does not include that candidate fix.
The Adapter also registers the unchanged Core operator/fake/mutation schema
when absent on gfx938, without changing Core's global AITER registration state.

MTP warmup additionally exposed Core's generic Triton INT8 linear kernel
assuming a two-dimensional input. V4's hyperconnection projection supplies
three-dimensional hidden states. The paired Core fix flattens leading
dimensions for quantization/GEMM and restores the output shape, without changing
the model's residual layout, quantization math or MTP settings. Its real-kernel
regression covers 2D/3D/4D, strided inputs, quantization variants and changed-input
Graph replay (96 passing cases on gfx938). This is a separate Core dependency,
not functionality supplied by installing the Plugin alone.

## Validation boundaries

- CPU admission checks use actual Core configuration objects. Dispatch tests
  verify explicit plan selection, clamp forwarding and failure without fallback.
- Core CPU tests cover both suffix directions, exact-name precedence, unknown
  names and retained-storage reload. They do not load a real model.
- `tests/vllm033/gfx938/test_deepseek_v4_int8_hcu.py` passed its exact-shape
  native/Graph gate on gfx938 on 2026-12-11 (1 test, six local EP cases,
  eighteen changed-input/route replays). Its structured INT8 weights make the clamped BF16
  activation analytically100; it changes hidden signs, weights and canonical
  routes at rank0/rank7 and M1/16/64. This verifies local EP partial outputs,
  not an eight-rank collective or broad random/checkpoint numerics.
- The hardware test is automatically selected by the existing gfx938 device
  directory. Portable tests exclude that directory. Do not run the native gate
  on occupied cards or treat an opt-in skip as a numerical pass.
- Retain compressed-tensors, native tokenizer/parsers, FLASHMLA_SPARSE,
  `fp8_ds_mla`, block256, prefix caching, MTP3, original context/sequence/token
  limits and Graph policy. Original-command startup loaded the main/MTP weights
  before exposing the indexer-admission gap. After its repair, source-overlay
  native MTP3/ragged/aligned/packed indexer Graph probes passed; original-command
  serving completed target/MTP Graph capture and two HTTP200 generation requests
  returning `2` for 1+1. The complete isolated HumanEval run reported 162/164,
  with 163 normal stops and HumanEval/145 exhausting the unchanged 30000-token
  limit. The strict acceptance audit failed; this is not an accuracy acceptance
  or old-runtime equivalence claim. Flattened ragged
  metadata does not qualify the separate `requires_padding=True` weight path.

CPU source checks do not establish installed-wheel delivery or a native rebuild.
Record those separately, and keep the failed resource-admission log rather than
describing it as a model or kernel crash.

The subsequent 64-client long-prefix gate exposed a separate Core PyTorch
prefill-scorer workspace OOM (15.67 GiB per-head score allocation). The paired
Core candidate tiles queries instead of changing the math, backend, KV format
or scheduler limits. Sixteen CPU footprint/numerical cases passed, alongside
18 scale-loader, 40 Adapter and 14 Plugin contracts. The subsequent scorer
component gate passed 16 CPU, 16 GPU eager and 16 GPU Graph cases with exact
results and bounded observed scratch. The original service/concurrency gate
and complete model revalidation remain pending. The
162/164 score belongs to the pre-tiling source combination, not this new fix.

The post-tiling source-overlay integration was revalidated on 2026-12-11 with
the original serving parameters. Two shared-prefix waves each reached 64
running requests and completed all 128 responses with normal stops. The full
isolated HumanEval run then passed 163/164 (pass@1 99.390244%), with all 164
normal stops, no truncation and no request errors; HumanEval/145 failed its
code test. The previous workspace OOM did not recur in those two waves.
This qualifies that tested source combination, not rebuilt installed artifacts,
near-maximum-context behavior, performance or old-runtime accuracy equivalence.
Preserve the earlier 162/164 result and failed strict audit as historical
evidence rather than relabeling them as passing runs.
# BW1000 gfx936 candidate boundary

The exact clamped V4 profile now accepts genuine gfx936 and gfx938. Other
geometry, topology, dtype, routing and clamp restrictions are unchanged.
The explicit native Triton plan still receives `gemm1_limit=10`; missing or
unqualified plans fail instead of silently dropping clamp semantics.
The device harness is shared, but separate architecture-selected tests
verify the actual device identity before launching. The final gfx936 run passed
the device, Graph and original-command service gates and scored161/164 with
two truncations; see the current qualification report for the failed strict
audit, user acceptance and private Core/native dependencies.
