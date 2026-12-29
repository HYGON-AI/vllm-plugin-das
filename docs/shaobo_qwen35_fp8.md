# Shaobo Qwen3.5 channel-FP8 serving

This plugin option targets the dense Qwen3.5 text architecture used by Qwen3.8-27B-Channel-FP8. Enable it in the HCU worker environment before startup.

```bash
export VLLM_HCU_SHAOBO_QWEN35_FP8=1
```

The default is off. The HCU custom-op master switch also applies. Unset the feature flag and restart the worker to restore standard dispatch. Remove any earlier experimental source overlays from the Python path.

## Scope

`HcuGPUWorker.load_model` binds individual modules on the loaded target and draft models before HIP graph capture. This option adds no import hooks and makes no changes to vLLM source, global functions, operator registrations or class methods. The worker keeps the original bound callables for fallback.

The tested configuration uses gfx946, HcuGPUModelRunnerV2, one rank, compressed-tensors channel-wise E4M3 weights, dynamic per-token activation scales, BF16, FP32 recurrent state and three-token MTP. The worker requires the dense 64-layer, 5120-wide text configuration, 24 attention heads and a vocabulary of 248320. Disable LoRA and use compilation mode NONE. HIP graphs are supported. V1 and other configurations keep their existing paths.

### Binding checks and backend priority

- `VLLM_BATCH_INVARIANT=1` disables all Shaobo bindings, including the vocabulary head and draft sampler. Split-K reductions can change floating-point accumulation order across batch sizes.
- Before changing either model, the worker checks every target decoder layer. The MLP gate/up and down projections and the attention input and output projections (QKV/O or GDN QKVZ/out) must use the supported channel-FP8 kernel with E4M3 weights, one FP32 scale per output channel and dynamic per-token activation quantization. A missing or incompatible projection skips all bindings, even when the draft model uses channel FP8.
- Set `VLLM_HCU_USE_CUSTOM_QUANTIZATION_GEMM=0` before startup to keep the original FP8 GEMM, per-token quantization and attention paths on both models. This disables Shaobo Split-K, tuned tiles, QKVZ padding and fused gate quantization. GDN, the BF16 head and draft sampling remain independently eligible.
- If vLLM disables the `quant_fp8` custom op (for example, with `-quant_fp8`), both models keep their original activation quantization and attention methods. This also prevents fused gate quantization. Eligible FP8 GEMMs still follow the HCU GEMM switch.
- With `VLLM_HCU_USE_LIGHTOP_PER_TOKEN_QUANT_FP8=1`, the worker keeps its existing per-token quantization and attention dispatch for every batch size. Neither the Shaobo per-token kernel nor fused gate quantization overrides LightOp. Split-K GEMMs and GDN remain independently eligible.
- Setting `VLLM_HCU_GDN_DECODE_BACKEND` explicitly leaves both GDN methods with the existing backend selector for all batches. This includes explicit `hcu-aiter`, `hcu-boltops` and `triton`. Other eligible optimizations remain active. Leave the variable unset to enable the Shaobo Q4 and prefill state paths.

### Optimizations

- Per-instance channel FP8 kernels select measured tiles, Split-K, or the existing HCU backend. The 1771-row QKVZ case duplicates one activation row and scale outside capture, then discards its output.
- The output gate uses packed QKV and preserves the BF16 rounding steps before per-token quantization.
- The recurrent path uses direct strided QKV and BA reads only for pure four-token verification. It checks metadata before any state mutation. The 64-sequence configuration uses 256 target rows, BV 32 and one warp.
- With 16 to 64 prefill sequences, the plugin gathers FP32 state and zeroes masked rows in a single kernel. It writes the final state to the distinct slots assigned by the metadata builder. Speculative requests in the same step use the existing recurrent operator. The chunk kernels and scheduler stay unchanged. Batches containing ordinary decode requests use the stock GDN core.
- The logits processor selects the BF16 head by row count. Greedy MTP uses a two-stage argmax for 16, 32 or 64 rows. The 256-row target projection, local reduction and probabilistic sampling stay on their existing paths.

## Verification

```bash
python3 -m pytest -q tests/model_executor/test_shaobo_qwen35.py
```

For the full Shaobo path, enable custom quantized GEMM and `quant_fp8`, leave the GDN selector unset and disable LightOp per-token FP8 quantization. Check worker logs for `Shaobo Qwen3.5 plugin bindings` and `shaobo-dispatch`. These records include graph capture. Verify replay in a separate profiler run. A full steady decode step should contain 4 vocabulary projections, 48 strided recurrent updates and 268 FP8 projections across stock, tuned and split kernels. Count each split reduction separately. For 16, 32 and 64 requests expect three partial argmax kernels and three combines per full step.

For BS64 set `--max-num-seqs 64 --max-cudagraph-capture-size 256` with MTP3. A full step runs three 64-row draft projections and one native 256-row target projection. Check for `q4 64`, `gate-quant 256` and `draft-argmax 64` dispatch records. Look for `_copy_state` in a separate batched prefill window.

Warm up mixed and decode sizes before timing. Compare fixed-length requests at 1, 2, 4, 8, 16, 32 and 64 concurrent sequences. Keep throughput, TTFT, TPOT, draft acceptance and output checks separate from profiler timings.

Report mean and P95 TTFT alongside throughput. The single same-boot BS64 comparison of `71f4da1` and `0f829b2` increased throughput by 11.37% and mean TTFT by 5.55%. Recheck both metrics after changing the dispatch configuration. Order-number extraction and request isolation cover specific behaviors only. For broader accuracy, compare the same held-out generation tasks with the option off and on, using fixed prompts and sampling settings across short and long inputs and multiple batch sizes.

## Optional gfx946 kernels for the 27B model

The additional kernels are disabled at build time and at runtime by default.
Use the DTK 27.04 build environment with hipcc, hipBLASLt headers and the
hipBLASLt shared library. Set `ROCM_PATH` to the toolkit root if it differs
from `/opt/dtk`. Build from the plugin repository root.

```bash
VLLM_HCU_BUILD_SHAOBO_QWEN35_FP8=1 python3 -m pip wheel . --no-build-isolation --no-deps -w dist
```

Install the resulting wheel in the worker environment. The build places
`engine.so` (hipBLASLt projections and four-token recurrence) and `grid.so`
(interleaved recurrence for 32 and 64 sequences) next to `tuned/runtime.py`.
Both target gfx946. The generic `hcu_ops` extension keeps its own architecture
and link options. An explicitly requested native build fails on compiler or
linker errors.

Enable both switches before starting a new worker.

```bash
export VLLM_HCU_SHAOBO_QWEN35_FP8=1
export VLLM_HCU_SHAOBO_QWEN35_TUNED=1
```

The base eligibility checks above still apply. The additional path requires a
96-CU gfx946, HIP 7.2.26492, vLLM build `b95ba2`, the dense 27B projection
dimensions, custom quantized GEMM and `quant_fp8`. Leave the explicit GDN
decode selector unset and LightOp per-token quantization disabled. Incompatible
versions, missing libraries or incompatible model dimensions retain the previous
dispatch. Look for `Enabling tuned gfx946 27B kernels` in the worker log.

- Prefill uses measured FP8 projection plans, including split output columns,
  per-token quantization, GDN state transfers, causal convolution and AITER
  chunk launch settings. Causal attention uses segmented KV reads for supported
  per-tensor FP8 cache layouts with 128-token pages.
- Decode adds BF16 vocabulary projection plans, packed BA projection,
  vectorized four-token recurrence, residual RMSNorm and fused QK normalization
  with rotary embedding. Shared attention and chunk hooks only select these
  paths inside an eligible layer on its bound device.
- Warm up measured shapes before graph capture. An unavailable plan or cold
  capture uses the previous dispatch. Execution errors after launch propagate
  to the worker to prevent duplicate state updates.

For a source-tree hardware check, build in place and exercise both libraries
before serving. The tests check column scales across a split, output strides
and four successive recurrent state updates for small and large batches.

```bash
VLLM_HCU_BUILD_SHAOBO_QWEN35_FP8=1 python3 setup.py build_ext --inplace
VLLM_HCU_TEST_SHAOBO_QWEN35_NATIVE=1 python3 -m pytest -q tests/model_executor/test_shaobo_qwen35_native.py
```

For end-to-end comparison use the same checkpoint, FP8 KV cache, MTP3,
16,384 scheduled tokens per iteration, 4,096 input and 1,024 output tokens
across BS 1, 2, 4, 8, 16, 32 and 64. Check outputs, TTFT, TPOT and throughput
with the additional switch off and on. Run profiling separately.

To roll back only the additional kernels, unset
`VLLM_HCU_SHAOBO_QWEN35_TUNED` and restart the worker. Unset both runtime
switches to disable the entire Shaobo path.

## Optional segmented FP8 attention on gfx946

Build the plugin with `VLLM_HCU_BUILD_SHAOBO_QWEN35_FP8=1` for gfx946 and install
the resulting wheel with the matching vLLM and DTK versions. The two HIP
libraries belong to the tuned plugin. The attention kernels ship as Python
modules and are JIT-compiled by Triton. No flash-attn library replacement is
required. Start the worker with the existing tuned settings plus this opt-in.

```bash
export VLLM_HCU_SHAOBO_QWEN35_FP8=1
export VLLM_HCU_SHAOBO_QWEN35_TUNED=1
export VLLM_HCU_Q27_FP8_SEGMENT=mixed
```

Use `1` to select the fixed short-query configurations only. The `mixed`
setting additionally splits an eligible eager batch when a supported group of
four-token requests is contiguous at one end of the batch. The longer segment
uses the existing tuned BF16-query kernel. The plan uses CPU sequence offsets
and is disabled during graph capture. The new short-query kernel uses FP8
Q/K/V, FP32 partial results and BF16 output. Its dispatch table is keyed by
the batch size seen by the kernel and the maximum query length. Graph padding
and draft steps can make the kernel batch differ from client concurrency.

This path requires a scoped 27B worker, 96 CU, 24 Q heads, four KV heads,
head dimension 256, 128-token HND pages and scalar descales. Unsupported
layouts, sizes, masks or modes use the previous varlen implementation.
Unset `VLLM_HCU_Q27_FP8_SEGMENT` and restart to restore the prior routing.
A `Q27 FP8 segment dispatch` log only records a candidate. Look for
`short` or `mixed` to check selection. These records include graph capture
and are deduplicated. Use a separate trace to count graph replays.

```bash
python3 -m pytest -q tests/model_executor/test_shaobo_q27_fp8.py
```

### Optional Lt compatibility table

On the pinned gfx946 DTK build, set `VLLM_HCU_Q27_LT_COMPAT=1` before
worker startup to bypass tuned Lt index 26634. This is a separate
opt-in for the bound 27B projection layers. It does not catch device faults
or change global BLAS behavior. Unset the flag and restart to restore the
original table. The compatibility table selects 26577 for 256 rows, 26633 for
K=17408 and 26592 for the remaining affected shapes. Existing tail kernels
and index 26655 are unchanged. Keep this setting identical on both sides of an attention
comparison and report it with the measurements.

### Opt in to native FP8 attention for the other shapes

With the segment path enabled, `VLLM_HCU_Q27_FP8_NATIVE=1` lets the scoped
27B backend call flash-attn for eligible shapes outside the segment table.
The default keeps the previous varlen path. This requires the native FP8
prefix prefill and decode entry points, a scalar descale for each of Q, K and
V, and interleaved HND pages. A dense view of each cache and a doubled page
index preserve the underlying KV storage. Each virtual view must fit in
2,147,483,647 bytes. For the interleaved E4M3 geometry above, 8,192 physical
pages fit and 8,193 trigger fallback. The check uses the full per-layer view
because the active page IDs can change during graph replay. An oversized
view routes the whole call to the existing varlen path before remapping
or launching a hybrid segment. Look for `Q27 FP8 segment kv-span-fallback`
in the dispatch log. An exception after a kernel launch propagates.

The native implementation has known small numerical differences on the
53-case validation suite. Qualify it for the workload before enabling this
option. A `Q27 FP8 segment native` log records a completed Python call, which
can happen during graph capture. It does not count replays. This option
does not change barrier state or trigger any device recovery operation.

### Integrated decoder and full-vocabulary probabilistic MTP head

For the measured gfx946 27B TP1 configuration, use the tuned build and
runtime prerequisites above. Set these flags before the worker imports the
plugin. Leave `VLLM_HCU_Q27_LT_COMPAT` unset for this configuration.

```bash
export VLLM_HCU_SHAOBO_QWEN35_FP8=1
export VLLM_HCU_SHAOBO_QWEN35_TUNED=1
export VLLM_HCU_Q27_INTEGRATED=1
export VLLM_HCU_Q27_FP8_SEGMENT=hybrid
export VLLM_HCU_Q27_FP8_NATIVE=1
export VLLM_HCU_Q27_DRAFT_FP8=1
```

`INTEGRATED` enables decoder-local norm and quantization reuse, fused
SwiGLU quantization, strided GDN output and selected GEMV and GEMM paths.
It is required for the FP8 draft head. The `hybrid` mode pairs eligible
four-token groups with native FP8 attention for the longer segment.
If the native path is unavailable, the mixed batch uses the previous
varlen implementation.

Pass
`--speculative-config '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic","rejection_sample_method":"block"}'`.
The draft uses a separate row-scaled E4M3 copy of the shared LM head
(roughly 1.19 GiB extra), per-token scaling and a 1.125 logit gain.
Gumbel sampling and rejection use the same pre-temperature draft logits.
All 248320 rows remain available. The target projection stays BF16.
Use static weights. Rebuild the worker after a weight change.

Look for `Q27 MTP full-vocabulary FP8 draft head` at binding and
`shaobo-dispatch mtp-fp8-proposal` at dispatch. Unsupported batch sizes or
an incompatible head keep the original sampler. The Gumbel writer requires
a unit-stride vocabulary and disjoint rows for requests and draft steps.
Unsafe strides raise an error before sampling because the stock sampler
shares that writer.

The cache must cover every configured request slot. Keep the bound tensor,
its allocation and its layout fixed for the worker lifetime. Captured graphs
write to the original address even when a replacement has the same shape.
The worker checks the binding before proposal, sampling and verification.
Restart the worker and recapture graphs to change the cache.

To restore the previous integrated configuration, unset
`VLLM_HCU_Q27_DRAFT_FP8`, restore
`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`
and restart the service. A matching greedy HumanEval run does not imply
identical stochastic responses or establish long-running stability.

### Device regression checks

After building in place as above, run the following on an idle gfx946.

```bash
VLLM_HCU_TEST_SHAOBO_QWEN35_NATIVE=1 python3 -m pytest -q \
  tests/model_executor/test_shaobo_qwen35_native.py \
  tests/model_executor/test_shaobo_draft_head.py \
  tests/model_executor/test_shaobo_q27_fp8.py
```

The high-page tests allocate just over 2 GiB of KV storage and verify the
fallback output for pages 0, 8191, 8192 and 8194 in decode and prefill.
The graph test uses a full BF16 head and its FP8 copy. It checks all three
draft positions for 1, 2, 4, 8, 16, 32 and 64 rows, including reordered
requests, non-unit temperatures, untouched cache slots and resampling.
Recheck serving performance when the cache geometry changes dispatch.
