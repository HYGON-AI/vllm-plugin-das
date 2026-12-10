# GPT-OSS channel INT8 compatibility

## Scope

This change adapts `gpt-oss-120b-Channel-INT8-w8a8` checkpoints to the
vLLM 0.28.1 HCU plugin. It does not rewrite checkpoint weights, dequantize
expert weights into BF16, or require eager-only execution. Install the plugin
normally; the fixes live in the plugin rather than requiring manual edits to
installed vLLM or FlashAttention source files.

The exercised runtime is vLLM `0.28.1+das.29071fe.dtk2610`, FlashAttention
`2.8.4+dtk2610.torch2110.2611140208.g38948d`, and eight HCU devices with TP8,
DP1, and the default compiled execution path. Other parallel configurations
are covered by focused loading contracts, not full-model runs.

## Fixes

- Recognize the legacy compressed-tensors `FusedMoE` target as `RoutedExperts`.
  Preserve explicit `RoutedExperts` settings and prefer `FusedMoE` to the
  generic `Linear` fallback. Refresh the alias before method selection as well,
  including for configurations created before worker patch activation.
- Intercept expert channel scales before the GPT-OSS loader's substring weight
  dispatch. Convert exported `[experts, 1, channels]` scales to runtime
  `[experts, channels, 1]` scales. Slice interleaved gate/up channels for TP or
  experts for EP; replicate down-projection output scales across TP. Validate
  exact destination shapes to prevent silent broadcasting. Other weights stay
  on the original streaming loader, with pipeline-layer filtering retained.
- Preserve eager NN-layout router validation while skipping the Python
  `callable()` check during TorchDynamo tracing. Tensor transpose and linear
  execution are unchanged.
- Avoid PA28 for sink-bearing multi-query calls that its short-query heuristic
  otherwise admits. PA28 does not accept the public per-head sink layout for
  these calls. Use the existing stride-aware attention fallback for output-only
  calls and the bounded gathered-varlen fallback for LSE calls. Keep the sink
  vector unchanged, retain causal/window semantics, and preserve single-query
  PA and sink-free dispatch. No vendor wheel modification is needed.

## Reproducible tests

Run from the checkout with its runtime and test dependencies installed:

```bash
python -m pytest -q \
  tests/runtime_patch/test_gpt_oss_channel_int8.py \
  tests/runtime_patch/test_worker_core_fix.py \
  tests/runtime_patch/test_flash_attention_and_pp.py
python -m pytest -q tests/patch/test_worker_dispatcher.py \
  -k inventory_is_complete
python tools/check_patch_test_coverage.py --json
```

The three CPU/runtime-contract files pass 464 tests. They include all eight TP
rank slices, EP slices, target precedence, idempotence, pipeline skipping,
invalid layouts, destination-shape validation, and fullgraph router compilation.
The dispatcher inventory and static adapter-coverage checks also pass.

On an HCU/ROCm device:

```bash
python -m pytest -q tests/accuracy/test_gpt_oss_attention_sinks.py
```

All 22 hardware tests pass. They compare BF16 attention to an explicit float32
reference with a zero-value virtual sink token: query/KV heads 8/1 and 16/2,
query lengths 1, 2, 4, 8, and 9, global and left-window causal attention, and
BSHD/BHSD caches. Four LSE comparisons are included within the query-length-two
cases. Two CUDA graph tests change query values before replay and compare the
new output to the reference. Tolerances are `atol=0.006`, `rtol=0.02`.

## Full-model reference run

```bash
vllm bench throughput \
  --model /path/to/gpt-oss-120b-Channel-INT8-w8a8 \
  --tensor-parallel-size 8 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.8 \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 128 \
  --num-prompts 100
```

On December 10, 2026, the initial direct-source compatibility prototype
completes 100/100 prompts with exit code 0. Its final reported results are
12.73 requests/s, 14,668.35 total tokens/s, and 1,629.82 output tokens/s,
with 102,400 prompt tokens and 12,800 output tokens. The log confirms TRITON
Int8 MoE, 14.35 GiB of model weights per worker, and completed PIECEWISE/FULL
graph capture. These are not BF16 expert-weight fallback results.

The plugin implementation is separately validated by the CPU and live HCU
tests above. The full eight-device benchmark has not been rerun with this
checkout because other jobs currently occupy the available hosts. The reference
numbers are not a benchmark measurement of this commit. The prototype also
reports first-use Triton JIT, a missing tuned MoE configuration, and shutdown
resource-cleanup warnings, so its throughput is not a tuned steady-state result.

Neither the random-input throughput run nor the small attention references
constitute full-model accuracy validation. An HTTP `vllm serve` smoke test has
not been performed as part of this validation.
