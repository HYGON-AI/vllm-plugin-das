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
  Stacked scale names resolve directly to runtime parameters. Individual
  gate/up keys such as `experts.7.w13_weight_scale` retain their original
  two-dimensional tensors and use Core's streamed-expert loader. Individual
  down scales use Core's global-to-local expert mapping, then copy the complete
  output-channel scale to every owning TP rank. They must not use Core's
  down-weight slicing, which partitions the input-channel dimension.
  Interception requires the destination scale parameter's Core `quant_method`
  metadata to be `channel`, for both stacked and individual down scales.
  Other strategies and parameters without this metadata retain Core loading,
  regardless of checkpoint shape. Invalid Channel layouts still fail explicitly.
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

The three CPU/runtime-contract files pass 614 tests. They include all eight TP
rank slices, EP slices, target precedence, idempotence, pipeline skipping,
invalid layouts, destination-shape validation, and fullgraph router compilation.
The streamed-expert matrix uses real Core model/routed-expert loaders and checks
the final parameter values, not just delegation: TP1/2/4/8 with every rank,
gate/up and down scales, EP on/off, noncontiguous expert ownership, and both
plain and `base_layer` runtime paths. Additional contracts reject malformed or
broadcasting down scales and retain pipeline-layer skipping. This follow-up is
CPU validation, not a new full-model accuracy or throughput measurement.
Non-Channel regressions compare the original and patched Core loaders using
real FP8 block-scale allocation at TP1, for stacked and individual gate/up and
down scales. They verify exact final values and loaded-parameter sets. Metadata
contracts also check that tensor/block/group and unmarked scales pass through
even when their checkpoint shapes resemble Channel scales; malformed marked
Channel scales remain errors. These checks do not qualify unsupported Core
formats or other FP8 parallel topologies.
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

## Full-model plugin validation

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

On December 10, 2026, commit `56152c73df4588e6640d515e070aa37e1925f9eb`
completes this command on nmz9 in container `gf_test_vllm_028_1127`:

- 100/100 prompts completed; process exit code 0.
- 12.11 requests/s, 13,945.03 total tokens/s, 1,549.45 output tokens/s.
- 102,400 prompt tokens and 12,800 output tokens.
- TRITON Int8 MoE, 14.35 GiB of model weights per worker, and completed
  PIECEWISE/FULL graph capture; no BF16 expert-weight fallback or eager-only
  workaround.

The four installed vLLM, plugin, and FlashAttention files modified during the
earlier prototype were restored to their original contents before this run.
The committed checkout was selected using `PYTHONPATH`, with separate fresh
`VLLM_CACHE_ROOT` and `TORCHINDUCTOR_CACHE_DIR` directories. Source-checkout
execution also requires the native `vllm_hcu.hcu_ops` extension: this run reused
the container's installed Python 3.12 extension in the ignored checkout build
location and recorded matching SHA256 hashes. This validates the Python plugin
changes, not a fresh native-extension build. A normal plugin installation builds
that extension; setting `PYTHONPATH` alone on a clean clone is insufficient.

Artifacts are in
`<artifact-root>/20261210_140446_plugin_56152c7_native/`, where
`<artifact-root>` is the operator's private validation output directory:
`benchmark.log`, `exit_code`, and `runtime_manifest.txt` record the result,
source commit, cache paths, and native-extension provenance. After the benchmark,
all 22 HCU attention tests pass again in 25.05 seconds with the restored vendor
sources and the same checkout. Their output is in `attention_tests.log`, with
exit code 0 in `attention_tests_exit_code`.

The run reports first-use Triton JIT, a missing tuned MoE configuration, and
shutdown force-kill/shared-memory cleanup warnings. These do not prevent exit
code 0; a subsequent process and device check confirms no remaining benchmark
workers and all eight devices idle with zero reported memory use. Throughput
is not a tuned steady-state result.

For historical comparison only, the earlier direct-source prototype completed
100/100 prompts with exit code 0, reporting 12.73 requests/s, 14,668.35 total
tokens/s, and 1,629.82 output tokens/s. Those numbers are not measurements of
the committed plugin and do not establish a controlled performance comparison.

Neither the random-input throughput run nor the small attention references
constitute full-model accuracy validation. An HTTP `vllm serve` smoke test has
not been performed as part of this validation.
