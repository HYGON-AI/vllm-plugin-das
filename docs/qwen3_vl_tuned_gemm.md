# Experimental Qwen3-VL-8B BF16 GEMM tuning on gfx946

This change is stacked on PR #624 at `a41d6f23b6aa996d60a0803042727de7605adcf0`
(which inherits #622 and #620). It adds two independent, **default-off** routes.
It does not qualify the inherited FP8 KV functionality or fix a hardware fault.

## What changes

Both routes reuse `boltops.gemm.triton.gemm_a16w16.gemm_a16w16`, the basic
Triton implementation, with measured Split-K launch parameters. They do not use
the Gluon persistent kernel. No BoltOps, Triton, FA, or native extension source
is changed.

| Startup flag | Projection / logical GEMM | Selected M |
| --- | --- | --- |
| `VLLM_HCU_MLP_DOWN_SPLITK=1` | Language MLP down, N=4096, K=12288 | 2,4,8,16,24,32,64 |
| `VLLM_HCU_ATTN_GEMM_TUNED=1` | Language attention O, N=4096, K=4096 | 1,4,8,32 |
| same attention flag | Language attention QKV, N=6144, K=4096 | 1,2,4,32 |

M means the actual input matrix row count, not a client concurrency option.
The weights retain the plugin's contiguous NN storage `[K,N]`; `weight.t()` is
the logical view required by the BoltOps API, without an additional weight copy.

Only BF16, contiguous, same-device 2-D inputs on **gfx946 with 96 CU** can select
the tuned kernels. Other sizes/devices/layouts use Torch inside the custom op.
The wrapper preserves the original linear method for bias, non-BF16 inputs,
non-NN mode, batch-invariant mode, other projection prefixes and an explicitly
selected global BoltOps backend. Gate/up, LM head and visual patch projections
are not selected. Quantized linear methods are not patched.

The custom ops provide fake implementations for fullgraph compilation. Config
JSON is included in package data and read at import, outside traced execution.
Exact-name import callbacks handle both the original and HCU linear aliases;
registration and wrapper installation are idempotent. Flags are selected at
worker startup. Restart workers when changing them.

## Validation and evidence scope

The packaged code passed in `zb_debug_20261210`, image
`5faa3d10afbcd1d51edc7ca8ff4058b3ae41c8b6ec2015f83e2a021e580c36e0`:

- 32 CPU boundary tests: prefix/shape selection, unsupported device policy,
  strided and batched Torch fallback, fake outputs, original-wrapper chaining,
  explicit backend/bias/dtype/NN/batch-invariant fallbacks and default-off flags.
  Before implementation, the new tests failed; after implementation, all passed.
- 33 direct GPU cases across the three projection families, each checked against
  CPU FP32 GEMM in eager mode and CUDA Graph replay (`rtol=0.016, atol=0.032`).
  Graph outputs are overwritten with NaN before replay, so a no-op replay fails.
- 12 `torch.compile(fullgraph=True,dynamic=True)` cases, M=1/16/32/64 for each
  family. No captured service/kernel VMFault or new hardware exception in this
  direct GPU qualification.

These are inference tests, not training support or dataset accuracy.

The following performance and model-output evidence comes from the earlier
standalone overlays with the same GEMM parameters. The packaged modules change
registration names, add device/dtype guards and remove an environment lookup
from the traced wrapper. **The complete model/throughput sweep has not been
repeated on the packaged commit. Keep the MR Draft pending that qualification.**

Historical Qwen3-VL-8B-Instruct TP1, BF16 weights and KV, FA classic, block128,
800 MHz, 30 text tokens + one 448x448 image, output300, prefix cache off:

- A preceding down-only comparison completed 254 requests per mode, with gains
  from approximately 0.2% to 10.6% across the seven concurrency levels.
- The attention comparison below uses **down-only as its baseline**. Both modes
  have fresh independent compilation caches, per-stage warmup of C requests
  with output32, and 2*C measured requests. Profiling is off during performance.

| Concurrency | Down-only token/s | Down + attention token/s | Change | Candidate TTFT ms | Candidate TPOT ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 34.13 | 36.35 | +6.5% | 110.41 | 27.23 |
| 2 | 69.64 | 72.71 | +4.4% | 202.66 | 26.89 |
| 4 | 135.03 | 145.17 | +7.5% | 269.45 | 26.73 |
| 8 | 267.56 | 273.65 | +2.3% | 462.16 | 27.74 |
| 16 | 516.74 | 509.26 | -1.4% | 822.05 | 28.71 |
| 32 | 987.64 | 1042.19 | +5.5% | 1223.05 | 26.62 |
| 64 | 1685.08 | 1684.74 | approximately equal | 2113.27 | 30.88 |

A reversed-order c16 repeat measured 517.57 versus 518.46 token/s (+0.17%).
Combining the two c16 rounds as total output / total measured duration gives
517.16 versus 513.82 token/s (-0.65%). No reliable c16/c64 gain is claimed, and
TTFT is not uniformly improved. The two attention comparisons completed 572
measured requests, zero request failures; text/color/OCR and long-output smoke
checks matched. No logged VMFault during those completed runs. Peak chip
temperatures were 66.0/67.5 C. These are short comparisons, not long stability
qualification, and the down and attention percentage gains must not be added.

Recorded historical artifact names:

- `qwen3vl8b_umr_readback_20261211_011044`: original versus down-only.
- `next8b_attn_resume_20261211_083847`: the seven-level attention comparison.
- `next8b_attn_repeat16fresh_20261211_091225`: reversed-order c16 repeat.
- `qwen3vl_gemm_mr_validation_20261211_094250`: packaged-code GPU qualification.

These identifiers refer to local run archives, not public downloadable results.
In the historical comparisons, device 4/5 register `0x2300` read back
`0x01180013`. The plugin and examples do not write that register. This observed
hardware state does not establish a fix for earlier host loss or VMFaults.

### Known startup limitation

An additional c16 attempt reusing the previous candidate's AOT disk cache loaded
its compiled artifacts and then made no progress after initial profiling/warmup.
A 120-second guard stopped it before any benchmark. The host remained reachable,
no VMFault was recorded, and owned processes released the GPU. A basic GPU
synchronization check and a fresh-cache run then passed. The cause is unresolved;
this does not establish whether it is specific to the attention route.

The serving example creates a fresh compilation cache by default. Explicitly
reusing `VLLM_CACHE_ROOT` is outside the validated startup profile. Do not treat
the fresh-cache workaround as a fix for cached AOT restoration. A previous boot
also lost host connectivity during candidate startup; no cause was established.

## Reproduction

Tested packages (no automatic reinstall in the examples):

| Package | Version |
| --- | --- |
| Torch | `2.13.0+dtk2704.2612041830.g00a6d0` |
| vLLM | `0.28.1+dtk2704.torch2130.2612021820.gb95ba2` |
| BoltOps | `0.2.0+dtk2704.2612101109.g0f3f92` |
| Triton | `3.6.0+dtk2704.torch2130.2612100918.g9cd483` |
| FlashAttention | `2.8.4+dtk2704.torch2130.2612101019.g3a63df` |

Run CPU contracts from the checkout:

```bash
VLLM_PLUGINS=__disabled__ python3 -m pytest -q \
  tests/runtime_patch/test_qwen3_vl_tuned_gemm.py
```

After installing the candidate package, directly qualify the operators:

```bash
TORCH_BLAS_PREFER_HIPBLASLT=0 DISABLE_ADDMM_CUDA_LT=1 \
  python3 examples/qwen3_vl/test_tuned_gemm.py --output /workspace/tuned_gemm.json
```

The example explicitly enables both flags; the package defaults both to zero:

```bash
bash examples/qwen3_vl/serve_bf16_tuned_gemm.sh
```

For the down-only control, start a new worker with
`VLLM_HCU_ATTN_GEMM_TUNED=0`. For the original control, set both flags to zero.
Use image-native DTK/libraries. The historical comparison did not load external
sbarrier DTK, `LD_PRELOAD`, `HSA_DISABLE_CACHE`, serialization settings,
`ROCBLAS_DISABLE_HANDWRITTEN_KERNEL` or `TRITON_DISABLE_EBARRIER`.

Client (separate process, profiler off):

```bash
mkdir -p /workspace/qwen3-vl-bench
RESULT_DIR=/workspace/qwen3-vl-bench \
  bash examples/qwen3_vl/bench_bf16_tuned_gemm.sh 1 2 4 8 16 32 64
```

Keep the two result directories separate when comparing server variants. There
is no dependency on a profiler capture, register write, clock change or hardware
reset in the implementation. FP8 KV, different CU counts, TP/PP variants, other
models and warm-cache AOT startup require separate qualification.
