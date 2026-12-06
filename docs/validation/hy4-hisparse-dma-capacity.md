# HY4 Flash HiSparse: DMA preparation and device backing

This candidate keeps the existing gfx936 TP4, W4A8, `fp8_ds_mla`, DFly5 and
`FULL_AND_PIECEWISE` profile. Core source and classes are unchanged. It does not
enable PCP, DP/EP, adaptive verification or additional KV connectors.

## Changes

- Align the shared device allocation to the LCM of 4096 bytes and the native
  resident/hot page sizes. Core's ROCm allocator rounds to 4096 bytes; without
  this alignment, its extra byte tail can break `PagedCacheView.bind`. Block
  counts, layer offsets, strides, host storage and scheduling budgets remain
  unchanged. The qualified 41984-byte page needs less than 167936 bytes of end
  padding per shared allocation. This small padding is allocation overhead.
- Pack the twelve uniform FP8 source layers into one resident group and one
  hot group. Their distinct layer offsets fit the existing 1385472-byte block
  stride. The previous three groups each reserved the complete hot union per
  request. IndexPool, SWA, source precision and hot-union size are preserved.
  Differing source/indexer geometries retain the separate-group path.
- Adapt upstream [vLLM #70259](https://github.com/vllm-project/vllm/pull/70259),
  reviewed at `b4c1439a`, on the explicit HCU connector's worker instance. Cache
  tensor geometry and prepare mirror-major/layer-minor DMA descriptors in one
  NumPy pass. Core still owns descriptor buffers, copies, streams, events and
  tensor registration. Fewer than four layers, more than 4096 descriptors and
  non-writers delegate to the original method. Rebinding through `_init_dma`
  clears cached addresses. Multiple layer groups use a bounded geometry cache.

Worker initialization and forward entry verify that the instance hooks retain
their owner. No Core class or unrelated connector is patched. An invalid bound
raises before submission; errors from Core DMA submission still propagate.

## Validation boundaries

CPU regressions exercise every ROCm page-rounding residue, real Core metadata
allocation on the meta device, exact per-layer views, planner capacities,
descriptor order, copied bytes, untouched destination rows, ready-event identity
and address refresh. The standalone installed-Core CPU probe compared 144 real
descriptors exactly. Median preparation was 818 us native versus 109 us batched
over seven rounds of 200 calls. This is a CPU microbenchmark, not serving speed.

The paired serving experiment uses max-model-len 67584, 64 sequences, an 8192
token budget, automatic KV allocation at memory utilization 0.85, an 8 GiB host
pool and prefix caching disabled. Use the same settings without the HiSparse
attention/connector flags for its device-only control. Validate HumanEval first
64 at concurrency 64, then require successful warmup before timed requests.
The short case is input 4096/output 1024, 64 requests at concurrency 64; warmup
uses 64 requests with output 128. No profiler runs in the timed window.

Track DFly acceptance, actual H2D misses/bytes, running requests, preemptions,
TTFT and TPOT. Enabling HiSparse alone does not prove host swapping. Setting
64 maximum sequences does not guarantee enough KV capacity to run all 64.
Neither a 5% HiSparse regression limit nor the overall throughput target is
certified by these CPU checks. The scoped serving results below supplement
the component tests; they do not certify the overall optimization target.

### First paired serving result, 2026-12-06

Both servers used the same frozen Core/Adapter, TP4, DFly5, Graph mode,
memory policy and request counts described above. Each warmup completed 64/64.

| Metric | GPU-only | HiSparse candidate |
|---|---:|---:|
| Successful timed requests | 64/64 | 64/64 |
| Output tokens/s | 509.76 | 769.76 |
| P95 TTFT, ms | 74889.44 | 36516.50 |
| P95 TPOT, ms | 105.19 | 73.92 |
| DFly accepted draft tokens | 76.14% | 79.31% |
| Mean accepted length | 4.81 | 4.97 |
| Preemptions | 0 | 0 |
| HumanEval first64/C64 | 64/64 | 63/64 |

The single failed HumanEval/47 generated an incorrect even-length median;
it was an assertion failure, not a sandbox timeout. The score difference is
1.5625 percentage points. This does not establish that the difference is noise.

This is one HiSparse-on/off comparison with GPU-resident KV, not an isolated
before/after DMA speedup. No H2D was observed in this short workload. The older
fixed 12GiB/128-request cohort is different and must not be used as this run's
denominator. This table does not qualify the actual-swap 5% limit or the
overall 150% throughput target. DFly counters span the whole CLI invocation,
including its initial single-prompt check; throughput and latency come from
the CLI's timed 64-request result.

The final byte-identical production source was repeated with the same settings:
HumanEval 64/64, output 724.24 tok/s, P95 TTFT 36178.88 ms, P95 TPOT 68.05 ms,
DFly acceptance 77.81%, mean accepted length 4.89, zero preemptions. Retain
both candidate runs rather than selecting the higher throughput result.

### Forced host-path coverage

The automatic-KV 64K/C16 functional run completed 16/16 requests but did not
produce observed H2D, even after a separate metrics drain. It is not evidence
of host swapping.

A separate run kept the same model, DFly5 and Graph configuration and set
`--kv-cache-memory-bytes 3221225472` solely to force host residency. With
four concurrent 65536-input/1536-output requests, all 4/4 completed with zero
preemptions. Native cumulative snapshots after a separate C1 decode drain
reported 13674960 misses and 8970773760 H2D bytes. These counters cross phases,
so this is actual-transfer evidence, not an exact long-window byte volume or
a warmed latency comparison. HumanEval first64/C64 in this constrained-cache
service was 63/64 (HumanEval/47). Runtime logs show FULL and PIECEWISE execution.
The three-GiB budget is a functional test, not a recommended deployment size.

Installed HiSparse portable checks passed 78 tests and 21 subtests, with three
hardware-marked cases deselected and no JUnit skips/failures/errors. The full
4033-case first portable attempt was interrupted after the test harness suspended
its process tree and caused a 90-second subprocess timeout. The identified
fork-after-active test passed on an unsuspended isolated rerun. The subsequent
unsuspended full run finished 3931 passed, 42 failed, 29 errors, 31 skipped and
60 deselected, with 233 subtests passed. This is not a passing portable gate.
Correcting the isolated CI venv's old Adapter Python and missing dependencies
cleared 35 failed nodes. The remaining seven failures and 29 errors reproduced
on unchanged Plugin ef357fcb. Eleven skips need a missing private checkpoint,
one needs the PD-proxy path, and 19 are GPU cases selected by the baseline
portable runner. These findings remain visible; no unrelated test or runner
policy was weakened here. The latest-Adapter HiSparse lane again passed 78
tests and 21 subtests, with three hardware cases deselected and no JUnit skips.

Native large-host-region registration also requires the companion
[Adapter #295](https://github.com/HYGON-AI/adapter-das/pull/295) fix and its rebuilt
`hisparse_ops` library. The Python planner cannot repair that native range query.

### Adapter-main serving cohort and Eager-control diagnosis

The separate Adapter Python 7053dad8 cohort used the same Core g6d95a5,
native companion library, Plugin production source, TP4, DFly5, Graph mode,
automatic KV utilization 0.85 and 4K/1K/C64/64-request protocol. Both warmups
completed 64/64. GPU-only measured 439.65 tok/s, P95 TTFT 74875.47 ms and P95
TPOT 106.96 ms; HiSparse measured 745.56 tok/s, 36221.22 ms and 71.57 ms.
Both timed runs completed 64/64 without preemption. The single-pair throughput
gain is 69.6%; it is neither an isolated DMA speedup nor real-swap qualification.
DFly acceptance for the performance CLI was 70.83% versus 78.06%, including its
initial single-prompt check. Retain the older Adapter ga1565e cohort separately.

Inspect raw HumanEval stop reasons and generation budgets before attributing
score differences to a kernel. The original GPU-only failure, HumanEval/39,
hit the 8192-token output limit and produced incomplete non-code text.
HiSparse's /32 and /47 ended normally with incorrect generated code. All
protocols use EvalScope 1.15, first 64 task IDs, C64, temperature/seed zero,
max_tokens 8192 and thinking_token_budget 4096. Do not discard the first
62/64 candidate result or replace it with a later passing repeat.

The default Eager control exposed a separate environment problem: the frozen
Core `_C_stable_libtorch.abi3.so` has 26 HIP bundles listing only gfx938,
while this host is gfx936/80CU. The pristine wheel binary SHA256 is
`79400f2a58ed956271074f06c61e4744879ccbef7cddf4ed3863d13fbdfd6e22`.
Its registered CUDA RMSNorm kernel left all finite sentinel elements
unchanged in isolated 1x3072, 64x3072 and 4x1024 calls. Earlier eight
shape/stride cases on the inspected library likewise retained their NaN
sentinels. Disposable Eager-only hooks observed NaNs at
target `model.layers.1.self_attn.post_proj_norm`, also affecting draft layer 0.
The 64-request Eager run was aborted without an accuracy score after repeated
zero-acceptance windows. A single 16-token completion also emitted corrupt
text and requesting logprobs returned a NaN serialization error.

The initial `llvm-objcopy --dump-section` inspection omitted an output ELF
path and rewrote two inspected input libraries. This inspection mistake was
corrected: both the private g6d95a5 prefix and older global g7364da library
were restored atomically from their corresponding wheel files after checking
that no process mapped either path. Installed RECORD hashes now match.
Inspection-copy SHA256 `d911e4d4...` is not the pristine wheel checksum above.
Read-only extraction using an explicit separate output path and the three
pristine native calls independently reproduced the architecture/no-write
findings. The initial Eager failure at 21:27 preceded inspection at 21:52.
No model result depends on assuming the rewritten inspection copy was
identical to its original package artifact.

Kernel/schema registration, Fake/Meta compilation and a working Graph server
do not establish native execution on the actual card. Qualify the compiled
architecture and real numerical writes before accepting an Eager reference.
An explicitly labeled Eager `custom_ops=none` control with RMSNorm and
fused-add RMSNorm IR priorities set to `native` matches the Graph provider
choice and helps isolate this package problem; `custom_ops=none` alone does
not override those IR priorities. This is not a repair
of the original binary or an extra requirement for the production Graph command.
No Core source was changed and the synchronized diagnostic hooks are not shipped.

The explicit Torch-native Eager diagnostic completed 64/64 with normal stop
reasons, no output-limit truncation and 36.11% DFly token acceptance. This
isolates the invalid native reference; it is not a pass for default Eager
using the original binary.

For a second counterfactual, the exact Core source commit
`6d95a597b81ebbdb8e5ac4eb561f7b9baf09ff51` was rebuilt with
`CMAKE_HIP_ARCHITECTURES=gfx936;gfx938`. All 8532 archived source files were
unchanged. Four extensions were staged in a private copy of the original
Core prefix, with all 2993 Python files unchanged; the global installation
and other services were retained. The first HIP bundle in each rebuilt
extension lists both targets. Actual hardware checks were gfx936 only.

The build used installed Torch 2.13.0, Python 3.12 and the actual DTK compiler
reporting dcc 26.04 / clang 17. A missing link-time `librt.so` path was resolved
through a build-local symlink to the installed `librt.so.1` and a generated
Ninja-file path replacement. No Core source, Torch header or system-library
path was patched. The source's existing CMake logic patched its own shadow
headers under the build directory. RMSNorm at shapes 1x3072, 64x3072 and
4x1024 and SiLU-and-multiply at 16x6144 passed finite-output and reference
comparisons using the final staged `_C_stable_libtorch` on gfx936. This is
limited numerical coverage, not validation of all registered native ops.
Five additional native checks passed: fused-add RMSNorm at one and 64 rows,
TopK softmax with and without renormalization, and Flash KV writing with
`kv_cache_dtype=auto`. A separate bare-Core `fp8_e5m2` Flash-writer call
explicitly rejected that dtype; it is not a passing FP8 check and does not
exercise the serving model's separate `fp8_ds_mla` path. Worker process maps
confirm the default Eager control loads extensions from the staged prefix.

The final rebuilt extension hashes are:

| Extension | SHA256 |
|---|---|
| `_C.abi3.so` | `f18087c4103f392f0167eef608b2f431284c7c8b3057c28f054b445b22289091` |
| `_C_stable_libtorch.abi3.so` | `eda0b85d7505a89bed48a96d17648b061ab1df9c6602ad627e31bba5e18d69df` |
| `_moe_C_stable_libtorch.abi3.so` | `524c426c8d8a853f45b241a4eb7b84b487e467fef0f7c27e3aa6bab1994d32a3` |
| `_rocm_C.abi3.so` | `0b215c47267aed4a7efd939493f0d9a48b534260a5175edd93c8d50b6c1f6050` |

Default Eager and HiSparse Graph controls using these rebuilt binaries form a
new cohort, recorded below separately from the original binary's Graph
scores and performance. A successful leaf probe alone would not qualify
either whole-model path or establish that architecture was the only
difference between the old and new native builds.

### Repeated HumanEval results on the frozen Adapter-main cohort

| Path | All completed first64/C64 scores |
|---|---|
| GPU-only FULL_AND_PIECEWISE, DFly5 | 63/64, 64/64, 64/64 |
| HiSparse FULL_AND_PIECEWISE, DFly5 | 62/64, 64/64, 64/64, 64/64 |
| Default Eager using the unmatched native library | Aborted, unscored |
| Explicit Torch-native Eager diagnostic, original Core prefix | 64/64 |

The three fresh HiSparse repeats all passed 64/64, including /32 and /47.
GPU-only /39 did not recur in either repeat. Input prompts, task IDs,
generation config, dataset and EvalScope adapter hashes match. Fresh work
directories, disabled result reuse and independent sandbox jobs are retained.
Repeated execution does not expand the number of distinct tasks beyond 64.

This shows run-to-run variation and no persistent failure in this task subset;
it does not prove that every difference is numerical noise or that every run
meets a 3-point limit. In particular, the original 62/64 against a 64/64
reference differs by 3.125 percentage points and must remain visible.
HumanEval DFly acceptance was 35.79-37.08% in the three GPU-only rounds and
35.65-35.98% across the four HiSparse rounds. These coding counters exclude
the preceding smoke requests; they must not be compared directly with the
random-throughput CLI acceptance percentages above.

### Matched precision using the rebuilt native artifacts

Both controls retain the same Adapter Python 7053dad8, Plugin production
source db9e970, companion HiSparse native library and HumanEval protocol.
The default Eager control uses target and draft `enforce_eager=true` with
the platform's unchanged `vllm_c,native` IR priority; it has no diagnostic
`custom_ops=none` or native-first IR override. The candidate uses HiSparse,
target/draft Graph and `FULL_AND_PIECEWISE`, with capture sizes through 384.

| Rebuilt-Core path | HumanEval first64/C64 | Output-limit truncations | DFly accepted/drafted tokens |
|---|---|---|---|
| Default Eager, GPU-only, DFly5 | 64/64 | 0 | 36.3027% |
| HiSparse FULL_AND_PIECEWISE, DFly5 | 64/64 | 0 | 36.2986% |

Every completion stopped normally. Dataset, task IDs, prompt content,
generation config and EvalScope adapter hashes match. Protocol SHA256 is
`a611f5d99aa647003c98de939390914d775bbace6d9d35d085b752df3eb2d365`.
Only 28/64 final answers were text-identical, while all passed their canonical
tests; no claim of bitwise or text determinism follows. The identical pass
rates qualify this short task subset, not long-context swapping accuracy.
The original 62/64 result and all other rounds remain in the preceding table.

The final service remains on cards 0-3 with HiSparse, DFly5 and
FULL_AND_PIECEWISE. All six model processes load their Core extensions from
the new private prefix. All 310 Plugin production Python files match the MR.
The actual isolated prefix order for this latest precision cohort is:

```bash
export PYTHONPATH=/dev/shm/hy4-core-g6-dual-site-94b_zj9u/site:/dev/shm/hy4-hisparse-layout-final-site-ayvh22/site:/dev/shm/hy4-hisparse-native-overlay-FDPe0V:/tmp/hy4-hisparse-layout/venv/lib/python3.12/site-packages:/usr/local/lib/python3.12/site-packages
```

This is a private exact-source native rebuild, not a newly published wheel.
Server/client evidence pointers are `precision-{eager,hisparse}-dual-*` under
`/tmp/hy4-hisparse-ab-20261206` on 811_serve_02. Read the active container
stage from `precision-hisparse-dual-server.txt` rather than assuming a suffix.

The earlier synthetic throughput values belong to the original binary
cohorts. Re-baseline performance before attributing them to this rebuild.
Real-swap long-context quality, the <=5% latency-loss target and the 150%
throughput-gain target are not completed by this precision comparison.
