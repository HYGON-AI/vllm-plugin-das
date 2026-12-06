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
4033-case portable attempt was interrupted after the test harness suspended
its process tree and caused a 90-second subprocess timeout. The identified
fork-after-active test passed on an unsuspended isolated rerun; the entire
portable tier has not passed; an unsuspended rerun starts after serving tests.

Native large-host-region registration also requires the companion
[Adapter #295](https://github.com/HYGON-AI/adapter-das/pull/295) fix and its rebuilt
`hisparse_ops` library. The Python planner cannot repair that native range query.
