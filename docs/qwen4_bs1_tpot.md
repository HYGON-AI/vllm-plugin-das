# Qwen4 gfx938 BS1 decode TPOT experiment

Branch: `dev/qwen4-35ba3b-bs1-tpot`, forked from `dev/qwen4-35ba3b` at `bff8af70038b7d78671d36c55b2abd1e9d1635a7`.
Host/container: nmz30 / lwc-qwen4-test-2610. Workspace: `/pod/workspace/qwen4`.

## Measurement contract

Single GPU, TP1, BF16 model/expert weights, FP8 E4M3 KV/indexer, CPU PLE offload, MTP3. No weight quantization or TP change. `HIP_GRAPH_ACCUMULATE_DISPATCH=0` is explicit in every experimental launch.

BS1, 8192 input tokens, 1024 output tokens, 20 measured requests after one warmup, seed 8193, temperature 0, ignore EOS. Benchmark and profiler run sequentially. Actual token lengths must match before accepting a result.

**Exclude prefill from the reported decode throughput.** For each request, TPOT is `(last_token_time - first_token_time) / (output_tokens - 1)`. Report `1000 / mean_tpot_ms` and TPOT percentiles. The benchmark's `output_throughput` divides by wall time including prefill and must not be used as the decode acceptance metric. MTP ITL measures gaps between emitted chunks, so it is not interchangeable with per-token TPOT.

## Final verified 20-request result

Experiment: `logs/bs1-tpot/20261204_160405/combo-tinymoe-m2-gy-fresh-173143`.
Evidence: `verified-result.json`, `bench-8k1k-n20/benchmark.json`, `decode-summary.json`, `source-hashes.json`, `output-smoke.json` and the decode trace.

| Metric | Result |
|---|---:|
| Completed / failed | 20 / 0 |
| Actual input/output per request | 8192 / 1024 |
| Mean TPOT | 6.533533612 ms |
| Decode tokens/s, excluding prefill | **153.056532555** |
| P50 TPOT | 5.266075948 ms |
| P95 TPOT | 9.575964062 ms |
| P99 TPOT | 9.795481632 ms |
| Slowest request TPOT | 9.850361024 ms |
| Slowest request decode tokens/s | **101.519121738** |
| MTP mean acceptance length / acceptance rate | 3.0239185 / 67.46395% |

All 20 measured requests exceed 100 decode tokens/s in this run. This is a result for the stated workload and sample, not a guarantee for every future request. The average is the reciprocal of mean request TPOT, not the arithmetic mean of per-request TPS. Qualification covers operators/Graph replay and Chinese/English smoke responses (Beijing/42); no full-model accuracy suite was run.

This final run used a fresh per-experiment compile cache. The 24-iteration steady decode trace contains 744 skinny projections: **720 GDN projections** (30 layers x 24 target iterations), mean 31.741 us, plus 24 target LM heads, mean 532.785 us. It also contains 72 draft GEMVs (503.568 us mean), 1032 calls each to tiny-MoE gate/up, down and combine, and 312 sparse-QSA split kernels. This establishes selection of the new GDN path, beyond constructor logs.

GPU trace span is 498.407 ms versus 541.562 ms for the first LM-head-qualified run, a 7.97% reduction. Decode TPS increases 16.85% (130.98 to 153.06), with a concurrent MTP acceptance change; do not attribute the entire serving improvement to kernel timings alone.

The service is left running on GPU0. The 120-second memory watcher remains active. Saved launch overrides include `HIP_GRAPH_ACCUMULATE_DISPATCH=0`, BF16 model/expert weights, MTP3 and independent `VLLM_CACHE_ROOT`.

## Earlier verified result before the MoE/GDN combination

Artifact: `logs/bs1-tpot/20261204_160405/lmhead-recover-164334/bench-8k1k-n20/benchmark.json` and `decode-summary.json`.

| Metric | Result |
|---|---:|
| Completed / failed | 20 / 0 |
| Actual input/output per request | 8192 / 1024 |
| Mean TPOT | 7.634659570 ms |
| Decode tokens/s, excluding prefill | 130.981609698 |
| P50 TPOT | 7.432444049 ms |
| P95 TPOT | 10.635453892 ms |
| P99 TPOT | 10.890059972 ms |
| Slowest request TPOT | 10.953711492 ms |

The mean exceeds 100 tokens/s. Several requests remain below 100 tokens/s, so the tail is not yet qualified as above 100 for this version. The original baseline 20-request attempt was interrupted/profile-contaminated and is exploratory only.

## Intermediate combination with reused AOT cache

Artifact: `combo-tinymoe-m2-gy-171824/bench-8k1k-n20/decode-summary.json`.
20/20 completed, mean TPOT 6.199372033 ms / decode 161.306660526 tokens/s; P50 5.373859409 ms, P95 8.534352084 ms, P99 9.771789213 ms. One request remained at 10.081148496 ms (99.195 tokens/s).

The trace confirms 1032 tiny-MoE calls and 24 matrix-tiled target LM-head calls. It does **not** qualify GDN installation: only 24 skinny projections are present, while 720 old GDN BLAS calls remain. Startup logged a direct load of pre-existing AOT artifacts even though the constructor installed 30 GDN methods. This motivated an isolated compile-cache rerun.

GPU trace span changed from 541.562 to 525.697 ms for the captured window (~2.9%). Serving mean decode throughput improved 23.2%, but MTP mean acceptance length changed from 2.7404 to 3.3628 (acceptance rate 58.0% to 78.8%). Do not attribute the entire serving gain to faster kernels; BF16 reduction changes can alter subsequent generation/acceptance.

## Implemented paths

- `low_latency.py`: row-parallel BF16/FP32-reduction GEMV for one-row LM head. For exact Qwen4 vocabulary shape, M2-4 use a 16x64x128 matrix tile adapted from the reference skinny kernel. Original dispatch remains for unsupported layouts, dtype, bias, and larger M. Preserve the embedding method API by subclassing `UnquantizedEmbeddingMethod`.
- `HCU_QWEN4_SKINNY_GDN=1`: use the same matrix tile only on Qwen4's unquantized `in_proj_qkvz`, raw BF16 shape 12288x2048, M1-4. Install on 30 GDN layers. Opt-in; enabled and verified in the final run.
- `low_latency_qsa.py`: reuse upstream QSA compute and merge kernels; specialize gfx938 launch geometry to BM16, BN32/splits32 for one row, BN64/splits16 for 2-4 rows, BN64/splits1 above that. Exact layout/dtype guards retain fallback. Opt out with `HCU_QWEN4_QSA_PROFILE=0`.
- `low_latency_moe.py`: opt-in `HCU_QWEN4_TINY_MOE=1`. Direct selected-expert BF16 GEMV, fused SiLU/up product, down projection, weighted reduction for exact E256/H2048/I512/top8/M1-4. FP32 accumulation with BF16 intermediate storage. Preserve all vendor bridge semantic/layout/scale checks. Install after vendor `prepare()` publishes its operator; the model constructor can precede publication. Repeated preparation is idempotent. All other cases retain the original operator.
- `startup_reservation.py`: optional allocator reservation, disabled by default. `HCU_QWEN4_STARTUP_RESERVE_GIB=68` reserves reusable allocator memory during CPU PLE initialization, then weights consume the cached memory. It does not change tensor precision. Bound by the configured GPU budget/free memory and single-GPU topology.

`HCU_QWEN4_DECODE_LM_HEAD=0` disables the custom head. Batch-invariant mode skips the optimized installation. Required adapter extension variable is `HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS`.

## Reference branch review

Read the user-provided `guanyu1998/vllm-plugin-das` branch `gy-deepep-ht-ll`, HEAD `8caed89323d1a1f3e8990fc226d769236df09070`, using the GitHub API after Git transport failures. Retain downloaded commit JSON/diffs locally for review.

- `431e3800f02bd704db8944c469f8195e84479a48`: GDN AITER/BoltOps/Triton provider routing, input ABI checks, null state index conversion, and opt-in logging. The current vLLM main has its own Qwen4 MTP recurrent kernel; importing a v0.28.1 monkey patch or setting its environment variable does not install that provider contract here. No unverified global backend substitution.
- `e552f021b55469825b52e7075aa7776d23b046a9`: dense FA / disable-QSA controls and MTP padding safety. Retain sparse QSA semantics for this BF16 baseline.
- `b038429926df347ecc9920c96cd174471ad68698`: sequence parallel MoE for TP/DP/EP. Not applied to TP1/DP1 without EP.
- `a25de7fb0cdf12811b99c7dc42f1c132492c70f1`: DeepEP HT SM budget binding. No DeepEP traffic in this single-GPU run.
- Reference `vllm_hcu/model_executor/layers/skinny_lm_head.py`: measured its actual kernel on gfx938, then adapted its matrix tile with row-stride support for the useful Qwen4 shapes. Retain one-row GEMV because it is faster on the full vocabulary.

## Numeric/Graph checks and microbench evidence

All figures are device Graph timing, not serving TPS. Full results under the experiment root:

- `lmhead-qualification.json`: padded weight, strided input, shape/bias fallback, embedding method hook and opt-out, changed input/weight replay.
- `qsa-profile-qualification.json`: BF16/FP8 E4M3FN, varied top-k widths and rows, invalid pages/indices/request slots, reused outputs, all-invalid zeros, shape fallback, Graph refresh. FP8 RMS relative error <0.0008; BF16 worst about 0.0023.
- `guanyu-skinny-integration-qualification.json`: exact GDN/vocabulary shapes M1-4, padded/strided inputs, three refreshed Graph replays per case, lazy MoE prepare/idempotence and GDN model hook. Worst projection RMS relative error <0.00008.
- `tiny-moe-bridge-qualification.json`: M1/2/4, input scales 0.1/1/3, unique selected experts, three refreshed Graph replays, compare actual patched bridge to vendor and independent FP32 equation. New kernel RMS relative error vs FP32 about 0.0032-0.0036; vendor about 0.0036-0.0039. This is operator qualification, not a full model accuracy suite.
- `guanyu-lmhead-microbench.json`: exact full-vocabulary head M1: original BLAS ~8380 us / one-row GEMV ~517 us / reference skinny ~584 us; M2: BLAS ~9265 us / GEMV ~680 us / skinny ~584 us; M3/4: BLAS ~636/628 us / skinny ~584 us.
- `guanyu-dense-microbench.json`: GDN 12288x2048, M4 ~56.6 to ~31.8 us. 2048x4096 regresses from ~14 to ~42 us, so it is deliberately left on the original dispatcher.
- `lmhead-skinny-microbench.json`: installed AITER `wvSpltK` ~6623 us at M1, slower than the custom GEMV. vLLM native `_rocm_C.wvSplitK` asserted on gfx938 in an isolated probe and is not selected.
- `tiny-moe-final-microbench.json`: exact BF16-rounded production kernel, M1 ~58.6 to ~41.3 us; M4 ~189.1 to ~126.1 us. Timing depends on expert routes and must be checked in the service trace.

## Hardware counters, XCompute and official optimization audit

See `qwen4_bs1_hotspots.md` for the detailed bandwidth/compute audit. Its machine-readable companion is `hotspot-roofline.json` in the experiment root.

Measured on idle matching devices: sustained streaming read 2.0716 TB/s, copy 1.8090 TB/s, large BF16 matrix multiplication 309.046 TFLOP/s, register-resident FP32 vector FMA 20.955 TFLOP/s. These are measured references, not theoretical peaks. Hardware counters were collected separately on GPU2 using matching-shape synthetic inputs; they are not counter samples from the serving request.

- LM head M1: measured HBM 1.973 TB/s (~95% of the read reference), VALU activity 72.23%, occupancy 75.75%. Useful FP32 FLOP/s and VALU activity use different definitions.
- QSA M4: measured HBM 119.71 GB/s, occupancy 15.57%, dependency wait 55.02%, 228 VGPR/thread. Both bandwidth and matrix throughput are low; resource pressure, sparse gather latency and dependency chains are next investigation targets. A wait percentage alone cannot establish a particular instruction-level cause.
- HC glue: occupancy below 1%; up-projection+gate fusion improved isolated M4 timing 8.85 to 5.82 us. Down+SiLU matrix-tile fusion regressed and was rejected. Neither probe was installed in the final service.

Read the supplied `xcompute-use.pptx` and followed its `xprof --enable-sqtt --target-tuple '{0.0}'` examples. Completed binary captures: `hotspot-counters/125500_python3.12.perf` and `qsa-sqtt/128344_python3.12.perf`. The latter includes speed-of-light, memory, compute, occupancy, instruction, scheduler and wave-state sections for QSA M1/M4. XCompute GUI Source/Wavefront inspection remains for follow-up; the `.perf` files have not been interpreted as text.

The supplied official article's fused MTP draft steps 2/3 and GPU metadata refresh are already implemented in this vLLM revision. The trace has 72 graph launches across 24 iterations, consistent with target / first draft / remaining drafts. Kernel-free intervals total 7.68% of the window; this does not assign CPU causality to every gap. CUDA PDL is not directly portable to HCU, and AMD FlyDSL HC cannot be enabled here without the missing runtime/device support. The article's B300 FP8 514-TPS setup is not a direct comparator for these BF16 random-input measurements.

## Reproduction

From `/pod/workspace/qwen4`, use the controller. `--extra` consumes the remainder, so put it last:

```bash
python3 scripts/bs1_tpot_experiment.py restart \
  --label bs1-combo-REPLACE_WITH_UNIQUE_LABEL --seqs 1 \
  --env MAX_MODEL_LEN=16384 --env GPU_MEMORY_UTILIZATION=0.55 \
  --env GPU_ID=0 --env HCU_QWEN4_STARTUP_RESERVE_GIB=68 \
  --env HCU_QWEN4_TINY_MOE=1 --env HCU_QWEN4_SKINNY_GDN=1 \
  --extra --safetensors-load-strategy eager
# Wait for /health, inspect non-empty Chinese/English output, then:
python3 scripts/bs1_tpot_experiment.py bench --label bench-8k1k-n20
# Wait for benchmark.json and verify success/actual lengths, then:
python3 scripts/bs1_tpot_experiment.py trace --label decode
```

The controller now gives every launch its own `VLLM_CACHE_ROOT` under the experiment directory. Runtime method replacement can otherwise reuse an old AOT graph; a constructor log alone does not establish selection. For direct launches, select a fresh cache root or `VLLM_DISABLE_COMPILE_CACHE=1` whenever switching these graph-affecting options. Do not delete other workloads' caches.

The controller saves the exact vLLM CLI in `bench-8k1k-n20/command.json`; `--random-range-ratio 0.0` is vLLM's fixed-length setting. The user's SGLang command uses a different ratio convention.

`scripts/bs1_gpu_watch.py` scans every 120 seconds. It may restart only this experiment's stopped service after a memory failure, on a GPU with sufficient free memory; it never terminates other GPU workloads. `active-experiment.txt`, `validation-state.json`, `validation.log`, `source-hashes.json`, service logs, benchmark JSON and traces establish the measured revision and state. A healthy server is not proof that a requested kernel was selected: verify names/counts in the trace.
