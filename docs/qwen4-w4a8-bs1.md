# Qwen4 packed W4A8 BS1 decode

This opt-in plugin profile serves the static TP1 Qwen4-35B-A3B SlimQuant
checkpoint on gfx938 with vLLM 0.33. Packed INT4 routed expert weights retain
their native W4A8 GEMMs. Qualified dense INT8 kernels also support the shared
experts and private full-vocabulary draft head. The target head remains BF16.

## Configuration and numerical contract

Enable `HCU_QWEN4_W4A8_TINY_MOE=1` for tiny routed batches and
`HCU_QWEN4_W4A8_BLOCK=1` for the qualified three-row MoE block. Admission
checks model architecture, geometry, dtypes, strides, static prepared weights,
TP/PP/DP1, router semantics and native BM16 layout. Unsupported cases retain
the original module forward. The static vLLM 0.33 path rejects a reload after
preparation before any weight mutation.

Router/input quantization and routed/shared activation quantization share
launches while retaining distinct native rounding/scale contracts. Routed
INT8 uses `max(amax, 1e-10) * (1 / 127)` with nearest-even rounding. Shared
dense INT8 retains `amax / 127` and zero-input scale zero. Routed reduction
rounds to BF16 before adding shared output. The qualified M3 native down
projection uses mode 21201102. Corrected input/block probes cover 96 actual
target/MTP numerical states each and are bitexact to the native reference;
the paired activation quantizer passes 48 bitexact states.

HC uses its existing M3 MFMA profile. The experimental M3 GEMV was rejected.

The W4A8-admitted full-vocabulary M1 INT8 head uses BN8 / one warp. This changes launch geometry only. The 21-profile sweep passes 126 bitexact dynamic graph states against BN4 / two warps on actual full-head weights; its component speedup is about 2%, not a full-model TPS claim.

The M3 block also combines routing completion with the independent shared up
projection, and routed activation quantization with shared activation/down/
expert-gate computation. Native INT4 up/down projections are unchanged. The
shared up projection multiplies the two FP32 scales before multiplying the
INT32 accumulator, matching native hipBLASLt rounding. The shared down
projection retains `(acc * input_scale) * weight_scale` and its BF16 boundary.
The two scale orderings intentionally differ.

Route/shared-up qualification passes 112 target/MTP graph states; its 512 MiB
weight-rotation timing is 11.181398 -> 6.969995 us. Paired activation/shared-
down qualification passes 48 states; its 512 MiB timing is 8.839602 -> 8.062884
us. The combined block passes 96 bitexact states across target layers 0/19/39
and MTP, including dynamic routes, padding and NaN padding. Four block
measurements improve from 61.98-63.05 to 56.74-57.70 us. These are component
timings. The measured serving TPS below remains the full-model performance
evidence. The independent serving trace confirms both combined kernels run.
QSA retains the original combo dispatch with M3 split 16 and short-tail off.
The rejected QSA tuning is absent from this change.

## Measured validation

Final run: `/pod/workspace/qwen4/logs/w4a8-bs1/20261208-004345`

| Measurement | Decode TPS | Mean TPOT, ms | HumanEval pass@1 |
| --- | ---: | ---: | ---: |
| Final run | 269.925066 | 3.704731886 | 154/164 (93.90%) |
| Same-configuration repeat | 260.336974 | 3.841175477 | 154/164 (93.90%) |
| Warm-cache third n40 | 269.325041 | 3.712985603 | Not rerun; same source/service |
| Prefix-cache reset n40, first | 274.135659 | 3.647828978 | Not rerun; same source/service |
| Prefix-cache reset n40, repeat | 269.416612 | 3.711723615 | Not rerun; same source/service |

The original two equal-size validations aggregate to 265.044335
decode TPS. The third n40 was added after the second result exposed
acceptance-driven variation. Two additional n40 runs were then declared
before measurement, resetting only this idle service's prefix cache before
each warmup. These controlled initial-state runs aggregate to
271.755650 TPS. All five n40 runs, including the slower warm-cache repeat,
are retained above; their pooled mean TPOT corresponds to 268.550883 TPS.

The first two runs have approximately 9.734 / 9.739 ms per decode iteration
(mean TPOT multiplied by aggregate MTP acceptance length, an approximation).
Their acceptance lengths are 2.627 / 2.535. Measured prefix-cache hit ratios
including warmups are 3.7109375% / 77.9296875%. Cache state can change the
prefill path, but the third warm-cache run recovers throughput; cache alone
is not established as the cause. Historical W8A8 bench-1/bench-2 have those
same respective cache-hit ratios and acceptance lengths 2.647 / 2.643.
The controlled reset results characterize a specified initial state rather
than establishing identical throughput for every warm-cache request stream.

All five measurements use official `vllm bench serve`: random 8192 input / 1024 output,
40 successful requests, concurrency 1, warmup 2, seed 42, temperature 0,
ignore-EOS. TPS is `1000 / mean_tpot_ms`; every request length and error is
checked. Full164 uses unchanged prompts, sampling, post-processing and
timeouts, and both runs have zero truncations. All 164 completion records
are byte-identical between the two HumanEval runs. Baseline W4A8 measured
160.781699 TPS and 153/164 twice. These measurements assess the combined
profile; they do not establish that every individual optimization improves
HumanEval or that quantization alone explains an accuracy difference.

Serving keeps native learned MTP2, all 248320 vocabulary rows, FP8 E4M3 main
KV, FP8 indexer KV, GPU PLE, FULL decode graphs and
`HIP_GRAPH_ACCUMULATE_DISPATCH=0`. Native acceptance is unforced. Audits,
source manifests and an independent serial trace accompany the results.
No vLLM source or installed native library was changed.

Historical full-vocabulary W8A8 references are 269.184325 / 269.926927 TPS
on physical GPU2. W4A8 uses physical GPU3 / port 8001. The final memory target
is 0.36 (early runs used 0.55), retaining the 16K context and cache types.
This is a historical comparison across physical GPUs; natural MTP acceptance
also varies between requests/runs. An equivalent full-vocabulary W8A8 full164
accuracy measurement has not been established by this work.

## Reproduction

Repository: `/pod/workspace/qwen4/codes/vllm-plugin-das-w4a8`

Branch: `dev/qwen4-35ba3b-w4a8`, based on
`e4c2b4be44432a89d6322b8b9807975436b2b18b` from
`dev/qwen4-35ba3b-bs1-tpot`. This independent clone has its own Git metadata
and no shared tracked-file inodes with the original checkout.

Model: `/model_fast/Qwen4-35B-A3B-w4a8-slimquant`

Runbook, isolated environment, launchers and experimental evidence:
`/pod/workspace/qwen4/experiments/w4a8-bs1-20261207/qwen4_w4a8_runbook_20261207.md`.

`service.json` records the exact argv and resolved environment; the five
benchmark files, two HumanEval directories, worker audits, source manifests
and trace retain the validation evidence. Experimental candidates remain
outside the repository.


## HC M3 MFMA follow-up, 2026-12-08

Latest verified service: `/pod/workspace/qwen4/logs/w4a8-bs1/20261208-102013` on GPU3 / port 8001.

The strictly admitted W4A8 TP1/gfx938 profile can use two warps for M3 HC
down MFMA with `HCU_QWEN4_W4A8_HC_DOWN_2WARPS=1`. The flag defaults to off
and permits identical-source A/B and rollback. BN32, BK128, split16,
stages2, BF16 rounding, SiLU boundaries and stream sum order are retained.
W8A8 and M4 MFMA retain four warps. The runtime audit reports the selected
M3 warp count. All three source changes are confined to this plugin.

Actual target W4 checkpoint HC weights pass 144 dynamic bitexact states
across three target/MTP mixers, M3/M4 and strides 8192/8224, including NaN
padding. The 830472192-byte down+up weight bank measures 16.097476 ->
15.098315 us (6.21% lower component time). The three HC weight sets match
the earlier local W8 fixtures by SHA. The retained split and numerical
boundaries distinguish this tuning from the rejected HC GEMV experiment.

A calibrated graph read reaches 2.079 TB/s effective payload bandwidth;
this is a measured kernel reference, not theoretical peak or serving HBM
utilization. Idle mem_busy_percent=100 is unsuitable for that purpose.
Calibrated hipprof TCC read counters show about 4.508 MB per cold HC down
dispatch for both profiles, supporting a scheduling benefit without lower
weight traffic. rocprofv2 counters failed calibration and are discarded.

The fresh independent 24-iteration trace has the same 22968 kernels and
1968 HC down calls. Mean HC down time changes from
7.771678 to 7.018507 us
(-9.69%). Total profiler kernel time changes from
242854.572 to 242190.869 us.
These samples verify execution and component timing; profiler sums are
not serving TPOT, and changes in other kernels are not attributed to HC.

| Measurement | Decode TPS | Mean TPOT, ms | MTP acceptance length | Full HumanEval |
| --- | ---: | ---: | ---: | ---: |
| HC two-warps | 270.875263 | 3.691736154 | 2.631055 | 154/164 (93.90%) |
| Same-configuration repeat | 272.766862 | 3.666134485 | 2.641558 | 154/164 (93.90%) |

Both official benchmarks use the unchanged n40 8192/1024 protocol above.
The two equal-size runs pool to 271.817771 TPS from their mean TPOT;
TPS remains 1000 / official mean_tpot_ms. Approximate iteration times
(mean TPOT multiplied by the official measured-request acceptance length)
are 9.713160 / 9.684307 ms.
Metrics deltas also include warmups and are recorded separately.

Both complete164 evaluations have zero truncations and byte-identical
completion files versus the previous accepted baseline. All prior slower
benchmarks remain recorded above. The previous five-run pooled reference
is 268.550883 TPS; small serving differences remain
within historical run/acceptance variation. The evidence supports the HC
component tuning, not a large or statistically isolated whole-model gain.

Container vLLM 0.33.0, native learned MTP2, full vocabulary 248320, main
FP8 E4M3 KV, FP8 indexer KV, GPU PLE and decode graph settings remain the
same. All 2993 installed vLLM Python files, the private native library and
the HumanEval runner match their recorded SHA manifests. The original
plugin checkout and its concurrent QSA edits are untouched.

Evidence: `/pod/workspace/qwen4/experiments/w4a8-bs1-20261207/trace-bandwidth-20261208/hc-serving-analysis.json`,
`hc-trace-comparison.json`, `hc-w4-weight-qualification.json`, calibrated
counter files, and this run's source manifests, runtime audits, benchmark
JSONs, full HumanEval responses and trace. Reproduce with
`/pod/workspace/qwen4/experiments/w4a8-bs1-20261207/trace-bandwidth-20261208/start_hc_service.py` while GPU3 / 8001 is free; the launcher explicitly
enables the flag. Use the same launcher with flag 0 for the original HC
geometry. Do not modify installed vLLM or native libraries.
