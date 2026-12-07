# Exact metadata and HC operand-order phase, 2026-12-07 08:34:29

Goal500 active/unmet. Current retained service:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135/prefix131072-restored; health200. Current formal measurement:257.249903314 puredecode TPS /TPOT3.887270654ms, 40 realBS1/8192input/1024output requests. Excludesprefill/firstSSE; slow requests retained. Quality is configuration-specificsmoke10; no historical full164 transferred.

## Exact metadata whole-model trial

Owner fixture passed49cases/13guards with explicit mocked configuration/policy objects and actual native input/sampler paths. Two default-off owners preserve native fallback and explicit per-call metadata. Serving command and all source retained at/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135. Decision:Exact metadata combination did not clear0.5pct plus independent-repeat end-to-end gate.

Formal results:

- /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135/metadata-combination: 258.255423900TPS /3.872135520ms, 80requests, smoke10/10.
- /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135/prefix131072-restored: 257.249903314TPS /3.887270654ms, 40requests, smoke10/10.

Separate actual trace comparisons contain before/after kernel name-counts and graph counts; profiler durations are not clean TPS. A component saving is not automatically a service gain. Independent40 is required before any retained speed claim.

## HC original-storage operand reversal

Actual82checkpointbanks, synthetic changed M3/M4 hiddenstates; original tiled/splitK projection and all BF16/SiLU/mix cuts are comparison references. Changes only MMAC operand orientation. Tests require full down and full output bitwise equality before timing. No tolerance loosened. Component does not change online service.

Qualification checks:288; numerical failure records:0; qualified ablations:[{'swap_down': True, 'swap_up': False}, {'swap_down': False, 'swap_up': True}, {'swap_down': True, 'swap_up': True}].

| Ablation | M | baseline us | candidate us | wins/12 |
|---|---:|---:|---:|---:|
| down | 3 | 15.750234 | 16.163079 | 0 |
| down | 4 | 15.624866 | 15.891045 | 0 |
| up | 3 | 15.752998 | 16.116087 | 0 |
| up | 4 | 15.624703 | 16.195923 | 0 |
| downup | 3 | 15.754135 | 16.221615 | 0 |
| downup | 4 | 15.630558 | 16.306655 | 0 |

Resources and full paired samples retained at/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hc-operand-order-080835. Timing covers down+finish+up+mix across82rotatedbanks. No actual-model numerical quality, serving TPS, peak-compute fraction or HBM saturation is inferred from these timings. Counter collection is a distinct process and requires explicit kernel/geometry/replay selection.

## Separate M3 hardware counters

# Independent M3 HC operand-order counters

Independent actualcheckpoint layer0 weights/synthetic stridedM3 hidden.2warmups/3formal calls perablation alignedby entire filtered kernel-name/grid/workgroup sequence across3passes. xprofseparate. Onlyfinal3permode retained.

| ablation | kernel | HBM GB/s | tool HBM % | CU active % | BF16 MMOP GFLOP/s |
|---|---|---:|---:|---:|---:|
| retained | hc_down_mfma | 483.078 | 18.144 | 37.397 | 15470.793 |
| retained | hc_down_finish | 14.358 | 0.539 | 1.635 | 0.000 |
| retained | hc_up_mix_tiled | 502.445 | 18.872 | 40.537 | 8065.969 |
| qualified-up | hc_down_mfma | 483.078 | 18.144 | 38.776 | 15728.640 |
| qualified-up | hc_down_finish | 14.983 | 0.563 | 1.544 | 0.000 |
| qualified-up | up_weight_left | 484.189 | 18.186 | 40.366 | 7358.428 |

- Probe manifest down_useful_ops field counts272 outputs and includes12 padding rows; model-useful projection count uses260. Original manifest preserved.
- MMOP BF16 includes M16 instructionpadding, unlike actual M3 model projection count; neither has a verified same-device peak fraction.
- Projection GFLOP/s here uses separate compute-pass profiler time, not an unprofiled kernel event. It is not cleanTPS or a compute-peak utilization fraction.
- HBM GB/s and toolpercent use memorypass; CU/VALU use utilpass; do not combine their times or infer unique hardwarecause.
- 1GiBflush precedes formalhostcalls, but profilerreplay can warmcache. Actual live-model utilization is not measured.


Raw memory/compute/util reports and xprof are under/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hc-operand-counters-081639. Measurements are independent actual-checkpoint/synthetic-activation probes, not live-serving counters. CU activity is not useful arithmetic peak utilization. No verified same-device useful compute denominator is available.

Only plugin implementation/source edited; no commit/push. vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. Native learnedMTP2; no periodic/synthetic proposals; HIP_GRAPH_ACCUMULATE_DISPATCH=0; sharedstreamsoff. All formal/component GPU work sequenced and successful component request counters unchanged.
