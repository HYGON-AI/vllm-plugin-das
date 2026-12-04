# Qwen4 BS1 hotspot bandwidth and compute audit

The service remains the verified 20-request 8192/1024 BS1 run: **153.0565 decode tokens/s excluding prefill**, mean TPOT 6.5335 ms, P95 9.5760 ms, worst 9.8504 ms (101.5191 tokens/s).

## Measurement scope

Service timings come from the 24-iteration decode trace. Hardware counters come from separate matching-shape synthetic invocations on idle physical GPU2 using DTK hipprof `--pmc memory`, `compute`, `wave`, and `util`. Raw xprof `.perf` files are retained for XCompute. GPU3 supplied reference ceilings on the same BW1100/gfx938 device type. These are **not counters from the serving request**; cold/warm caches, expert routing, serialization, replay and different clocks can change results. Do not substitute these timings for serving TPS.

The user-supplied `xcompute-use.pptx` (slides 5–11, 27–29) distinguishes per-precision VALU/MMOP throughput, hardware-unit utilization, memory hierarchy and resident-wave occupancy. Compute-utilization summaries must not add the percentages of different precision/pipeline types. Zero MMOP on a vector kernel does not mean zero computation.

## Measured sustainable references

- Streaming read: 2.0716 TB/s; read+write copy: 1.8090 TB/s (arrays 1–4 GiB, well above the 8 MiB L2).
- Large BF16 GEMM: 309.046 TFLOP/s; register-resident vector FP32 FMA: 20.955 TFLOP/s.
- References are measured sustained rates, not theoretical device peaks. The vendor HBM percentage below uses its own nominal peak; keep that denominator separate.

## Direct hardware counters from matching-shape probes

| Operator | HBM GB/s | Vendor HBM % | BF16 MMOP TF/s | FP16 MMOP TF/s | Occupancy % | Dependency wait % | Active cycles % | VGPR/thread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LM head M1 | 1973.2 | 74.11 | 0.000 | 0.000 | 75.75 | 52.58 | 11.68 | 76 |
| LM head M4 | 1679.9 | 63.10 | 26.289 | 0.000 | 18.35 | 62.29 | 18.26 | 88 |
| GDN projection M4 | 1336.0 | 50.18 | 21.418 | 0.000 | 10.72 | 66.32 | 19.16 | 88 |
| MoE gate/up M1 | 1227.0 | 46.09 | 0.000 | 0.000 | 48.62 | 35.65 | 11.78 | 60 |
| MoE down M1 | 1109.0 | 41.65 | 0.000 | 0.000 | 36.90 | 59.67 | 9.39 | 44 |
| MoE gate/up M4 | 1301.4 | 48.88 | 0.000 | 0.000 | 65.26 | 30.53 | 13.07 | 60 |
| MoE down M4 | 1291.9 | 48.52 | 0.000 | 0.000 | 60.23 | 62.42 | 10.13 | 44 |
| QSA M1 | 76.5 | 2.87 | 1.907 | 0.953 | 7.33 | 67.59 | 30.46 | 164 |
| QSA M4 | 119.7 | 4.50 | 2.370 | 2.370 | 15.57 | 55.02 | 30.05 | 228 |
| HC combine+norm M4 | 46.6 | 1.75 | 0.000 | 0.000 | 0.71 | 89.34 | 10.15 | 24 |
| HC SiLU M4 | 1.4 | 0.05 | 0.000 | 0.000 | 0.15 | 96.00 | 3.68 | 8 |
| HC gate mix M4 | 25.3 | 0.95 | 0.000 | 0.000 | 0.80 | 85.53 | 14.01 | 60 |

MMOP throughput counts executed padded matrix work, while the next table counts only useful model FLOPs. For M4 skinny projections the kernel pads M to 16, so issued matrix work can be four times the useful GEMM. QSA uses both BF16 and FP16 matrix instructions; its FLOPs exclude softmax/SFU work. Occupancy, active cycles, FLOPs utilization and HBM utilization measure different things.

## Direct hardware unit activity

| Operator | CU utilization % | VALU utilization % | VMEM utilization % |
|---|---:|---:|---:|
| LM head M1 | 97.21 | 72.23 | 2.72 |
| LM head M4 | 94.42 | 12.77 | 2.31 |
| GDN projection M4 | 70.77 | 7.92 | 1.43 |
| MoE gate/up M1 | 65.64 | 44.33 | 1.19 |
| MoE down M1 | 51.29 | 25.52 | 1.06 |
| MoE gate/up M4 | 85.22 | 65.37 | 1.75 |
| MoE down M4 | 75.29 | 43.23 | 1.79 |
| QSA M1 | 73.57 | 19.63 | 0.21 |
| QSA M4 | 79.95 | 41.56 | 0.42 |
| HC combine+norm M4 | 7.07 | 0.53 | 0.03 |
| HC SiLU M4 | 1.38 | 0.04 | 0.00 |
| HC gate mix M4 | 7.85 | 0.93 | 0.04 |

These hipprof unit-activity metrics are not the per-precision fraction of theoretical FLOP/s shown by XCompute Summary. VALU work includes reductions, conversions and address/data operations as well as useful FMA. Thus high VALU activity can coexist with low useful FP32 FLOP/s. VMEM instruction activity is also not HBM bandwidth utilization. Do not add these columns or infer tensor-core utilization from VALU.

## Service-trace logical roofline estimates

| Operator | Calls | Mean us | Logical TB/s | Relative to measured read % | Useful TF/s | Relative to matching measured compute % |
|---|---:|---:|---:|---:|---:|---:|
| LM head draft | 72 | 503.568 | 2.021 | 97.5 | 2.020 | 9.6 |
| LM head target | 24 | 532.785 | 1.913 | 92.3 | 7.636 | 2.5 |
| GDN input projection | 720 | 31.741 | 1.589 | 76.7 | 6.343 | 2.1 |
| MoE gate/up target_M4 | 960 | 76.983 | 1.744 | 84.2 | 1.743 | 8.3 |
| MoE down target_M4 | 960 | 33.692 | 2.001 | 96.6 | 1.992 | 9.5 |
| QSA target_M4 | 240 | 62.397 | 0.135 | 6.5 | 2.151 | 0.7 |
| MoE gate/up draft_M1 | 72 | 43.217 | 0.777 | 37.5 | 0.776 | 3.7 |
| MoE down draft_M1 | 72 | 20.692 | 0.814 | 39.3 | 0.811 | 3.9 |
| QSA draft_M1 | 72 | 46.577 | 0.045 | 2.2 | 0.720 | 0.2 |

The LM-head draft and tiny-MoE kernels use FP32 vector operations; their compute reference is 20.955 TF/s, not the 309.046 TF/s BF16 matrix reference. Matrix projection/QSA useful FLOPs use the BF16 matrix reference.

Traffic estimates count one weight pass for dense kernels and a sum of per-route expert weights for MoE. Real HBM traffic can be lower because expert weights repeat across rows or hit L2, or higher because of overfetch/redundant accesses. QSA estimates assume top-k 2048 FP8 K/V, exclude split temporaries/merge, and do not claim unique HBM bytes. In particular, comparing logical TB/s directly to theoretical HBM utilization would be misleading.

## Decisions supported by these measurements

1. LM head is primarily a streamed-weight bandwidth problem. Its M1 direct counter is about 1.973 TB/s versus the measured read reference 2.072 TB/s (~95%). More arithmetic-unit tuning alone offers limited room under the retained BF16 weights.
2. MoE M4 has high logical traffic and substantial dependency waits. Investigate selected-expert weight reuse, repeated input loads and launch geometry. Use real routing and service trace to judge an improvement; random-route microbench timing is insufficient.
3. QSA has low HBM and low matrix throughput simultaneously. Its 164/228 VGPR allocation and measured occupancy/dependency waits make resource pressure, sparse gather latency and dependency chains better next targets than treating it as HBM saturation. SQTT is collected for instruction-level follow-up; a wait-cycle percentage alone does not identify which dependency stalled.
4. HC glue kernels have tiny grids and low total bandwidth. Reduce launches/materialization by fusion. The isolated up-projection+gate-mix probe improved about 8.85 to 5.82 us at M4. A down+SiLU matrix-tile probe regressed about 9.27 to 52.31 us and is rejected. Neither HC probe has been installed in the validated serving result.
5. Current vLLM already implements GPU metadata refresh and fused MTP draft steps 2/3. The trace has 72 graph launches for 24 iterations (target, first draft, remaining draft graph), with no-kernel intervals totaling 7.68% of the window. This is corroborating evidence, not a per-gap CPU-causality attribution.

## XCompute / SQTT capture

The presentation was extracted locally as `xcompute-use.txt`. Following its CLI examples, xprof captured QSA M1/M4 on SE0/CU0 with `--enable-sqtt --target-tuple '{0.0}'` and sections `speed_of_light,memory_workload,compute_workload,occupancy,instruction_statistics,scheduler_statistics,wave_state`. The completed `qsa-sqtt/128344_python3.12.perf` is 99,867 bytes. The broader hotspot capture is `hotspot-counters/125500_python3.12.perf`. Open these binary files in XCompute; no GUI or Source/Wavefront instruction-level analysis has been performed in this session. Dependency wait counters alone cannot identify a particular `s_waitcnt` cause.

Raw evidence: `gpu-sustained-ceilings.json`, `hotspot-counter-probe-manifest.json`, `hipprof-hotspots-{memory,compute,wave,util}/hotspot.txt`, `hotspot-counters/*.perf`, `qsa-sqtt/*.perf`, and `official-hc-fusion-probe.json`. The JSON audit retains the exact formulas, raw counters and per-operator caveats.
