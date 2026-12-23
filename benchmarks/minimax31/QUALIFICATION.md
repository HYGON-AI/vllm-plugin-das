# MiniMax M3.1 Flash qualification on eight gfx938 devices

Use the [build and replay instructions](README.md) with the pinned daily image and paired workload fixtures. A passing row requires input or output throughput at least 95% of the paired baseline and each latency at most 105%. Each full run is reported separately.

## AIME26 accuracy with native BLAS

On December 22, 2026, MiniMax M3.1 Flash answered **28 of 30 questions
correctly (93.33% ACC)**, meeting the 93% single-run threshold. Each
question received one new completion. All 30 contained reasoning and a
final answer, with 306,470 generated tokens and no truncations. The two
misses were question 7 (316 vs 396) and question 15 (123 vs 83).

| Setting | Value |
|---|---|
| Hardware and runtime | Eight gfx938 devices, DP8/EP8, TP1, vLLM 0.33.0 daily `20261215-2203`, FlashMLA `53b20fa` |
| Workload | Fixed BS128 graph, one wave of 30 requests, D-Spark 7 / Verify8 |
| Sampling | Thinking enabled, target-model sampling, temperature 1.0, top_p 0.95, seeds 42–71, max_tokens 128000 |
| Scoring | MiniMax M3 final-answer parser, EvalScope 1.9.1 AIME26 extraction, normalization and rule-based grading |
| Dataset | [EvalScope AIME26](https://www.modelscope.cn/datasets/evalscope/aime26), JSONL SHA-256 `52822957957a3f577d1e9706c36a66a8108a3f99b6aff424cfb72dff0094a9ee` |
| Prompt fixture | SHA-256 `0d83bdb8cc09699d8bb503a27af68e8cc887c8fe6405b09a7acab24c9b3034a5` |

The run used the p7 loader and the two W8A8 execution modules
`minimax31_verify_int8.py` and `minimax31_w8a8_fused.py` from `9b4bc33`.
Each rank captured 120 native hipBLASLt projections (60 attention O,
3 dense Down and 57 shared Gate/Up) and 57 LightOp Smooth shared Down
projections. The VERIFY plan map was empty. This result measures that
configuration. The updated wheel has not had a fresh end-to-end run.

The native INT8 path multiplies the two FP32 scales before scaling the
accumulator. A BF16 rounding difference from vLLM Triton's sequential
scaling is accepted for this review based on the 28/30 result above.
The device tests still require exact agreement with the native arithmetic
reference, including on the no-plan fallback path.

A separate 16-sample-per-question comparison capped output at 32,768
tokens and recorded 436/480 (90.83%) for native BLAS and 435/480
(90.63%) for Triton, with 32 truncations each. Those samples are excluded
from the single-run score.

<details>
<summary>Per-question results in dataset order</summary>

| Question | Seed | Generated tokens | Finish | Score |
|---:|---:|---:|---|---:|
| 1 | 42 | 1,603 | stop | 1 |
| 2 | 43 | 2,111 | stop | 1 |
| 3 | 44 | 1,593 | stop | 1 |
| 4 | 45 | 2,272 | stop | 1 |
| 5 | 46 | 1,783 | stop | 1 |
| 6 | 47 | 1,929 | stop | 1 |
| 7 | 48 | 1,613 | stop | 0 |
| 8 | 49 | 1,687 | stop | 1 |
| 9 | 50 | 6,744 | stop | 1 |
| 10 | 51 | 13,735 | stop | 1 |
| 11 | 52 | 20,474 | stop | 1 |
| 12 | 53 | 7,744 | stop | 1 |
| 13 | 54 | 4,761 | stop | 1 |
| 14 | 55 | 20,931 | stop | 1 |
| 15 | 56 | 79,058 | stop | 0 |
| 16 | 57 | 629 | stop | 1 |
| 17 | 58 | 8,349 | stop | 1 |
| 18 | 59 | 10,206 | stop | 1 |
| 19 | 60 | 1,948 | stop | 1 |
| 20 | 61 | 1,519 | stop | 1 |
| 21 | 62 | 3,999 | stop | 1 |
| 22 | 63 | 10,452 | stop | 1 |
| 23 | 64 | 5,838 | stop | 1 |
| 24 | 65 | 8,417 | stop | 1 |
| 25 | 66 | 3,577 | stop | 1 |
| 26 | 67 | 24,755 | stop | 1 |
| 27 | 68 | 5,040 | stop | 1 |
| 28 | 69 | 18,933 | stop | 1 |
| 29 | 70 | 10,782 | stop | 1 |
| 30 | 71 | 23,988 | stop | 1 |

</details>

## Offline Fake PD decode

The November 23 09:49 reference uses eight independent ranks, DP8, EP8 and a frozen second pass. TPS counts output tokens in the fully occupied portion of the batch. TPOT is in milliseconds. Each request uses a 147,456-token history and 1,024 output tokens.

Reference SHA-256 is `ce26ab43b9ea624e9a107a1098f387f94ae90bf0fa7911d93563ee6301f50eca`.

### First packaged run

| Batch | Baseline TPS | TPS | Change | Baseline TPOT | TPOT | Change | Result |
|---|---|---|---|---|---|---|---|
| 64 | 3384.14 | 3361.85 | -0.66% | 18.894 | 19.020 | +0.66% | Pass |
| 80 | 3575.98 | 3516.60 | -1.66% | 22.354 | 22.730 | +1.68% | Pass |
| 96 | 4140.55 | 4089.30 | -1.24% | 23.167 | 23.456 | +1.25% | Pass |
| 128 | 5124.62 | 5098.37 | -0.51% | 24.961 | 25.088 | +0.51% | Pass |
| 144 | 4645.22 | — | — | 30.975 | — | — | Unmeasured |

### Clean installation

| Batch | Baseline TPS | TPS | Change | Baseline TPOT | TPOT | Change | Result |
|---|---|---|---|---|---|---|---|
| 64 | 3384.14 | 3364.50 | -0.58% | 18.894 | 19.005 | +0.59% | Pass |
| 80 | 3575.98 | 3516.03 | -1.68% | 22.354 | 22.733 | +1.70% | Pass |
| 96 | 4140.55 | 4095.01 | -1.10% | 23.167 | 23.424 | +1.11% | Pass |
| 128 | 5124.62 | 5102.55 | -0.43% | 24.961 | 25.068 | +0.43% | Pass |
| 144 | 4645.22 | — | — | 30.975 | — | — | Unmeasured |

### BS128 projection trials

The first trial used the original replay hook. The second used the model-scoped Plugin API. The third retained that API and disabled the shared expert W8A8 fusion and the associated row-major dispatch. All configured local zero-workspace solutions measured against deployed transposed Lt. These historical runs predate the dispatch fix. Row-major dispatch and shared fusion could bypass a binding, so the binding log alone cannot establish which GEMM ran. Quality was assessed separately on all 164 tasks.

| Trial | Output tok/s | Change | TPOT (ms) | Change | Performance |
|---|---|---|---|---|---|
| lt1 | 5141.42 | +0.33% | 24.878 | -0.33% | Pass |
| lt2 | 5143.23 | +0.36% | 24.869 | -0.37% | Pass |
| lt3 | 5141.66 | +0.33% | 24.877 | -0.34% | Pass |


The first BS144 attempt stopped at the capacity check before allocation. The independent histories require 1224.55 GiB plus a 64 GiB reserve. Only 1260.45 GiB was available before launch.

## HTTP decode smoke test

Random 1,024-token prompts with 128 output tokens, 32 requests and a concurrency limit of 16. The HTTP measurements include request scheduling and the partially occupied tail.

| Service | Completed | Output tok/s | Mean TTFT (ms) | Mean TPOT (ms) |
|---|---|---|---|---|
| Stock daily | 32/32 | 46.54 | 9306.42 | 203.03 |
| Clean installation | 32/32 | 43.44 | 9456.58 | 215.99 |

## HumanEval pass@1

The judge executed generated Python in an isolated CPU environment. Task numbers omit the HumanEval prefix. Each comparison uses the historical failure set at the same batch size. Prefill disables thinking and requires all 32 tasks. Decode enables thinking and requires 156 of 164 per batch.

| Run | Passed | Rate | New failures | Recovered | Still failing | Result |
|---|---|---|---|---|---|---|
| Stock prefill | 32/32 | 100.00% | None | None | None | Pass |
| Prefill screen | 32/32 | 100.00% | None | None | None | Pass |
| Initial prefill | 32/32 | 100.00% | None | None | None | Pass |
| pfclean1 | 32/32 | 100.00% | None | None | None | Pass |
| pfclean2 | 32/32 | 100.00% | None | None | None | Pass |
| Decode 80 | 158/164 | 96.34% | 32, 106, 163 | 47, 93, 134 | 75, 116, 145 | Pass |
| Decode 128 | 154/164 | 93.90% | 39, 81, 93, 110, 163 | 47 | 32, 75, 106, 116, 145 | Miss |
| dcclean1 BS80 | 158/164 | 96.34% | 32, 106, 163 | 47, 93, 134 | 75, 116, 145 | Pass |
| dcclean1 BS128 | 154/164 | 93.90% | 39, 81, 93, 110, 163 | 47 | 32, 75, 106, 116, 145 | Miss |
| lt1 BS128 | 154/164 | 93.90% | 39, 81, 93, 110, 163 | 47 | 32, 75, 106, 116, 145 | Miss |
| lt2 BS128 | 154/164 | 93.90% | 39, 81, 93, 110, 163 | 47 | 32, 75, 106, 116, 145 | Miss |
| lt3 BS128 | 154/164 | 93.90% | 39, 81, 93, 110, 163 | 47 | 32, 75, 106, 116, 145 | Miss |

### Historical ordered shared INT8 replay on December 20

The paired replay used Plugin `5c84177`, merged FlashMLA `53b20fa` and the
`20261215-2203` image. Both batches used the same preloaded target and draft,
DP8/EP8, greedy Verify8 with thinking enabled, a 16,384-token limit and the
same isolated EvalScope 1.9.1 judge. The plan map was empty. This run measures
the default numerical path before the explicit binding fix. The launcher
allowed two NUMA nodes to fall back to remote memory during host allocation.
The historical baseline for each batch is unchanged.

| Batch | Passed | Rate | New failures | Recovered | Still failing | Result |
|---|---|---|---|---|---|---|---|
| 80 | 158/164 | 96.34% | 32, 106, 163 | 47, 93, 134 | 75, 116, 145 | Pass |
| 128 | 155/164 | 94.51% | 84, 134, 135, 163 | 106 | 32, 47, 75, 116, 145 | Miss |

Compared with the preceding 154/164 run on merged FlashMLA, BS128 recovered
39, 81, 93, 106 and 110, while 47, 84, 134 and 135 newly failed. Tasks 32,
47 and 145 reached the generation limit without a final answer. The other
six failures had extracted code that failed the tests. BS80 repeated all
164 previous verdicts. In the paired replay only BS128 failed 47, 84, 134
and 135, and only BS80 failed 106.

| Replay artifact | SHA-256 |
|---|---|
| Plugin wheel | `3dd3ef63d7a7cff44a394106f0e22dfad722e6713ce2be13c633924437e2198c` |
| FlashMLA wheel | `a8a26b2512ba68f71101ba066ca55316d4c91e42d1fa809b401415098273459b` |
| FlashMLA extension loaded on all eight ranks | `77a5155ec20012c9c5bc391a63c6a4fdb4a8af62d94b608d4a5e3fdea1107b72` |

### Explicit plan dispatch check

On one gfx938, the projection screen used three random inputs per width
with M=128 and N=6144. The probe wrapped the real LightOp `project` call
and counted invocations for each bound projection. Each cell reports calls
with row-major dispatch enabled / disabled.

| K | Plugin `5c84177` | After dispatch fix | BF16 differences vs transposed Lt after fix | Changed-input graph replay |
|---|---|---|---|---|
| 6144 | 0 / 1 | 1 / 1 | 0 | Pass |
| 8192 | 0 / 1 | 1 / 1 | 0 | Pass |

The model replay above used no explicit binding. This check covers dispatch
and output correctness for the two projections independently of HumanEval.

### Historical ordered BLAS scaling for attention O and dense Down

An eight-rank BS128 replay on `5c84177` with a temporary patch used INT32
BLAS accumulation and ordered FP32 scaling for 60 attention O and three
dense Down projections per rank. The explicit plan map was empty. The
FlashMLA extension hash matched the paired run above on all eight ranks.

HumanEval improved from 155/164 to 158/164 (96.34%), above the 156/164
threshold. Tasks 32, 47, 84 and 135 recovered. Task 160 newly failed, and
75, 116, 134, 145 and 163 still failed. Tasks 116, 145 and 160 reached the
generation limit. This score belongs to the patched replay on `5c84177`.

### Historical patched gfx938 BLAS experiment

Commit `7993afa` used a private code object with four modified epilogues.
The following HumanEval, throughput and operator results apply only to
that experiment. The current default uses the installed BLAS unchanged.

On the same eight gfx938 devices and IPC generation, the patched BS128
candidate passed **157/164 (95.73%)**. Relative to 155/164 on `5c84177`,
tasks 47, 84 and 135 recovered and 110 newly failed. Relative to the
158/164 two-step replay, 160 recovered and 32 and 110 newly failed.
Tasks 32, 75, 110, 116 and 145 reached 16,384 tokens without final code.
Tasks 134 and 163 returned code that failed the reference tests.

| BS128 frozen pass | Baseline | Fused | Change |
|---|---:|---:|---:|
| Full batch tok/s | 5124.62 | 5113.04 | -0.23% |
| Mean TPOT (ms) | 24.961 | 25.017 | +0.23% |

Both full-model runs used the existing `5c84177` preload owners and their
hash-bound weight loader. Consumers used the seven MiniMax execution files
from the corresponding candidate over that installation. The experimental seven
files match the tested plugin wheel. The score does not qualify a cold
start of the complete wheel. Neither run overrides the VERIFY solution
map. Graph capture recorded all 60 O, three dense Down, 57 shared Gate/Up
and 57 shared Down projections per rank. The FlashMLA extension digest
matched the preceding paired replay.

The experimental wheel passed 135 deployment and benchmark checks, 15 cache and
quantization checks and 44 device checks, including default backend
selection, IPC layout, changed-input graph replay and unchanged native
rounding. At N=6144, all four K values matched vLLM Triton exactly on
M=1 through 513 and M in {640, 768, 896, 1024, 1536, 2048, 3072, 4096,
6144, 8192}. This is operator coverage. The end-to-end batch was 128.

For M128, isolated O, dense Down, shared Gate/Up and shared Down took
55.11, 92.36, 50.85 and 30.22 microseconds respectively. These are median
graph replay times over nine rounds of 64 iterations with prequantized
input. The split INT32 GEMM and scale control took 71.96, 100.64, 56.85
and 35.02 microseconds. At M144 the first three fused projections were
9.6%, 20.5% and 16.2% slower than this split control.

## Online PCP8 / EP8 prefill

The November 23 11:27 reference uses logical MSA pages. Each full sweep includes 53 workloads and 1,347 requests with 147,456 input tokens per request. The two prefix chunks use 65,536 tokens each. The suffix budget is 49,152. The comparison checks each request ID, prompt length and cache hit count against the paired run.

These historical sweeps recorded the configured suffix budget and observed
prefix steps. They predate the per-request suffix audit. A new strict
comparison requires fresh scheduler evidence for both sides as described
in the [benchmark instructions](README.md).

Reference summary SHA-256 is `f4d60eb7b68357c9aaed485c45583ec4b8d2797ce993ab46d7c311c51d0073a8`.

### Initial sweep

48 of 53 workloads passed all three thresholds.
Peak input throughput below two seconds of mean TTFT was 240,078.50 tok/s at `c8_rr3.000_s42`.

| Workload | Input tok/s | Change | Mean TTFT (ms) | Change | P95 TTFT (ms) | Change | Result |
|---|---|---|---|---|---|---|---|
| c1_rrinf_s42 | 186095.70 | -0.61% | 789.20 | +0.69% | 789.20 | +0.69% | Pass |
| c2_rrinf_s42 | 203641.76 | +0.12% | 1144.01 | -0.21% | 1398.66 | -0.19% | Pass |
| c4_rrinf_s42 | 222847.55 | +8.93% | 1953.78 | -17.43% | 2523.05 | -10.88% | Pass |
| c4_rr32.000_s42 | 220181.62 | +8.55% | 1849.22 | -5.71% | 2538.13 | -8.48% | Pass |
| c4_rr16.000_s42 | 223305.09 | +0.23% | 2030.01 | -0.02% | 2555.68 | -0.07% | Pass |
| c4_rr8.000_s42 | 221867.32 | -0.93% | 1905.03 | +1.16% | 2513.18 | +0.91% | Pass |
| c4_rr4.000_s42 | 211842.62 | -5.12% | 1397.65 | +6.42% | 1846.83 | +8.36% | Miss |
| c4_rr2.063_s42 | 188716.03 | +2.47% | 892.30 | -0.38% | 1126.62 | +0.97% | Pass |
| c8_rrinf_s42 | 232750.11 | +0.03% | 3447.78 | -0.15% | 4944.21 | -0.51% | Pass |
| c8_rr4.000_s42 | 243342.64 | +4.56% | 2189.50 | -6.78% | 3197.61 | -6.43% | Pass |
| c8_rr3.000_s42 | 240078.50 | +0.31% | 1812.62 | +0.69% | 2769.83 | -0.22% | Pass |
| c8_rr2.933_s42 | 228113.82 | -4.85% | 1912.42 | +8.63% | 2987.00 | +10.01% | Miss |
| c8_rr2.867_s42 | 238995.29 | -0.32% | 1755.36 | +0.90% | 2696.23 | +0.56% | Pass |
| c8_rr2.739_s42 | 237641.89 | +1.41% | 1722.94 | -1.55% | 2633.53 | -2.20% | Pass |
| c8_rr2.500_s42 | 231159.24 | +8.48% | 1678.51 | -12.41% | 2558.60 | -14.56% | Pass |
| c8_rr2.093_s42 | 219424.00 | +0.50% | 1568.75 | +0.86% | 2372.00 | -0.51% | Pass |
| c8_rr1.368_s42 | 168958.62 | -0.95% | 1512.02 | +3.02% | 2607.70 | +2.55% | Pass |
| c8_rr0.885_s42 | 128429.27 | +0.01% | 1402.78 | +3.60% | 2439.28 | +2.99% | Pass |
| c8_rr0.716_s42 | 103881.44 | -0.03% | 1360.38 | -2.25% | 2334.86 | -4.74% | Pass |
| c8_rr0.579_s42 | 84010.99 | -0.02% | 1142.45 | +2.56% | 1839.03 | +1.70% | Pass |
| c16_rrinf_s42 | 242924.47 | +0.51% | 6032.26 | -0.35% | 9454.96 | -0.73% | Pass |
| c16_rr2.169_s42 | 239094.26 | -0.01% | 2111.27 | -2.30% | 3163.29 | +4.49% | Pass |
| c16_rr1.950_s42 | 222094.34 | -2.61% | 2017.09 | +4.62% | 2697.64 | +1.78% | Pass |
| c16_rr1.849_s42 | 223578.50 | +0.18% | 1783.35 | +3.46% | 2558.84 | -6.36% | Pass |
| c16_rr1.754_s42 | 214580.88 | -0.59% | 1660.87 | +3.26% | 2520.11 | +2.73% | Pass |
| c16_rr1.418_s42 | 180195.90 | -0.36% | 1497.87 | -3.83% | 2532.02 | -2.05% | Pass |
| c16_rr0.918_s42 | 123778.00 | +0.20% | 1258.30 | +1.30% | 2351.10 | +2.02% | Pass |
| c16_rr0.601_s42 | 84153.53 | -0.06% | 1069.13 | +0.93% | 1798.62 | -0.17% | Pass |
| c32_rrinf_s42 | 249375.67 | +1.87% | 11015.65 | -0.97% | 17995.55 | -1.62% | Pass |
| c32_rr2.189_s42 | 256164.49 | +3.80% | 3882.20 | -3.39% | 6986.80 | -6.99% | Pass |
| c32_rr1.431_s42 | 217258.95 | +0.93% | 2679.62 | -1.44% | 4625.84 | -3.45% | Pass |
| c32_rr1.151_s42 | 191637.01 | +2.35% | 2163.60 | -4.48% | 3604.88 | -7.12% | Pass |
| c32_rr1.032_s42 | 181220.00 | +0.63% | 1984.23 | +6.04% | 3390.65 | +14.30% | Miss |
| c32_rr0.978_s42 | 172705.99 | -0.03% | 1918.75 | +5.64% | 3412.62 | +13.84% | Miss |
| c32_rr0.926_s42 | 167524.56 | -0.02% | 1598.62 | +0.59% | 2704.59 | -0.38% | Pass |
| c32_rr0.606_s42 | 111520.90 | -0.03% | 1075.70 | +1.48% | 1835.02 | +1.04% | Pass |
| c40_rrinf_s42 | 249633.22 | +1.44% | 13425.73 | -1.04% | 22975.78 | +0.18% | Pass |
| c40_rr2.196_s42 | 260681.11 | +2.37% | 4574.83 | -3.75% | 7652.47 | -8.11% | Pass |
| c40_rr1.436_s42 | 225941.33 | +0.88% | 2800.12 | -2.52% | 4947.46 | -3.66% | Pass |
| c40_rr1.155_s42 | 187114.57 | +0.04% | 2129.54 | -0.98% | 3513.97 | -4.44% | Pass |
| c40_rr1.036_s42 | 169256.38 | +0.02% | 1913.40 | +0.60% | 3344.18 | +7.20% | Miss |
| c40_rr0.929_s42 | 153001.46 | -0.06% | 1572.13 | -11.51% | 2747.16 | -12.19% | Pass |
| c40_rr0.608_s42 | 100734.44 | +0.01% | 1094.16 | +2.50% | 1785.67 | +1.25% | Pass |
| c48_rrinf_s42 | 249285.07 | +1.33% | 15904.94 | -1.01% | 26599.05 | -3.30% | Pass |
| c48_rr2.198_s42 | 262763.98 | +2.17% | 5220.35 | -3.19% | 8340.89 | -2.18% | Pass |
| c48_rr1.437_s42 | 231499.19 | +0.61% | 2818.49 | -1.98% | 4846.44 | -3.16% | Pass |
| c48_rr0.930_s42 | 158277.54 | -0.00% | 1485.79 | -4.77% | 2653.81 | -4.41% | Pass |
| c48_rr0.609_s42 | 104235.69 | +0.00% | 1069.66 | +0.79% | 1776.64 | +1.62% | Pass |
| c64_rrinf_s42 | 251017.67 | +1.72% | 20778.81 | -0.88% | 35006.73 | -1.36% | Pass |
| c64_rr2.193_s42 | 267249.65 | +3.02% | 5981.77 | -7.24% | 9215.45 | -8.73% | Pass |
| c64_rr1.434_s42 | 215713.34 | +0.56% | 2517.72 | -8.05% | 4729.22 | -5.55% | Pass |
| c64_rr0.928_s42 | 145269.25 | +0.07% | 1516.24 | -4.03% | 2734.24 | -5.10% | Pass |
| c64_rr0.607_s42 | 95970.44 | -0.02% | 1129.24 | -0.43% | 2094.14 | -1.54% | Pass |

### Clean installation pfclean1

52 of 53 workloads passed all three thresholds.
Peak input throughput below two seconds of mean TTFT was 244,736.44 tok/s at `c8_rr2.867_s42`.

Four alternating pairs used identical inputs per pair. Median time to the first stream event was 5,269.86 ms cold and 739.09 ms with 131,072 cached tokens. Prefix preparation took 4,463.27 ms at the median and was timed separately.

| Workload | Input tok/s | Change | Mean TTFT (ms) | Change | P95 TTFT (ms) | Change | Result |
|---|---|---|---|---|---|---|---|
| c1_rrinf_s42 | 209270.51 | +11.76% | 700.84 | -10.58% | 700.84 | -10.58% | Pass |
| c2_rrinf_s42 | 215578.72 | +5.99% | 1058.44 | -7.67% | 1318.30 | -5.92% | Pass |
| c4_rrinf_s42 | 230800.00 | +12.82% | 1813.63 | -23.35% | 2411.06 | -14.83% | Pass |
| c4_rr32.000_s42 | 236481.35 | +16.59% | 1703.89 | -13.12% | 2357.84 | -14.98% | Pass |
| c4_rr16.000_s42 | 210988.45 | -5.29% | 1779.81 | -12.35% | 2540.26 | -0.67% | Miss |
| c4_rr8.000_s42 | 218072.63 | -2.63% | 1917.20 | +1.80% | 2559.13 | +2.76% | Pass |
| c4_rr4.000_s42 | 236113.50 | +5.75% | 1201.24 | -8.54% | 1557.87 | -8.60% | Pass |
| c4_rr2.063_s42 | 193672.13 | +5.17% | 803.66 | -10.28% | 1038.80 | -6.90% | Pass |
| c8_rrinf_s42 | 244063.90 | +4.89% | 3214.00 | -6.92% | 4716.29 | -5.10% | Pass |
| c8_rr4.000_s42 | 248965.14 | +6.97% | 2004.56 | -14.65% | 3029.70 | -11.35% | Pass |
| c8_rr3.000_s42 | 244662.31 | +2.23% | 1651.91 | -8.24% | 2616.09 | -5.75% | Pass |
| c8_rr2.933_s42 | 244448.73 | +1.97% | 1625.08 | -7.69% | 2571.83 | -5.28% | Pass |
| c8_rr2.867_s42 | 244736.44 | +2.07% | 1590.12 | -8.60% | 2524.76 | -5.83% | Pass |
| c8_rr2.739_s42 | 241770.59 | +3.17% | 1564.72 | -10.59% | 2482.55 | -7.81% | Pass |
| c8_rr2.500_s42 | 236985.76 | +11.22% | 1500.30 | -21.71% | 2375.55 | -20.68% | Pass |
| c8_rr2.093_s42 | 219621.42 | +0.59% | 1296.00 | -16.67% | 2245.38 | -5.82% | Pass |
| c8_rr1.368_s42 | 178633.34 | +4.72% | 1299.59 | -11.46% | 2230.35 | -12.29% | Pass |
| c8_rr0.885_s42 | 128415.22 | +0.00% | 1215.30 | -10.24% | 2110.57 | -10.89% | Pass |
| c8_rr0.716_s42 | 103903.19 | -0.01% | 1281.28 | -7.94% | 2317.78 | -5.44% | Pass |
| c8_rr0.579_s42 | 84015.91 | -0.01% | 1026.42 | -7.86% | 1712.93 | -5.27% | Pass |
| c16_rrinf_s42 | 248378.36 | +2.76% | 5749.29 | -5.02% | 8840.38 | -7.18% | Pass |
| c16_rr2.169_s42 | 241970.56 | +1.20% | 1888.07 | -12.63% | 2693.49 | -11.03% | Pass |
| c16_rr1.950_s42 | 234365.63 | +2.77% | 1669.87 | -13.39% | 2579.63 | -2.67% | Pass |
| c16_rr1.849_s42 | 228106.64 | +2.20% | 1524.11 | -11.58% | 2383.96 | -12.76% | Pass |
| c16_rr1.754_s42 | 218782.09 | +1.36% | 1469.07 | -8.66% | 2276.85 | -7.19% | Pass |
| c16_rr1.418_s42 | 183163.76 | +1.28% | 1294.87 | -16.86% | 2183.95 | -15.52% | Pass |
| c16_rr0.918_s42 | 125017.61 | +1.21% | 1112.94 | -10.40% | 2074.73 | -9.98% | Pass |
| c16_rr0.601_s42 | 84436.32 | +0.28% | 961.71 | -9.21% | 1644.90 | -8.70% | Pass |
| c32_rrinf_s42 | 252348.58 | +3.08% | 10608.28 | -4.64% | 17582.20 | -3.88% | Pass |
| c32_rr2.189_s42 | 254606.54 | +3.16% | 3815.85 | -5.04% | 7049.71 | -6.15% | Pass |
| c32_rr1.431_s42 | 220265.20 | +2.33% | 2445.72 | -10.04% | 4322.10 | -9.79% | Pass |
| c32_rr1.151_s42 | 193513.44 | +3.35% | 2065.24 | -8.82% | 3354.76 | -13.56% | Pass |
| c32_rr1.032_s42 | 182151.03 | +1.14% | 1747.74 | -6.59% | 3098.35 | +4.45% | Pass |
| c32_rr0.978_s42 | 174683.27 | +1.12% | 1594.29 | -12.22% | 2604.12 | -13.13% | Pass |
| c32_rr0.926_s42 | 167960.33 | +0.24% | 1433.24 | -9.82% | 2467.98 | -9.09% | Pass |
| c32_rr0.606_s42 | 111773.99 | +0.19% | 964.19 | -9.04% | 1668.76 | -8.11% | Pass |
| c40_rrinf_s42 | 244791.00 | -0.53% | 13824.78 | +1.90% | 22890.10 | -0.19% | Pass |
| c40_rr2.196_s42 | 262520.75 | +3.09% | 4323.55 | -9.04% | 7358.37 | -11.64% | Pass |
| c40_rr1.436_s42 | 226784.85 | +1.25% | 2521.79 | -12.21% | 4562.67 | -11.15% | Pass |
| c40_rr1.155_s42 | 187462.81 | +0.22% | 1911.49 | -11.12% | 3232.16 | -12.10% | Pass |
| c40_rr1.036_s42 | 169681.56 | +0.28% | 1691.93 | -11.04% | 2984.63 | -4.32% | Pass |
| c40_rr0.929_s42 | 153319.42 | +0.15% | 1414.00 | -20.41% | 2501.75 | -20.04% | Pass |
| c40_rr0.608_s42 | 100730.63 | +0.00% | 974.20 | -8.74% | 1593.23 | -9.66% | Pass |
| c48_rrinf_s42 | 246939.22 | +0.38% | 16098.24 | +0.19% | 27310.77 | -0.71% | Pass |
| c48_rr2.198_s42 | 265433.43 | +3.21% | 4958.58 | -8.04% | 8458.89 | -0.80% | Pass |
| c48_rr1.437_s42 | 232293.04 | +0.96% | 2536.81 | -11.77% | 4566.58 | -8.75% | Pass |
| c48_rr0.930_s42 | 158516.84 | +0.15% | 1358.80 | -12.91% | 2431.68 | -12.41% | Pass |
| c48_rr0.609_s42 | 104226.36 | -0.00% | 951.48 | -10.35% | 1573.82 | -9.98% | Pass |
| c64_rrinf_s42 | 245779.36 | -0.40% | 21398.60 | +2.08% | 35370.50 | -0.33% | Pass |
| c64_rr2.193_s42 | 266982.19 | +2.92% | 5789.59 | -10.22% | 9033.62 | -10.53% | Pass |
| c64_rr1.434_s42 | 216381.20 | +0.88% | 2341.48 | -14.49% | 4452.44 | -11.08% | Pass |
| c64_rr0.928_s42 | 145503.54 | +0.23% | 1350.73 | -14.51% | 2516.67 | -12.65% | Pass |
| c64_rr0.607_s42 | 96043.00 | +0.05% | 1024.91 | -9.63% | 1952.86 | -8.18% | Pass |

### Clean installation pfclean2

51 of 53 workloads passed all three thresholds.
Peak input throughput below two seconds of mean TTFT was 249,783.85 tok/s at `c8_rr4.000_s42`.

Four alternating pairs used identical inputs per pair. Median time to the first stream event was 5,279.33 ms cold and 767.29 ms with 131,072 cached tokens. Prefix preparation took 4,444.52 ms at the median and was timed separately.

| Workload | Input tok/s | Change | Mean TTFT (ms) | Change | P95 TTFT (ms) | Change | Result |
|---|---|---|---|---|---|---|---|
| c1_rrinf_s42 | 204744.07 | +9.35% | 715.21 | -8.75% | 715.21 | -8.75% | Pass |
| c2_rrinf_s42 | 215194.17 | +5.80% | 1056.61 | -7.83% | 1312.27 | -6.35% | Pass |
| c4_rrinf_s42 | 230325.13 | +12.58% | 1815.51 | -23.27% | 2418.70 | -14.56% | Pass |
| c4_rr32.000_s42 | 237367.12 | +17.02% | 1698.44 | -13.40% | 2347.34 | -15.36% | Pass |
| c4_rr16.000_s42 | 183648.76 | -17.57% | 2470.87 | +21.69% | 3126.22 | +22.24% | Miss |
| c4_rr8.000_s42 | 246998.30 | +10.29% | 1682.88 | -10.64% | 2246.42 | -9.80% | Pass |
| c4_rr4.000_s42 | 237513.05 | +6.38% | 1197.00 | -8.86% | 1548.18 | -9.17% | Pass |
| c4_rr2.063_s42 | 192887.21 | +4.74% | 808.20 | -9.77% | 1039.56 | -6.83% | Pass |
| c8_rrinf_s42 | 240429.78 | +3.33% | 3274.68 | -5.17% | 4789.56 | -3.63% | Pass |
| c8_rr4.000_s42 | 249783.85 | +7.32% | 1993.36 | -15.13% | 3013.52 | -11.82% | Pass |
| c8_rr3.000_s42 | 244499.71 | +2.16% | 1655.62 | -8.03% | 2622.92 | -5.51% | Pass |
| c8_rr2.933_s42 | 244153.65 | +1.85% | 1631.23 | -7.34% | 2583.86 | -4.84% | Pass |
| c8_rr2.867_s42 | 241817.14 | +0.85% | 1625.48 | -6.57% | 2578.21 | -3.84% | Pass |
| c8_rr2.739_s42 | 241556.92 | +3.08% | 1569.30 | -10.33% | 2489.17 | -7.56% | Pass |
| c8_rr2.500_s42 | 217464.37 | +2.06% | 1721.00 | -10.20% | 2821.95 | -5.77% | Pass |
| c8_rr2.093_s42 | 222299.97 | +1.81% | 1359.53 | -12.59% | 2390.31 | +0.26% | Pass |
| c8_rr1.368_s42 | 178820.58 | +4.83% | 1303.76 | -11.17% | 2223.18 | -12.57% | Pass |
| c8_rr0.885_s42 | 128418.62 | +0.00% | 1219.67 | -9.92% | 2114.65 | -10.71% | Pass |
| c8_rr0.716_s42 | 103915.31 | +0.00% | 1263.45 | -9.22% | 2156.31 | -12.02% | Pass |
| c8_rr0.579_s42 | 84033.00 | +0.01% | 1022.25 | -8.23% | 1708.26 | -5.53% | Pass |
| c16_rrinf_s42 | 247641.56 | +2.46% | 5772.65 | -4.64% | 8859.88 | -6.98% | Pass |
| c16_rr2.169_s42 | 235677.38 | -1.44% | 1849.31 | -14.42% | 2652.67 | -12.38% | Pass |
| c16_rr1.950_s42 | 233526.06 | +2.40% | 1702.68 | -11.68% | 2922.09 | +10.25% | Miss |
| c16_rr1.849_s42 | 226566.67 | +1.51% | 1550.03 | -10.07% | 2400.64 | -12.15% | Pass |
| c16_rr1.754_s42 | 218741.45 | +1.34% | 1484.15 | -7.73% | 2291.72 | -6.58% | Pass |
| c16_rr1.418_s42 | 183081.61 | +1.23% | 1312.81 | -15.71% | 2217.42 | -14.22% | Pass |
| c16_rr0.918_s42 | 125003.70 | +1.20% | 1119.35 | -9.89% | 2071.08 | -10.13% | Pass |
| c16_rr0.601_s42 | 84464.96 | +0.31% | 1000.68 | -5.53% | 1854.64 | +2.94% | Pass |
| c32_rrinf_s42 | 251742.26 | +2.84% | 10671.60 | -4.07% | 17658.37 | -3.47% | Pass |
| c32_rr2.189_s42 | 252186.27 | +2.18% | 3907.11 | -2.77% | 7212.04 | -3.99% | Pass |
| c32_rr1.431_s42 | 219619.74 | +2.03% | 2476.90 | -8.90% | 4387.01 | -8.44% | Pass |
| c32_rr1.151_s42 | 194573.47 | +3.91% | 1968.25 | -13.10% | 3289.94 | -15.23% | Pass |
| c32_rr1.032_s42 | 181942.58 | +1.03% | 1758.28 | -6.03% | 3102.04 | +4.57% | Pass |
| c32_rr0.978_s42 | 173684.10 | +0.54% | 1560.01 | -14.11% | 2448.16 | -18.33% | Pass |
| c32_rr0.926_s42 | 168224.35 | +0.40% | 1481.02 | -6.81% | 2540.05 | -6.44% | Pass |
| c32_rr0.606_s42 | 111759.05 | +0.18% | 967.02 | -8.78% | 1668.95 | -8.10% | Pass |
| c40_rrinf_s42 | 247459.18 | +0.55% | 13606.40 | +0.29% | 23185.73 | +1.10% | Pass |
| c40_rr2.196_s42 | 261123.04 | +2.54% | 4382.62 | -7.79% | 7449.46 | -10.55% | Pass |
| c40_rr1.436_s42 | 226326.13 | +1.05% | 2536.57 | -11.69% | 4599.59 | -10.43% | Pass |
| c40_rr1.155_s42 | 187722.65 | +0.36% | 1939.27 | -9.83% | 3275.09 | -10.93% | Pass |
| c40_rr1.036_s42 | 169600.60 | +0.23% | 1715.88 | -9.78% | 3077.81 | -1.33% | Pass |
| c40_rr0.929_s42 | 153284.09 | +0.13% | 1387.65 | -21.89% | 2450.76 | -21.67% | Pass |
| c40_rr0.608_s42 | 100735.92 | +0.01% | 980.87 | -8.11% | 1641.14 | -6.94% | Pass |
| c48_rrinf_s42 | 248842.51 | +1.15% | 15873.16 | -1.21% | 26604.57 | -3.28% | Pass |
| c48_rr2.198_s42 | 265222.87 | +3.13% | 4960.25 | -8.01% | 8466.79 | -0.71% | Pass |
| c48_rr1.437_s42 | 231684.98 | +0.69% | 2557.85 | -11.04% | 4554.83 | -8.99% | Pass |
| c48_rr0.930_s42 | 158519.17 | +0.15% | 1561.68 | +0.10% | 2888.03 | +4.03% | Pass |
| c48_rr0.609_s42 | 104225.56 | -0.00% | 969.00 | -8.70% | 1665.84 | -4.71% | Pass |
| c64_rrinf_s42 | 247829.54 | +0.43% | 21040.43 | +0.37% | 35435.21 | -0.15% | Pass |
| c64_rr2.193_s42 | 267519.64 | +3.13% | 5786.51 | -10.27% | 9059.19 | -10.28% | Pass |
| c64_rr1.434_s42 | 216241.97 | +0.81% | 2347.52 | -14.27% | 4464.69 | -10.83% | Pass |
| c64_rr0.928_s42 | 145501.88 | +0.23% | 1357.22 | -14.09% | 2532.19 | -12.11% | Pass |
| c64_rr0.607_s42 | 96043.93 | +0.06% | 1031.18 | -9.08% | 1837.85 | -13.59% | Pass |

### Independent repeats for pfclean1

The three repeats use the same client and server. Changes below are relative to the November reference. The original full sweep remains unchanged.

| Workload | Metric | Run 1 | Run 2 | Run 3 | Median |
|---|---|---|---|---|---|
| c4_rr16.000_s42 | Input throughput | +11.44% | +11.03% | +7.82% | +11.03% |
| c4_rr16.000_s42 | Mean TTFT | -10.93% | -10.75% | -20.66% | -10.93% |
| c4_rr16.000_s42 | P95 TTFT | -10.44% | -10.39% | -13.62% | -10.44% |

### Independent repeats for pfclean2

The three repeats use the same client and server. Changes below are relative to the November reference. The original full sweep remains unchanged.

| Workload | Metric | Run 1 | Run 2 | Run 3 | Median |
|---|---|---|---|---|---|
| c4_rr16.000_s42 | Input throughput | +11.53% | +11.04% | +10.35% | +11.04% |
| c4_rr16.000_s42 | Mean TTFT | -10.99% | -10.80% | -10.20% | -10.80% |
| c4_rr16.000_s42 | P95 TTFT | -10.48% | -10.48% | -9.68% | -10.48% |
| c16_rr1.950_s42 | Input throughput | +3.15% | +2.49% | +2.61% | +2.61% |
| c16_rr1.950_s42 | Mean TTFT | -7.41% | -10.80% | -11.51% | -10.80% |
| c16_rr1.950_s42 | P95 TTFT | +11.47% | +11.33% | +10.54% | +11.33% |

## Build checks

Clean installation verified all seven native components after rebuilding. GPU operator tests passed 16/16. Deployment, CLI and benchmark tests passed 46/46 with the driver present. A driverless CPU-only container could not infer the vLLM device for one CLI test.

| Artifact | SHA-256 |
|---|---|
| `flash_mla-1.2.0+das.opt0.dtk2610-cp312-cp312-linux_x86_64.whl` | `9354172796e61f28e0cf4fc6b60c539e5bdddc378e99b8923bde1f62108a4d76` |
| `hcu_vllm_das_plugin-0.33.0-py3-none-any.whl` | `1315362c68fc66c6c03caf372ab308fb406fe7c9f38e2c83211731937d4c1dbe` |

The projection trial wheel and its independent rebuild have identical content for all 393 Plugin Python files. Both performance and quality runs used the installed Plugin on all eight ranks.

| Artifact | SHA-256 |
|---|---|
| Model-scoped Plugin | da786ed291086104981b4ca1c49e92882bbf9e593b7726e5954eeccc63dd1bf1 |
| Independently rebuilt Plugin | 55a2401f439a629012b90cb3cd92ad291501af83273f35d3cc4c91a7fb43a9b5 |

The second offline build reproduced 165 GPU executable sections in FlashMLA. Seven native libraries matched by SHA-256. With no driver, 50 tests passed and two failed on vLLM device detection and LightOp import. After isolating the CPU test from LightOp device discovery, the driverless batch suite passed 25/25. The suite with driver access and compute devices masked passed 52/52. All 16 GPU tests passed before the second sweep.

| Artifact | SHA-256 |
|---|---|
| `flash_mla-1.2.0+das.opt0.dtk2610-cp312-cp312-linux_x86_64.whl` | 6ed242236ce9de5a9a1b587b516723c42d599d645d4b15750175b4043ba1e3fa |
| `hcu_vllm_das_plugin-0.33.0-py3-none-any.whl` | 55a2401f439a629012b90cb3cd92ad291501af83273f35d3cc4c91a7fb43a9b5 |
