# Kimi K3.1 TTFT and API1 renderer parallelism

Validation date: 2026-11-28, sj, branch perf/kimik31-decode-metadata-boltops.

The 128K text-input benchmark in run 6 has a long admission ramp despite
sufficient KV capacity. BS64 has 6.579 s mean / 10.821 s P99 client TTFT,
and BS96 has 9.425 s mean / 16.193 s P99. All requests become resident
before the first request completes, with no preemption. From the first
active metric sample to a fully running batch, the observed ramps are
9.68 s and 14.68 s respectively (sampling resolution about 0.6 s).
BS64 is balanced at eight requests per DP, so uneven DP placement alone
cannot explain that case.

The installed renderer offloads tokenizer calls to a ThreadPoolExecutor
whose default renderer_num_workers is one. Global routing through a single
API process does not require serial tokenization. The existing tiktoken
patch speeds the underlying encode, but still scans every character with
the wrapper's Python whitespace splitter before submitting native encode
work. CPU reproduction of 16 long prompts takes 2.034 s with one renderer
worker. Increasing threads alone reaches only about 1.24 s at four workers.

The fix keeps the existing 400,000-character outer boundaries and 25,000
consecutive whitespace/non-whitespace limit. Native str.split and regex
split check both run types. A chunk with no oversized run is sent unchanged
to the encoder. A chunk with an oversized run retains the original splitter
and therefore its exact cuts. A startup compatibility probe gates the common
path; per-instance splitter replacements retain their own implementation.

Both API1 launchers now default KIMI3_RENDERER_NUM_WORKERS to four and pass
--renderer-num-workers only on the API node. --api-server-count remains one;
other nodes remain headless. The original start_dpep_iLB_pod2_kimi31_so.sh
is unchanged. Deployment copies remain alongside it in /pod/workspace;
tracked snapshots are under scripts/benchmarks/kimi_k31. Setting
KIMI3_RENDERER_NUM_WORKERS=1 restores serial rendering. The existing
VLLM_HCU_TIKTOKEN_FAST=0 switch still disables the tokenizer patch.

Thirty focused CPU tests pass, including exact chunk boundaries, oversized
runs, random chunks, Unicode whitespace and fallback behavior. A real
model-tokenizer check compares token IDs with the previous implementation
on four long inputs and five special/Unicode/boundary inputs. All match.
After the fix, 16 long prompts take 0.508 s at four renderer workers
(one: 1.216 s; two: 0.742 s; eight: 0.535 s). These isolated CPU results
are not a prediction of end-to-end speedup.

Runtime revision: a02114e01e12e762f2d8cce0e066bf3817430655.
CPU evidence: /pod/workspace/topk_investigation_20261128/ttft_fix/.
Full-serving validation: /pod/workspace/bench_k31_1128_128k_ttftfix_20261128/.
The service restarts all eight pods before testing because profiler-then-reuse
was already observed to fail. The validation uses the original text-input
CLI, 128K input and 1024 output, with detailed request timings retained.
Synthetic constant KV and acceptance length five are unchanged; these runs
do not measure actual prefill performance or model accuracy.

## Completed full-serving validation

2026-11-28, sj. Runtime revision: a02114e01e12e762f2d8cce0e066bf3817430655.

Original text-input CLI: random 131072 input / 1024 output tokens, temperature 0, ignore EOS, one API process, four renderer workers. GPU configuration matches run 6.

Synthetic constant KV (0.015) and acceptance length 5 are unchanged. These results measure this serving/decode setup; they do not measure real prefill or model accuracy.

New measurements: BS16, 32, 80, 128, in that order. BS64 and 96 reuse the immediately preceding validation on the same restarted service and revision; neither was rerun. Their exact source paths and SHA256 are in reused_results.json. No torch profiler was used on this service.

## Run 7 versus run 6

| BS | Origin | TPOT ms | Mean TTFT s | P99 TTFT s | Output tokens/s | TPOT change | P99 TTFT change | Throughput change |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | newly_measured | 23.209 | 1.735 | 1.858 | 639.78 | -1.68% | -41.96% | +5.57% |
| 32 | newly_measured | 28.965 | 2.780 | 3.187 | 1002.08 | -1.86% | -44.97% | +7.46% |
| 64 | reused | 39.311 | 3.950 | 4.547 | 1465.67 | -1.91% | -57.98% | +11.67% |
| 80 | newly_measured | 47.430 | 4.045 | 5.383 | 1528.88 | -0.35% | -59.91% | +11.05% |
| 96 | reused | 51.853 | 5.353 | 6.544 | 1654.48 | -3.00% | -59.59% | +14.27% |
| 128 | newly_measured | 50.521 | 16.650 | 63.364 | 1409.24 | -3.25% | -5.37% | +5.29% |

## TPOT across runs

| BS | Run 4 ms | Run 5 ms | Run 6 ms | Run 7 ms | Run 7 TPOT change vs 4 | Run 7 throughput change vs 4 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 28.030 | 27.450 | 23.606 | 23.209 | -17.20% | +25.53% |
| 32 | 34.880 | 34.375 | 29.516 | 28.965 | -16.96% | +24.92% |
| 64 | 47.577 | 47.320 | 40.077 | 39.311 | -17.37% | +78.24% |
| 80 | 45.830 | 56.174 | 47.596 | 47.430 | +3.49% | +70.06% |
| 96 | n/a | 62.036 | 53.456 | 51.853 | n/a | n/a |
| 128 | n/a | 61.440 | 52.219 | 50.521 | n/a | n/a |

## Capacity and validation

| BS | Peak running | Per-DP running at peak | Peak capacity waiting | Peak deferred waiting | Preemptions | Failed |
|---:|---:|---|---:|---:|---:|---:|
| 16 | 16 | 2,2,2,2,2,2,2,2 | 0 | 14 | 0 | 0 |
| 32 | 32 | 4,4,4,4,4,4,4,4 | 0 | 18 | 0 | 0 |
| 64 | 64 | 8,8,8,8,8,8,8,8 | 0 | 35 | 0 | 0 |
| 80 | 80 | 10,10,10,10,10,10,10,10 | 0 | 19 | 0 | 0 |
| 96 | 96 | 12,12,12,12,12,12,12,12 | 0 | 47 | 0 | 0 |
| 128 | 104 | 13,13,13,13,13,13,13,13 | 24 | 36 | 0 | 0 |

BS16 through BS96 reach full residency without capacity waiting. Deferred waiting during admission is tracked separately from capacity waiting.

BS128 reaches 104 concurrent running requests with a peak of 24 waiting for capacity. Its P99 TTFT includes a second admission wave. Its mean TPOT is an average over changing running concurrency, not a fully resident 128-request decode measurement.

All 416 represented requests complete, including 256 newly measured and 160 reused; 425984 output tokens, zero failures and zero preemptions. Input and output token counts match the corresponding baseline cases. Baseline raw JSON files for runs 4/5/6 and the original launcher SHA256 are unchanged.

These are single measurements per case. No repeatability confidence interval is claimed.

Results: /public/home/liuwenchao/pod/workspace/bench_k31_1128_128k_7
