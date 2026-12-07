# GPU0 resumed, official benchmark and independent diagnostics, 2026-12-07 10:33:50

Official vLLM random8192/1024,BS1,40requests,temperature0,ignoreEOS,seed42,two warmups. All40 succeeded. Decode TPS excludes TTFT, computed as1000/official meanTPOT. Cold-start smoke10 passed10/10. Native learnedMTP2, no periodic/synthetic speculation. No newly retained inference implementation in this phase;500 goal remains unmet.

| Measurement | Value |
|---|---:|
| Official meanTPOT ms | 3.900925784 |
| Decode output token/s, reciprocal official meanTPOT | 256.349404024 |
| Native wall-time output throughput token/s, includes prefill duration | 189.412027103 |
| Earlier official reference decode TPS | 252.014419460 |

BA scheduling candidate passed288 bitexact whole-GDN checks but41.677020->41.601455us (~0.18%) is insufficient to promote. Code stays offline; no production hook.

## MoE weight-storage diagnosis

Saved actual19-distinct-expert route fixture with synthetic INT32 weight payloads. Six independent banks, twelve rotated/reversed timing rounds, complete scheduled checksum outputs equal for original/compact/expanded storage. Continuous stream reads20unique matrices; scheduled kernels read25logical groups. Gathering/repacking is outside timing and has to be charged before any proposed inference use. These timings do not represent model quality, HBM hardware transactions, useful compute peak utilization or a serving speedup.

| Family | Original routed read us | Compact same routes us | Expanded sequential groups us | Unique contiguous stream us |
|---|---:|---:|---:|---:|
| gate | 26.472201 | 26.439986 | 28.868867 | 23.415534 |
| down | 15.831097 | 15.607764 | 16.346653 | 13.649993 |

## Separate official8K1K trace

`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/resume-official-mtp2-101747/native-mtp2-restored/trace/dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.1796610688978082454.pt.trace.json.gz`

Kernel count22848,graph launches72,verified24-step retained signatureTrue,kernel-union gap2.7458%. Profiler timings/client TPS are excluded from acceptance. Gaps alone do not establish CPU causality or kernel utilization. Full ranking: `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/resume-official-trace-102457/ranking.md`.

Only plugin implementation/source edited; vLLM diffSHA256 `032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b` unchanged; plugin diffcheck passed. HIP_GRAPH_ACCUMULATE_DISPATCH=0,shared-expert multistream disabled. No new full164 is attributed to this configuration. Separate earlier custom repository-text and SPEED qualitative measurements are not official8K acceptance results.
