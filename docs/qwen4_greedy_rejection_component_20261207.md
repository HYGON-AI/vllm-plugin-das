# Greedy rejection four-to-two kernel candidate, 2026-12-07

One tiled vocabulary argmax kernel plus one sequential prefix/bonus selection kernel replaces the complete native greedy rejection chain (local stats, rejection, resampling, insertion). Original temperature0 acceptance and tie rules retained for finite/-inf logits; only valid sampled prefixes and counts are defined, matching the native uninitialized padding contract. Native learned drafts remain the input. No synthetic/periodic proposal or stochastic-distribution claim.

108 native GPU plus independent CPU comparisons pass across MTP1/2/3, FP32/BF16/FP16, strided buffers, multiple requests, random/ties/all-inf/mixed-inf logits, and every acceptance length; changed graph inputs are checked. Six rotating buffers and twelve alternating graph-event timing rounds per acceptance length:

| MTP depth | accepted | native us | candidate us | wins/12 |
|---:|---:|---:|---:|---:|
| 2 | 0 | 15.037060 | 8.418320 | 12 |
| 2 | 1 | 15.852471 | 9.370401 | 12 |
| 2 | 2 | 19.329552 | 10.107898 | 12 |
| 3 | 0 | 15.587060 | 8.686235 | 12 |
| 3 | 1 | 16.488307 | 9.647901 | 12 |
| 3 | 2 | 17.305808 | 10.643735 | 12 |
| 3 | 3 | 20.565797 | 11.337062 | 12 |

Local argmax64 registers/0 spills/32B LDS; finish11 registers/0 spills/0 LDS. These are offline synthetic component measurements, not end-to-end TPS, model quality or proof of arbitrary-NaN equivalence.

Owner integration fixture:19 negative admission cases,12 native GPU valid-prefix/count checks, non-greedy exact fallback, trace-replay preservation, default-off and idempotent enable pass. The native `_verify` AST is preserved except its sole rejection function call; the native source SHA256 is3441c8576efe208ed69c03101d3c7bc0cc0e945fef7951c284abfea9d2461bef. Existing sampling-parameter processing stays before rejection. Bound serving admission: BS1/MTP2/FP32 3x248320, CPU current-request temperature0, no adaptive verification/cache/block/FLY/watermark/replay/mask. Unsupported owners fall back. No GPU synchronization for admission.

Component evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/greedy-rejection-054329
Owner evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/greedy-rejection-owner-055754
Actual serving trial: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/greedy-rejection-serving-060025

The serving trial was launched, not yet accepted at this snapshot. Its own smoke, clean40/conditional80 and separate actual trace decide retention; no new TPS/full164 claim here. GPU component jobs do not overlap formal requests. Only plugin edited; no commit/push. Goal500 remains active/unmet.
