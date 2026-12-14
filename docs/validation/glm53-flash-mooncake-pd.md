# GLM-5.3 Flash channel FP8 Mooncake P/D validation

This change enables GLM5Next replicated-state PCP producers, preserves Kpool
state-page IDs during Mooncake transfer, and removes token-padding rows from
compressed single-token indexer decode lengths before the upstream copy.
KDA CP head sharding remains unsupported for this P/D path and is rejected.

## Validated configuration

- Image: `vllm:0.28.1-ubuntu22.04-dtk2610-py3.12-20261127-2113`.
- Model: `GLM-5.3-Flash-Channel-FP8-w8a8`.
- Producer: TP1 / PCP8 / EP; consumer: TP1 / DP8 / EP, on separate eight-card hosts.
- ModelRunner V2, eager execution, `FLASHMLA_SPARSE`, `fp8_ds_mla`,
  `deep_gemm`, `allgather_reducescatter`, prefix caching enabled.
- `VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD=0` on producer.
- Context 32768, batched tokens 8192, maximum sequences 16.
- Built-in MTP3 with local argmax reduction for the subsequent HumanEval run.

## Evidence and limits

Without MTP, 12 short/long, repeated-prefix and concurrent requests completed
real P/D transfers with correct final answers; 11/12 raw messages matched the
standalone consumer (one differed in reasoning text). A short request transferred
202.778 MB. The MTP3 idle-DP padding failure was reproduced with the real upstream
helper on CPU; its fix passed 36 request/padding/compression/width cases.

The subsequent P/D HumanEval run on 2026-12-04 used EvalScope 1.15.1, temperature
0, reasoning effort `low`, concurrency 4, max output 30000, and all 164 samples.
The original report was 148/164 (90.24%). Thirteen additional outputs failed
Python parsing solely because `</think>` remained before otherwise valid code.
Removing that reasoning delimiter and rerunning the original task tests, without
regenerating or changing solution code, recovered all thirteen: 161/164 (98.17%).
The remaining failed tasks were HumanEval/97, /132, and /145. All generations
ended with `stop`; maximum output length was 626 tokens.

Use `--reasoning-parser glm45` on the servers and verify that the proxy returns
answer-only `message.content` before new evaluations. The reported 98.17% is an
offline regrade of saved P/D outputs, not a fresh parser-enabled generation run.
No matched non-P/D HumanEval baseline or throughput qualification is claimed.
The separate DeepEP low-latency terminal-patch initialization issue is not fixed
here; these results use `allgather_reducescatter`.
