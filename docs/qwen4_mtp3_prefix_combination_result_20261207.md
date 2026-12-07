# Native MTP3/prefix131072/QSA combination outcome

Same saved real BS1 8192-input/1024-output client requests; prefill/firstSSE excluded and all slow requests retained. Candidate cold smoke10 passed. Configuration combination, not an isolated kernel gain.

Baseline nativeMTP2: 256.914672120 TPS, TPOT 3.892342900ms, 40 requests.
Candidate nativeMTP3: 239.913649082 TPS, TPOT 4.168166354ms, 40 requests; relative 0.933826189.
Retained fresh process: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/native-mtp3-prefix-serving-052512/prefix131072-restored; 254.363910712 TPS, TPOT 3.931375317ms. Native MTP depth 2.

Formal global counter-window mean acceptance lengths: baseline 2.408208867, candidate 2.597868832. This source performs both warmups before metrics-before; global counter publication can lag window boundaries. These are not exact per-request decode-only acceptance rates and cannot uniquely explain the throughput difference.

Full164 for retained configuration: False. Historical158/164 is not transferred. Goal500 reached: False. No periodic/synthetic proposals. All implementation/tool changes in plugin, no commit/push, vLLMdiffSHA256 032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b.

Actual separate trace graph correlations and all kernels are audited in actual-mtp3-prefix-vs-mtp2-traces.json. Profile durations remain separate from clean TPOT/TPS. Static AST graph quantization calls are in static-graph-quant-audit.json and are not dynamic kernel counts. Original traces are preserved.
