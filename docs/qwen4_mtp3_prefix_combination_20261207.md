# Native MTP3 plus retained private-head/QSA combination

This is a new configuration combination, not an isolated kernel speedup. The previous formal MTP3 rejection (228.983539 TPS) used neither prefix131072 nor QSA launch combo; these later changes alter draft work and therefore warrant one bounded whole-model comparison. The old M4 group32/router tile experiments remain closed and are not redeployed.

Candidate: native learned MTP depth3, index sharing enabled, private INT8 draft prefix131072, QSA combo, existing qualified M4 convolution/certified-head admission. Target BF16 head remains separate; no periodic/synthetic proposal. Existing M3-only kernel owners retain their shape fallback. This does not establish M4 eligibility for every M3 optimization.

Preceding configuration: native learned MTP2, same prefix/QSA combination, latest clean40 256.914672120 TPS, TPOT3.892342900ms, smoke10/10. No current-configuration full164 score; historical158 is not transferred.

Run contract: a new cold process; smoke10; two20-request rounds using the saved real8K/1K BS1 client commands, all1024 outputs, prefill/firstSSE excluded, slow requests retained. Trace capture is separate from formal request timing. Only if >0.5pct initial gain, independent clean40 confirmation; retaining also requires independent repeat >0.5pct and full164 >=158. Failed performance/quality/integration gates restore nativeMTP2, smoke10 and clean40/trace. No GPU component test may overlap this controller.

Trace follow-up: correlate all72 graph launches and every kernel, verify prefix-head counts, rank actual M4 hotspots, and report profiler durations separately from clean TPOT/TPS. No prediction of500TPS or gain from a component-only result.

Selective GDN checkpoints remain research: ~39us/30layers in the old synthetic weighted component estimate, before lifecycle/prefill/fallback costs. Current GDN metadata has accepted counts and physical slot IDs but no explicit request-generation tag; reusable slots alone cannot identify a new request. Native GDN ReplaySSM explicitly rejects speculative decoding. A production implementation must establish invalidation and native-state publication across prefill, partial acceptance, padding, batch/shape fallback and request reuse; no private state cache is deployed from the offline fixture.

Trial directory: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/native-mtp3-prefix-serving-052512
Recorded: 2026-12-07 05:30:21
