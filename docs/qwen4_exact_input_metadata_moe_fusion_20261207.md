# Exact input metadata and full-MoE fusion disposition, 2026-12-07 07:41:12

Current restored nativeMTP2/prefix131072/QSAcombo/greedy1/counts1 service: 256.374779122 puredecode TPS, TPOT3.900539684ms, 40 actual BS1/8192input/1024output requests, prefill/firstSSE excluded, all slow requests retained. Freshsmoke10/10; no new current-configuration full164, historical158 not transferred. Earlier same-recipe independent80=257.984127896TPS remains historical evidence, not the latest process measurement. Goal500 active/unmet. No source-level optimization from this phase is enabled in serving.

Native MTP index refresh candidate completed40 at256.915744902TPS versus preceding257.984127896TPS, then restored40 at256.374779122TPS. Extra score/index-expand pair is proven by actual trace (952to954kernels/step, score11to12); no repeatable qualifying gain established, not a numerical/path failure. Do not infer a unique slowdown cause, especially given adjacent baseline variation. Native shared indices retained. Full separate trace audit: native-mtp-index-refresh-serving-063304/launch-reduction-index-final-analysis.json.

## Greedy integer metadata composition candidate

288 native/independentCPU changed-graph checks pass. BF16 actual-size vocab248320/int64 indices, other supported dtypes, strided logits/state, prefill thresholds, placeholders, ties/all-inf and all acceptance prefixes tested. Current complete greedy2+sampled/rejected1+draftcounts1 versus fusedgreedy2. Resources finish11registers/0spills. Offline only; explicit output tensors, no owner/private-state cache. Park for composition: the saved~2.8us/step is too small to establish a service gain by itself; no model restart or full164 for it.

| accepted drafts | baseline us | candidate us | wins/12 |
|---:|---:|---:|---:|
| 0 | 11.692487 | 8.790412 | 12 |
| 1 | 12.681656 | 9.813742 | 12 |
| 2 | 13.417070 | 10.592489 | 12 |

## Whole-expert CTA and recomputed output partitions

Both mechanisms pass432 exact whole-output/diagnostic checks each across6actual checkpoint banks,32real M3 positions/bank pluszero/tiny/padding. Each has96selected independentCPU INT64 gate/down dot-product checks, preserving native BF16 cuts, routed/shared quantization and weighted-output boundaries. No native tolerance was loosened. All normal paths0spills. CompleteMoE includes unchanged router/inputquant/outputsum;12alternating timing rounds perconfiguration.

| mechanism | config | CTAs | baseline us | candidate us | wins/12 |
|---|---|---:|---:|---:|---:|
| moe-single-cta | {'kg': 32, 'dn': 128, 'warps': 4} | 27 | 58.026628 | 145.548251 | 0 |
| moe-single-cta | {'kg': 32, 'dn': 256, 'warps': 8} | 27 | 58.067739 | 109.383818 | 0 |
| moe-recompute-partition | {'kg': 32, 'dn': 256, 'warps': 8, 'parts': 2} | 54 | 58.094409 | 92.228830 | 0 |
| moe-recompute-partition | {'kg': 32, 'dn': 256, 'warps': 8, 'parts': 4} | 108 | 58.121079 | 121.607701 | 0 |

Close both tested fusion mechanisms. Whole-expert CTA avoids global intermediates and synchronization but only27CTAs underfill64CUs. Recomputing gate/up+quant perdownpartition raises this to54/108CTAs;the best92.23us still loses to58.09us. Extra duplication, sequential work and resource scheduling prevent launch reduction alone from paying off; these measurements do not isolate one unique hardware cause. No serving owner, extraHumanEval or TPS gain claimed.

## Target input metadata3to1 component

128 changed-graph comparisons against the native expansion->position/seq->sampled/draft token assembly chain and independentCPU oracle. Includes int32/int64 state mapping, multiple requests/nontrivialslots, new-token0/1, partial/zero draft counts, prefill/prompt-tail boundaries, querylength>1024 and full seqpadding/sentinel tails. Sixbuffers,12alternating completechain timings: 6.992495->3.540417us, 12/12 wins. Resources:{'registers': 9, 'spills': 0, 'shared': 0}. Synthetic metadata fixture, not actual full-model performance; no owner or input-preparer branch selected in service. Explicit tensors only, no cache.

The similarly named native MTP draft prepare_prefill_inputs kernel was reviewed and is required even for decode: it shifts tokens/positions, selects accepted last-token indices and resets draft metadata. It must not be skipped merely because its name contains prefill. Identity-logits gather remains only a source-level idea: CPUquery/logit cumulative arrays can establish identity for bounded cases, but inputaliasing, adaptive/PCP/sharded/fastprefill fallback require an owner contract; no serving optimization claimed.

All component controllers waited for formal requests and separate profiles to end, ran sequentially onGPU0, and kept formal success counters unchanged. Only plugin source edited, no commit/push; vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. HIP_GRAPH_ACCUMULATE_DISPATCH=0, nativelearnedMTP2, sharedmultistreamoff, no periodic/synthetic proposals.

Artifacts:

- greedy-metadata: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/greedy-metadata-065301
- moe-single-cta: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-single-cta-071550
- moe-recompute-partition: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-recompute-partition-073040
- input-prep-fusion: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/input-prep-fusion-073859
