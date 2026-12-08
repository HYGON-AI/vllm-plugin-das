# Hy3 Channel INT8 EP8 v0.33

Historical user-run service: run/20261208_111743, Application startup complete.
HumanEval: 152/164, 92.68%; raw report retained in humaneval.json.
Core3e7a4fe40e, Adaptera625e68f, Plugin44bfe6d plus working changes.
Runtime uses candidate gfx936 native binaries under artifacts/core-native-gfx936,
not arbitrary installed Core libraries. The submitted source is not a fresh wheel qualification.

## Implementation and limits

Core owns model, CT loading, routing and reduction. Plugin admits only Hy3 BF16
E192/local24/H4096/I1536/top8 EP8 on gfx936; existing EP2 remains separate.
The native AITER component recheck FAILED numerical comparison (77.1% mismatch);
retain that failure. The Hy3 execution guard forces whole-call Core Triton fallback
rather than executing the unqualified native plan. AITER selection is not ASM
qualification or a performance improvement. No new Adapter production change.
The historical parser CPU check passed; native/Graph and final-source model
revalidation remain separate. Do not interpret the model score as native-plan acceptance.

## Recorded launch recipe

    vllm serve /public/opendas/DL_DATA/llm-models/Hy3-Channel-INT8-w8a8 --tensor-parallel-size 8 --host 127.0.0.1 --port 8202 --served-model-name default_model --trust-remote-code --enable-expert-parallel --dtype bfloat16 --attention-backend FLASH_ATTN --moe-backend aiter --kv-cache-dtype fp8_e5m2 --enable-prefix-caching --speculative-config.method mtp --speculative-config.num_speculative_tokens 3 --enable-auto-tool-choice --tool-call-parser hy_v3 --reasoning-parser hy_v3 --max-num-batched-tokens 16384 --max-num-seqs 64

Effective model length in engine log:262144. See original run's test.sh for source overlay and native selection.
AI-assisted preparation; original full-model evaluation manually executed by user.

## 028 contract migration candidate (subsequent run)

Hy3 EP8 now uses the52c7bf4 selector, weight and scale layout preparation
and public AITER execution contract; no solution keeps Core fallback.
This supersedes the earlier unconditional Hy3 fallback for this exact geometry.
Core loading and communication owners are unchanged. Vendor helper caches
are retained; runtime Graph/reload qualification is not inferred from eager.

Service run20261208_152525 reached readiness with the isolated candidate source.
HumanEval150/164 (91.46%),164 requests succeeded, no request errors.
Report:humaneval-028-contract.json. Compared with the original fallback cohort,
the same12tasks fail and tasks101/130 additionally fail; no failed sample is
token-truncated. Prompts match. Candidate max_tokens30000, baseline16384;
baseline sent enable_thinking=false, candidate omitted it. Checkpoint template
defaults reasoning_effort=no_think; neither cohort retains nonempty reasoning.
These are historical cohorts, not a controlled numerical equivalence proof.

Synthetic saved-input component comparison: both actual028 AITER and033 AITER
produce bitwise-equal outputs for each shuffle request. Both select Triton,
need_shuffle=false and need_shuffle_scale=false; each differs from Core
fallback by max_abs0.4306640625 and fails the existing comparison tolerance.
No independent oracle verdict, performance or native ASM acceptance is claimed.
This execution change remains a candidate pending independent numerical,
changed-input Graph, checkpoint-weight and final installed-combination checks.

## Review correction: production remains fallback

The subsequent028-contract early execution branch was removed from production after review.
It bypassed the unqualified-plan guard and omitted solution-specific expert-map and shuffle contracts.
The exact028 helper is retained only at tools/diagnostics/hy3_dispatch_028.py for comparison, not imported by production.
All Hy3 native plans remain refused until independently qualified; original canonical tensors reach Core fallback.
The150/164 report describes the removed experimental path only, not the current production route.
The independent811 tool candidate is unchanged and remains experimental.
