# DeepSeek-R1-W4A8-V2_6: nmz gfx938 and 811 gfx936

## Delivery and acceptance

This model has one combined feature commit: the existing nmz path remains in
place, and the 811 path adds the narrow legacy checkpoint-scale MOE_C bridge.
On 2026-12-12 the user explicitly accepted the measured 160/164 HumanEval
result and subsequently requested this combined commit. Acceptance is a user
decision, not a claim of baseline equivalence or a passing no-truncation audit.
Retain the original audit files, exit codes and all failed tasks.

The common frozen source bases are Core
`3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d`, Adapter
`ea31c7399d8ddd946b956a04495a1fab5023f3e3`, and Plugin
`93a3c6b3061b6b11dfc2d93e3beec94908fa27a8`. Core and Adapter have no new
code delta in this feature; do not create empty companion commits or import
unrelated model changes. Earlier upstream features are dependencies, not new
commits to squash or duplicate.

## nmz qualification: reuse, not a new provider

The gfx938 nmz10 source-overlay run used the common frozen bases with installed
0.33 native binaries. Its original command uses TP8 without EP, E4M3 KV and
131072 context; do not replace these with the 811 profile below. Core owns
DeepSeekV3/MTP. Adapter already owns gfx938 dense E4M3 FlashMLA admission
(`379cc7c`, `56b2919`, `94e694e`); Plugin already owns packed SlimQuant
(`54c9771`, `254fa1a`, `f92b727`). No nmz product delta was needed.

```bash
vllm serve hygon/DeepSeek-R1-W4A8-V2_6 \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --quantization slimquant_w4a8 \
  --attention-backend FLASHMLA \
  --moe-backend aiter \
  --kv-cache-dtype fp8_e4m3 \
  --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v3 \
  --reasoning-parser deepseek_r1 \
  --max-model-len 131072 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 64
```

Project `test.sh` adds localhost/8206/`default_model` and an offline model-path
binding, not different inference settings. It is unchanged by this commit.

nmz10 completed service startup, Graph, two waves of 64 simultaneously running
requests and full HumanEval: **160/164, 97.5609756098%**, zero request errors,
164 natural stops. Failures: /27, /116, /145, /163. There is no matched v0.28
baseline for this nmz profile. Independent E4M3 native numerical qualification
and near-limit context coverage remain separate, uncompleted gates; the model
score does not substitute for them. Evidence under the model project's `run/`:
`original-service-20261211_141337/` and
`original-features-20261211_151319/delivery.json`.

The later nmz105 installed-wheel run also scored 160/164, but /47 and /116 hit
the 30000-token cap; /145 and /163 failed code tests. Its strict audit failed.
This is a different stack: Adapter `338e7a717056a4e278ee06e051fccb3b6550d37a`,
Plugin `446d004e3969bb9456b9444b253e663a824f4a74`, Core base `3e7a4fe40e` plus
the pre-existing patch digest
`c878e314bdcc041f371b3a25c159353f1f568dc0b275bff8e0b0d525c526ceb2`.
Keep it as historical installed-stack evidence, not a clean-Core or final-commit
qualification. Receipts: `run/delivery-installed-nmz105-20261211_204311/`.

The new bridge rejects gfx938 and non-EP topology, leaving the existing nmz
prepared path selected. The nmz whole-model results predate this commit; they
are not a fresh final-commit nmz accuracy run. Do not claim otherwise.

## Ownership and prior features

Core remains unmodified and owns DeepSeekV3, MTP, routing, expert loading,
allgather/reducescatter, cache allocation, scheduling and parsers. Adapter already
provides dense MLA E5M2 on gfx936. Do not duplicate either implementation.
Plugin packed SlimQuant support (#578, `54c9771`), rank-local EP (#580,
`254fa1a`) and prepared backend selection (#615, `f92b727`) are already present.

The installed v0.28 reference is Core `29071fe` with Plugin `52c7bf`.
Trace `SlimQuantW4A8Int8AiterMoEMethod.get_fused_moe_quant_config`,
`prewarm_aiter_w4a8_moe` and `apply_aiter_w4a8_moe` under legacy
`vllm_hcu/model_executor/layers/quantization/`. The former deliberately retains
raw checkpoint scales for MOE_C; the native host applies the INT4 x16 factor.
The v0.28 selector returns MOE_C for the R1 local-shard geometry. Selector
inspection is not a full-model profiler trace and must not be reported as one.

The v0.33 prepared API correctly uses unpacked signed INT4 with normalized
x16 scales for its `triton/raw` selection. Reusing those scales with the old
host ABI double-compensates the weights. This bridge qualifies the legacy
checkpoint-scale ABI separately; it does not change AITER's generic router.

## Narrow admission and lifecycle

`slimquant_legacy_moec.py` admits only BF16 SlimQuant, SiLU, 256 global experts,
32 local experts, hidden 7168, intermediate 2048, top-k 8, EP8, expert TP1,
DP1, a configured token budget at most 16384, and allgather/reducescatter on gfx936. The surrounding packed method still
rejects offload, bias, activation overrides, LoRA, PCP, SP and EPLB.

Torch/AITER/Triton distribution versions and the three host scale/layout wrapper
hashes are pinned in the module. Native provenance is independently recorded
with device qualification; a package version alone is not a native audit.
Other hardware, dtype, geometry, topology or host bytes keep the existing
prepared path. Requalify rather than expanding this allowlist on trust.

After every required expert shard is loaded, shuffle once through the public
legacy API using signed INT8 containers and raw FP32 checkpoint scales. The
shuffle can mutate inputs; do not prepare a raw weight twice. Keep only the
selected resident layout. Once selected, an unavailable MOE_C configuration
raises rather than interpreting the same storage as another backend. Weight
updates still require restart. The qualified nonempty token range is 1..16384;
empty inputs return an empty output without a native launch.

Reuse Core's expert map and the existing Graph-safe padding adapter before
native execution. Replace off-rank IDs with distinct unused valid local IDs,
zero their route weights and zero wholly unused input rows. Passing -1 directly
or assigning every padding slot expert 0 is unsafe. Core still owns shared
experts and the reducing dispatcher.

## Unchanged launch contract

```bash
export NCCL_GRAPH_MIXING_SUPPORT=1
vllm serve hygon/DeepSeek-R1-W4A8-V2_6 \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --dtype bfloat16 \
  --safetensors-load-strategy prefetch \
  --attention-backend FLASHMLA \
  --moe-backend aiter \
  --all2all-backend allgather_reducescatter \
  --kv-cache-dtype fp8_e5m2 \
  --block-size 64 \
  --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"use_local_argmax_reduction":false}' \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v3 \
  --reasoning-parser deepseek_r1 \
  --no-async-scheduling \
  --max-model-len 32768 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 64
```

No backend, KV dtype, prefix, MTP, Graph, context or concurrency relaxation is
an acceptance substitute. The local offline model binding and localhost port
8206 are deployment-only additions, not a new inference recipe.

## Complete HumanEval protocol

EvalScope 1.15.1 runs all 164 HumanEval tasks with one response per task,
batch size 8, seed 42, temperature 0, top_p 1 and max_tokens 30000. Preserve the
service's `deepseek_r1` parser and the project's extraction/scoring semantics.
For 811, SDK timeout is null and there is no overall service/evaluation deadline;
the unchanged official generated-code execution limit remains four seconds.
nmz uses its original generation timeout of 6000 seconds. Generated code runs
only in the no-network/no-GPU/non-root, read-only, resource-limited Docker
scorer. Do not execute it on the credential-bearing host.

With the isolated scorer already started and its URL supplied securely, use
the respective project's existing entry point against its already running
service, rather than launching a second model or changing its scripts:

```bash
export VLLM_API_URL=http://127.0.0.1:8206/v1
export VLLM_SERVED_MODEL_NAME=default_model
EVAL_BATCH_SIZE=8 EVAL_MAX_TOKENS=30000 EVAL_LIMIT=164 \
  bash nuhup-acc.sh --foreground
```

## Evidence and acceptance status

811-08 project evidence starts at
`run/initialization-20261212_0055/`. Before the bridge, original-command service,
Graph, prefix, 32768 context and two actual 64-running request waves passed.
Full HumanEval scored 159/164 (96.9512195122%) versus same-host v0.28 162/164
(98.7804878049%). Prompts and token IDs matched all 164 questions. Candidate
regressions are /32, /50 and /116; /116 hit the unchanged 30000-token cap.
Both cohorts failed /145 and /163. There were no request errors. These are
pre-bridge results, not precision qualification of this change.

Direct legacy host probes in both runtimes pass 10 random-weight sampled-row
cases each, including changed-input/route Graph replay for batches
1/8/64/256/16384. Independent FP32 reference thresholds were fixed beforehand:
rtol .03, atol .03125, cosine >= .999 for nonzero outputs. A further 40-case
local-shard EP/padding probe passes; all 10 all-local sampled outputs match
v0.28 bitwise. This does not prove eight-rank collective or full-model accuracy.

The first production-bridge diagnostic mistakenly shuffled the same mutable
weight twice and failed numerics; retain `moec-product-033/`. The corrected
single-prepare run has its own evidence directory. Keep the initial CPU import
failure (missing new file in the persistent development overlay) separately
from subsequent tests. Neither failure may be silently overwritten.

The first bridge service run, `candidate-moec-811-gfx936-20261212_060732`, passes
startup/Graph, smoke, prefix, context and the first 64-request wave. Its second
wave has one exact `\\boxed{26}` answer rather than the requested bare integer;
the strict format gate fails and the controller cleans up, before HumanEval.
All responses stop; preserve this format failure rather than weakening parsing
or calling it an engine crash. A later run must retain any functional failure
even when continuing to collect complete precision evidence.

Self-review adds configured-token-budget admission and selected-path logging
through the Core logger, plus a Triton version pin. These guard/log changes do
not retroactively qualify the first run as final-source validation.

## 811 final-source result and subsequent user acceptance

`run/candidate-moec-final-811-gfx936-20261212_065926/` completes original-command
startup, FULL_AND_PIECEWISE Graph, smoke, cold/hot prefix, 32768 context and two
64-running request waves. All 128 answers in this run are strict integers, with
no answer wrappers. Eight ranks each log 59 selected legacy MOE_C layers.
The earlier format failure remains archived; it is not erased by this run.

Final CPU regression is 73 passed / 10 HCU deselected. The final bridge passes
40 local-shard random-weight/changed-route Graph cases with the same independent
oracle and fixed thresholds. This still does not qualify other host versions,
geometry, token budgets or topologies.

Complete HumanEval scores **160/164 (97.5609756098%)** versus v0.28
**162/164 (98.7804878049%)**, a loss of 1.2195121951 percentage points.
There are zero request errors, 161 natural stops and three 30000-token cutoffs
(/47, /145, /146). /32 fails the unchanged four-second official execution
limit. Gain versus v0.28 is /163; losses are /32, /47 and /146. /145 fails both.
Before the bridge, v0.33 scored 159/164; the one-question observed increase is
not proof of kernel causality or statistical equivalence.

Both baseline/final rendered prompts, token IDs, messages and actual input
token counts match all 164 tasks (26909 input tokens). No answer repair,
resampling, failed-task removal, output extension or score substitution occurs.
The unmodified generated /32 code passes a separate isolated `[1,1]` polynomial
counterexample but times out on `[1,-1]`: it searches the wrong side of `1-x`.
That demonstrates an answer-level algorithm defect, not why model generations
diverged. These diagnostic cases never replace official grading.

The generation/evaluation process exits 0, but the strict no-truncation audit
and controller exit 1. Keep this failure. The user subsequently accepted the
measured accuracy on 2026-12-12; this does not change those original exit codes
or mean that the no-truncation gate passed.
The final source check covers 8038 tracked/untracked Python and evaluation
helper files with zero changes. Core and Adapter remain clean, and the two
global installed stacks remain byte-identical to their initial receipts.
Owned model/evaluation processes and isolated scorer are stopped; GPUs return
to about 2 MiB each. Teardown warnings remain in the logs.

The user requested submission after accepting this score. This authorizes the
combined feature commit without erasing the baseline loss or cutoffs. Further
investigation and full-model performance claims are outside this delivery.
Run generated-code scoring only in the no-network/no-GPU/non-root Docker sandbox.

Final 811 evidence is under
`run/candidate-moec-final-811-gfx936-20261212_065926/`, with predictions/reviews
under `run/accuracy-20261212_074519-546924/20261212_074542/`. The nmz copy is
`run/bw1000-811-gap-audit-20261212_004618/811-evidence/`. Source manifest digest:
`57ac8da829cb76800a1c45838e9026d19a9915475650d7bd74265315d0c90bc5`.
The four delivered Python implementation/test files are byte-identical to the
frozen 811 candidate; only this Skill's acceptance/combined-profile text changes.

Submission-time nmz30 CPU recheck against the frozen three-repository source
overlay passes **136 tests, 14 HCU cases deselected**, with device visibility
empty. The initial wider run against the container's older global Core failed
nine packed-method cases because it lacks derived-buffer/reload APIs; the
correct frozen Core overlay resolves those failures without production changes.
A temporary Numba cache directory resolves an earlier unrelated collection
permission error. No GPU service or new accuracy cohort is run for this
documentation-only acceptance update.

For rollback, revert this feature before a fresh process starts, retaining the
existing prepared provider; no command changes are needed. Never switch a
loaded layer's physical layout in place. Core and Adapter have no code delta.

### Repeated postprocessing guard

Reject process_weights_after_loading when _slimquant_ready is already true, before clearing readiness or entering either preparation path. A real checkpoint reload retains the existing loader behavior: first local write invalidates ready and clears all shard ledgers; incomplete generations remain rejected. The new CPU control-flow regression executes the production function body with an explicit non-native shuffle fixture and checks unchanged weight identity/content, ready state, shard ledgers and prepared owner after a rejected second call. It is not native shuffle numerical or HCU model qualification. Original 162/164 (028), 159/164 (033 before), 160/164 (033 after) and three output-limit cases remain unchanged; this defensive fix does not explain those score differences. No new eight-card/Graph/model run was performed.
