# MiniMax M2.5 Channel-INT8: complete BoltOps fallback candidate

## Ownership and source evidence

Core f2d869d40501331a41d0598eb6a7d48a7885db89 and Adapter
a625e68f65b3170516321d0a6d7059124a37c7a8 remain unchanged. The working
Plugin starts at 91d593c23731f0e2b35e2fc055a3bfa9b5833cc5 with pre-existing
MiniMax EP8 admission changes; those changes are preserved, not attributed to
this fallback migration.

Historical Plugin AITER dispatch is traceable to
85a4ad54f3c29c6ea92380d506a1f128e1d87bed (PR #40). INT8 quantization
compatibility history includes 6ac6c9900612e33d612699c77f5ebf2630c0c47d
(PR #19). The target public INT8 provider was introduced by 48df2bf (PR #373).
Installed v0.28 AITER build gc77a35 executes
`aiter.moe.aiter_moe`'s TRITON branch, which delegates to
`boltops.fused_moe.triton.fused_moe.fused_experts_impl` with raw channel weights
and the canonical global-to-local expert map. The archived vendor source is
direct evidence for that call; Plugin commits alone do not identify the vendor
fallback implementation. Remote PR descriptions are not independently verified
by this local history analysis.

## Migration ledger

| Capability | Target status / owner | Action |
| --- | --- | --- |
| MiniMax model, CT loading, top-k routing, prepare/finalize | Already Core-owned | Reuse official implementation |
| Target EP8 attention/MoE TP reduction | Core-owned collective; BF16 shape sensitivity measured | Scoped public OOT layer overrides promote communication to FP32 |
| FLASH_ATTN, E5M2 KV, prefix caching, default Graph | Existing target path | Keep original command, model dtype and KV precision |
| MiniMax EP8 geometry admission | Pre-existing uncommitted Plugin work | Preserve; validate together, do not overwrite |
| Complete BoltOps fallback with its SiLU and token-INT8 quantization semantics | Absent from target Plugin fallback | Add scoped Plugin delegation |
| MoE generally | Already supported by target Core | Do not describe this port as adding MoE support |
| FP8/Block-FP8/W4A8, other models/topologies/architectures | Outside this feature | Preserve existing providers |

## Scope and implementation

`moe/int8_experts.py` prepares the provider during construction only for
`minimax_m2`, gfx936, BF16, static EP8 (no DP/PCP/SP/EPLB), linear expert placement,
global/logical256, local32, hidden3072, intermediate1536, top8. Existing INT8
admission still rejects bias, padding, non-neutral activation, asymmetric/static
activations and router-weight-on-input before this selection.

`moe/minimax_int8_boltops.py` checks the audited vendor callable ABI and binds
the callable/module/PID. The observed `torch_compile_guard` hides its original
signature behind `*args/**kwargs`: admit only the actual wrapper code/global
owner and expected closure, then validate the typed dispatcher schema.
Before the first launch, check every input type and require one Tensor result.
The expert count must remain an integer, the activation a string and the
quantization flags booleans. Zero points, activation scales and block shape
must accept the explicit nulls used by dynamic, symmetric channel INT8.
Keep this check scoped to the selected fallback during preparation. Do not
accept arbitrary generic wrappers or bypass the vendor custom op. Bind the
audited options present in either signature explicitly, including `inplace=False`,
`no_combine=False` and `routed_scaling_factor=1.0`, regardless of vendor defaults.
`fused_moe_aiter.py` delegates the whole raw-input call
on a configuration/layout/provider miss or pre-launch ASM rejection, preserving
canonical expert IDs, channel scales and output ownership. A valid supported
native configuration still takes precedence. Native launch failures propagate;
they are not caught and retried with a different implementation.

Other models, non-linear placement and other geometries retain the existing Core
fallback. No global activation, quantizer, device identity or Core module is
rebound. Optional installed BoltOps source/native/config bytes participate in
the existing INT8 content fingerprint and compile factor. An absent provider,
a single-file module or a multi-root namespace is frozen as unavailable, not
an AITER registration failure. Only selecting the fallback requires the frozen
package and a supported ABI. First use and compile checks compare the monitored
file list as well as file contents. This catches newly added helpers, native
libraries and tuning files without scanning the package on each token.
If a compile-time check detects added, removed, changed or unreadable files
for a live fallback, the compile factor retains the ASM digest
and gains a `:boltops-invalid` suffix. The worker rejects subsequent calls and
new bindings to that BoltOps package, even if the files are restored. Other
AITER paths remain available. Restart after installing or replacing BoltOps.

Set `VLLM_HCU_USE_CUSTOM_OPS=0` before worker startup to skip both package
discovery and fallback binding, even if the HF child flag is true. Preserve
explicit AITER, ASM hits and the independent FP32 option; use Core Triton on
an ASM miss. Test with BoltOps absent as well as installed. For same-process
rebuilds, only reuse a namespace package created by the guarded importer
with its original module, process, frozen identity and single search path.

The original command needs no new switch. For an explicit comparison/rollback,
the existing public `--hf-overrides` option can carry
`{"minimax_int8_boltops_fallback":false}`. This keeps AITER, FLASH_ATTN, E5M2,
Graph, prefix cache and the original limits. It controls the vendor fallback
only. The FP32 prefix consistency repair is independently **off by default**.
Use `--moe-backend aiter` and `--hf-overrides '{"minimax_int8_fp32_reduce":true}'`
to enable it. Both `auto` and `triton` keep Core's BF16 reductions. To set
both options, supply them in the same JSON object. Neither setting alone is an
accuracy qualification.

## Validation and evidence boundaries

CPU: `tests/vllm033/test_minimax_boltops_fallback.py` exercises the real expert
constructor/apply, model/topology gates, rollback, complete-call argument
forwarding, ABI failures, vendor failures and identity drift.

Device: `test_minimax_boltops_fallback_hcu.py` compares production delegation
with the direct vendor call and three changed-input Graph waves at M1/8/16/128/
1024, including no-local-expert output and input/map preservation. This validates
integration and replay, not an independent mathematical oracle or distributed
execution. Run only after checking idle cards, with
`HCU_VLLM033_AITER_INT8_LIVE=1`.

Model: run unchanged project `test.sh`, then all HumanEval164 requests with the
same frozen prompts, concurrency8, temperature0, top_p1 and max_tokens16384.
Execute generated code only through the existing isolated official scorer.
Keep all truncations, failures, source identities, launch/exit logs and artifacts.
The common replay driver matches requests/extraction/scoring semantics but is
not a reproduction of historical EvalScope request arrival timing.

Evidence roots on 811: initial attempts in `run/boltops-port-20261211_2120/`,
ABI-adapted candidate in `run/boltops-port-20261211_2150/`. The adapted candidate
passes 202 targeted CPU/packaging cases and all five device cases (15 changed-input
Graph waves). The earlier corrected broad suite passes 334 cases; it predates the
final ABI adaptation. The final wheel's 310 Python files match source and all
RECORD hashes verify. All eight workers prepare 62 target-layer providers each
and finish default FULL_AND_PIECEWISE Graph capture under unchanged `test.sh`.
This does not establish accuracy parity or release acceptance.

Full-candidate HumanEval scores **150/164 (91.46341463%)**, against fresh v0.28
152/164 (92.68292683%) and fresh original v0.33 Core-fallback control 154/164
(93.90243902%). All 164 per-task request JSONs and input-token counts match both
controls, with 32176 total input tokens, zero request/scoring infrastructure
errors and no resampling. This is single-sample Pass@1. The API requests carry
no generation seed (engine seed0); a task configuration seed42 is not an API seed.
Eight truncated/no-final tasks remain failures: 24,56,99,127,129,130,137,161.
The other six failures are 12,75,103,116,134,145. Six of the seven regressions
versus v0.28 are truncated; task75 adds an incorrect `a >= 100` guard. Task12
contains an unmatched closing fence and fails the unchanged official extractor.
Do not repair generated answers or extraction to turn this run into a pass.

The initial post-generation prefix check fails exact text equality. Its helper
asserts before saving the two responses, so their texts are unavailable; this
failed gate is preserved, not relabeled as successful caching. It prevents the
initial 64-request/context checks. Owned server shutdown returns0, the controller
returns1, and isolated scoring then runs separately on the frozen predictions.
A separate unchanged-source functional attempt, `run/boltops-functional-20261211_2255/`,
records every prefix response before comparison and continues the remaining
checks. Its final evidence must be reported separately, not used to erase the
first failure or counted as a second HumanEval run.

That functional-only attempt completes: 64/64 short concurrent requests and a
65535-input+1-output context request pass. The repeat hits1984 prefix tokens,
but its cold output differs from all five identical warm outputs. Therefore
`all_functional_gates_passed=false`, despite collector/server exit code0. It is
not valid to treat hit counters or a successful collector as prefix consistency
acceptance. Both manifests match the full candidate and all eight cards return
to2 MiB each. Single-request maximum length is not full-length64-way validation.
Keep the mismatch for independent cache/attention-vs-MoE isolation; it alone does
not prove KV corruption or attribute the defect to this port. The prepared
single-card FP32-reference isolation probe waits without launching when another
task occupies the cards. No backend or KV-precision substitution is made.

Before/after production manifests match for all 3703 Python files; original
`test.sh`/`acc.sh` hashes match. Core and Adapter are clean. The full-candidate
precision is below baseline and is **not accepted**; do not publish this as a
passed migration. The SiLU-only diagnostic also scores150/164, but is a different
cohort and must not be confused with this complete fallback run.

The audited installed BoltOps whole-call entry, activation and quantization
Python sources match across the two containers. Of 22 files under its Triton MoE
and utility directories, only a benchmark helper and an INT4 accumulation path
differ. The MiniMax Core model file differs only in a Transformers config-class
import/type annotation. This supports reusing official model code, but does not
prove identical Torch/Triton/native execution or identify the cause of the score
change. Complete BoltOps delegation has not reproduced the old model score.
Earlier independent FP32-reference probes retained elementwise tolerance
failures for both original Core and BoltOps; do not replace those with this
same-vendor integration comparison or infer that closer kernel results restore
model accuracy. No full-model throughput improvement is claimed.

## Prefix consistency repair, 2026-12-14

Evidence on the separately authorized `40708` machine (`m09r3n08`) is preserved
under `run/prefix-fix-20261214_153131/`. The original full-model Graph diagnosis
records three reset/cold/warm pairs. Every warm call reuses 1984 tokens of a
2001-token prompt, but cold emits `1. 2. 3.` while warm emits a different answer.
The reused K/V bytes match exactly in all layers. Layer0 Q/K/V and attention
output match exactly; this does not support a cache-corruption diagnosis.

A diagnostic checkpoint containing the unchanged original first two layers,
embeddings and output weights isolates the first divergence. All eight ranks'
local layer0 attention-output GEMM partials match exactly. The subsequent BF16
TP all-reduce differs at 31485/52224 compared tail elements (max absolute 0.25)
between 2001-token and 17-token calls. Replaying those frozen partials in FP32
matches bitwise across both shapes and matches an independent FP32 sum, including
after conversion back to BF16. Receipts: `baseline/trace-analysis.json`,
`detail-eager/detail-analysis.json`, and `detail-eager/details/reduction-rank*.pt`.
The reduced checkpoint is diagnostic only, not a generation-quality evaluation.

The post-repair measurements below used FP32 reductions, now opt-in. Without
the override, Core retains BF16 reductions and cold/warm outputs may differ.
`minimax_precision.py` uses the public `PluggableLayer.register_oot` mechanism
for `RowParallelLinear` and `MoERunner`. Only qualified MiniMax M2.5 channel-INT8,
BF16, gfx936, static linear TP8/EP8, DP/PP/PCP/DCP1 enables the repair. It rejects
EPLB, DBO, multi-ubatching and speculative decoding. The attention `o_proj`
preserves its local quantized GEMM and sums its partial output in FP32. The MoE
runner promotes the final unreduced routed-expert output around the existing
Core reduction/truncation logic. Both return BF16. Non-target configurations
delegate to their original implementation; shared experts and routed transforms
are excluded from the MoE override. Core and Adapter source are not modified.

Registration participates in the existing INT8 fail-fatal publication transaction
and ownership checks. The new module participates in the frozen source identity
and compilation factor. No cache, attention, Graph, parser, batch limit or
scoring check is disabled. FP32 doubles reduction payload relative to BF16;
there is no throughput claim. The first repair attempt incorrectly excluded
Core's default `ubatch_size=0`; its unchanged drift is preserved in `detail-fixed/`.
The corrected gate accepts 0/1 and excludes sizes greater than1, with dedicated
CPU regression coverage. Post-fix full-model and accuracy receipts must be
reported separately from the historical 150/164 run.

The corrected repair passes 275 CPU cases: 246 focused precision/provider/
fallback/packaging cases plus 29 publication cases. Initial wheel-test attempts
hit Git's container UID ownership check; rerunning with an isolated build HOME
and an exact safe-directory entry passes without changing user Git settings or
weakening any assertions. The wheel payload audit verifies all 322 packaged
Python files against source and all 331 non-RECORD entries against their hashes.

The original 62-layer model then completes default Graph capture on all eight
workers. `full/serve/prefix-pairs.json` records three independent reset/cold/warm
pairs with exact text and token-ID equality, zero cold hits and 1984 warm hits.
The original six-repeat check also has identical texts; 64/64 concurrent short
requests and the 65535-input+1-output boundary pass. The latter takes 9.18 seconds
in this functional check, not a throughput benchmark. Receipt:
`full/serve/functional-checks.json`, `all_functional_gates_passed=true`.
The original `test.sh`/`acc.sh` bytes, attention/MoE backends, E5M2 KV, prefix cache,
Graph and limits are retained. `VLLM_SERVER_DEV_MODE=1` exposes the reset API
only; no tracing hooks or worker extension are used in this acceptance run.
The full post-repair HumanEval cohort completes and scores **148/164
(90.24390244%)**, versus the previous complete-fallback150/164 (91.46341463%)
and v0.28 baseline152/164 (92.68292683%). All164 per-task request contracts match
the previous candidate exactly, with32176 prompt tokens,431834 completion tokens,
zero request/scorer infrastructure errors, unchanged extraction and no resampling.
Fourteen truncated/no-final tasks remain failures:41,47,77,91,116,122,124,125,129,
132,134,137,141,145. Tasks99 and163 fail their tests without truncation.
The repair improves8 previously failing tasks but regresses10 previously passing
tasks, net minus2. Receipts: `full/accuracy-summary.json`,
`full/serve/generation-summary.json` and `comparison-to-previous.json`.
Functional consistency is repaired, but this is **not accuracy/release acceptance**;
do not push the repaired candidate as an accepted migration. The owned service
shuts down cleanly and all eight devices return to2 MiB. This single-sample
observation is not a statistical claim about general model quality. No answers,
timeouts or output limits were altered to improve the score.
