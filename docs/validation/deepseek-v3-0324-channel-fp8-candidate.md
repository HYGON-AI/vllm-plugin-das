# DeepSeek-V3-0324 channel-FP8 migration qualification

The source combination is qualified on the recorded nmz10/gfx938 runtime only.
It is not a rebuilt-native or fully installed three-wheel release claim.
The original TP8 command requests
`slimquant_marlin`, FLASHMLA, AITER, `fp8_e4m3` KV, prefix caching and MTP3,
including `quantization=slimquant_marlin` in the draft config. Retain these
settings and default Graph execution through final validation.

## Required Core capability

Use OpenDAS Core with `validate_model_weight_update` wired into `reload_weights`
before any parameter mutation (validated baseline `3e7a4fe`). Upstream `4ba787ec`
alone lacks this capability and is rejected at expert construction. Use checkpoint
reload for repacking; kernel-format updates are rejected before copying weights.

## Official-first ownership

The observed checkpoint declares a compressed-tensors `compression_config`:
float-quantized channel-FP8 weights, dynamic token-FP8 activations and an ignored
`lm_head`. Core0.33 already parses this field and owns these CT schemes, the
DeepSeekV3 model, checkpoint loading, MTP, scheduling and KV allocation.
Do not decode these weights as packed INT4 merely because of the legacy name.

The old Plugin's `SlimQuantMarlinFacade` and
`SlimQuantCompressedTensorsMarlinConfig` registered the legacy explicit CLI
name. The production0.33 extension lacked that name. The compatibility class
inherits Core's CT parser, adding an explicit quantization override. It does not
replace `compressed-tensors` or make the official ROCm AITER device gate pass.

The next original-contract run reached Core's FP8 MoE oracle and failed its HCU
device admission. A scoped expert leaf now handles only genuine gfx938 HCU,
TP8/PP1/DP1/PCP1, BF16 gated SiLU, H7168/local-I256/E256/top8 without EP, EPLB,
LoRA, bias, transforms, online quantization or custom SwiGLU. Target and MTP
expert construction go through this same quantization entry; ordinary Linear,
checkpoint loaders, models, routers and TP reductions remain Core-owned.
The public AITER query selects its real tuning configuration. No solution ID is
invented, no global capability predicate changes and no alternate backend is used.

Genuine gfx938 admission is checked before claiming quantization dispatch as
well as before weight processing; non-HCU/other devices retain official CT.

At this geometry the inspected vendor ASM shuffle calls fixed stage1/stage2 B8
packing. Its SOL_ID and M tile do not affect packing, while PADDED_K does.
The shared layout key admits that exact geometry and known configuration keys;
other geometries retain their existing known-ASM SOL_ID/M-tile behavior while
unknown keys remain conservative.

The existing SlimQuant publication transaction preflights every name before
publication, rejects foreign owners, refuses partial-publication recovery and
checks registry health. Existing W4A8/W8A8 formats retain their own config classes.

## Evidence and remaining gates

On2026-12-10, the original command on nmz10/gfx938 failed during ModelConfig
validation because checkpoint `compressed-tensors` did not match the requested
`slimquant_marlin`. This failure preceded model construction and weight loading.
Three-source import preflight succeeded with the installed DTK0.33 native
libraries; that is import compatibility only, not numerical or ABI qualification.

Project evidence is under `run/migration-20261210_200218/` in the dedicated
`vllm033-DeepSeek-V3-0324-Channel-FP8-w8a8` project. Retain the original failure
and RED CPU regressions alongside reruns. Frozen candidate CPU results:124 passed,
10 existing hardware cases skipped (not claimed as CPU passes). Final native leaf:
12 passed, zero skips (26.75s), on physical GPU7/gfx938. Nine independent FP32 QDQ
reference cases cover1/4/16/64/128/256/512/1024/8192 tokens; three Graph cases
at4/64/256 each change hidden states and routing for three replay waves. They
use one packed weight owner across the tuning configurations, fixed numerical
rtol/atol0.02 and relative-L2<0.02, and exact eager-versus-replay comparison.
These standalone leaf results do not qualify Core's full modular MoE execution.

CPU coverage includes unknown ASM packing keys with unchanged solution IDs,
real Core retained-storage checkpoint reload and startup-only kill policy drift.
Once prepared, a changed kill policy latches failure even if later restored;
restart instead of reinterpreting a previously prepared/captured provider.
The earlier scoped service was intentionally interrupted during progressing
checkpoint loading to freeze the candidate and prepare isolated scoring. The
final original-contract rerun is separate; no interrupted run counts as success.

The first original-contract service and the final frozen candidate both completed
full HumanEval164 with154/164, pass@1=0.9390243902439024,164 stop finishes and no
request errors or truncation. The final run includes the shared-ASM compatibility
and early-device-dispatch review fixes. The installed0.28 baseline completed
152/164, pass@1=0.926829268292683. The observed difference is+1.2195 percentage
points. All164 input messages and input-token counts match; the input-only
fingerprint is `fcbe594283be9537bea9743fd95fc807a7553f4f4a3a6187ebf15a96916ac9ef`.
The audit excludes generated assistant messages, which must never be included in
a dataset/input fingerprint. Do not use earlier response-inclusive fingerprints
to infer different input datasets.

Both runtimes use EvalScope1.15.1,164 tasks, one sample/task, seed42, temperature0,
top_p1, max_tokens30000 and batch8. Extraction is unchanged. Official scorer
execution retains its4-second limit in restricted per-task containers without
network, credentials or GPUs. All predictions, reviews and reports are retained.
The baseline is the installed old0.28 runtime, not the static old-source refs.
These single runs do not establish statistical equivalence or zero per-task
regressions; the final task comparison is recorded beside the audit.

After feature commit `bf4902a`, the unchanged live source completed another full
164-task integration run:153/164,pass@1=0.9329268292682927 (93.29%),164 stop
finishes and no request errors or truncation. This final rerun is+0.609756
percentage points above the installed baseline. All8020 recorded Python files
remained unchanged through the commit; input messages/token counts still match.
Do not discard the lower rerun, claim greedy bitwise determinism or replace it
with the earlier154/164. No statistical-equivalence claim is established.

The final original command retains FLASHMLA, E4M3 KV, FULL_AND_PIECEWISE Graph,
prefix caching and MTP3. Two64-client shared-prefix waves completed128/128 strict
changed-suffix checks with prefix-hit deltas, actual speculative draft/accepted
tokens and no request failures. These roughly2k-token probes do not qualify the
163840-token boundary or every64-sequence long-context workload.

Plugin wheel SHA256:
`5d675285307b1272a35bb11e6db1972cfe2f26a7ccfeb2adae6ba0a24931af64`.
The wheel was built from an isolated immutable snapshot, installed to a private
target, checked against every Python payload hash and passed124 CPU contracts
with10 existing skips. Core/Adapter remain source overlays with recorded
installed native binaries; a fully installed-stack model run remains unqualified.
Evidence for the final source is under
`run/migration-20261210_200218/final-v5-20261210_211808/`.

## PR #657 review fixes (2026-12-14)

The follow-up to `74625a9c` addresses the two P2 findings and the P3 numerical
coverage finding. No additional P1 defect was established in this review.

- Move the gfx938-only native suite to
  `tests/vllm033/gfx938/test_deepseek_v3_channel_fp8_hcu.py`. The real CI selector
  now includes it in `device-gfx938`, not `device`/gfx936 or `portable`. A stdlib
  regression checks both device selections; the genuine-device assertion and
  strict no-skip hardware gate remain unchanged.
- Reject absent or null weight/input-activation schemes with the existing
  actionable channel-FP8 configuration error, before constructing the provider.
  W8A16 remains unsupported by this scoped leaf; it no longer raises an incidental
  `AttributeError` or `KeyError`. Regressions cover both fields and a real
  weight-only checkpoint parsed through Core's compressed-tensors configuration.
- Use deterministic positive FP32 scales varying across both experts and output
  channels for both projections. Frozen pre-pack scale copies must match both
  the original and prepared tensors exactly. Four negative controls deliberately
  broadcast an expert or channel scale for either projection and must fail the
  unchanged numerical gate.

The first nonuniform-scale run exposed two out-of-tolerance elements among
7,340,032 outputs at 1024 tokens. Keep that failing log. The old FP32 reference
dequantized inputs before GEMM; ASM instead consumes FP8 codes and separate
scales. The independent Torch reference now performs FP32 code-domain GEMMs,
then applies token/channel scales at the GEMM boundary. A probe using the same
seeded inputs records two mismatches with the old order and zero with the
code-domain reference. This is a reference-arithmetic correction, not a change
to the production kernel, backend, dtype, scale values or error thresholds.
Broadcast negative controls preserve RNG state, retaining the original seeded
native/Graph cases. Pointwise rtol/atol remain 0.02 and relative L2 remains below
0.02; Graph replay still requires exact equality with eager output.

Follow-up validation:

- CPU scoped dispatch, official parsing, retained-storage reload, shared FP8 API
  and SlimQuant lifecycle regressions: **123 passed, 10 HCU cases deselected**.
- CI device classification, mixed-tier selection and release selection:
  **28 passed**. The actual `--list` outputs are retained separately.
- nmz10 gfx938 physical GPU7, strict `-m hcu --strict-markers` native suite:
  **16 passed, zero skips**, covering four broadcast negative controls, nine
  token sizes from 1 to 8192, and three changed-input/routing Graph cases.
  Only GPU7 was exposed; the other workload on GPU0 was not stopped or reused.

Evidence is under the dedicated project's
`run/pr657-review-fixes-20261214/`, including the initial failures and the
reference-order probe. This follow-up does not rerun the TP8 model, HumanEval,
maximum-context boundary or fully installed-stack CI. The historical final
153/164 score and all earlier qualification boundaries remain unchanged.
