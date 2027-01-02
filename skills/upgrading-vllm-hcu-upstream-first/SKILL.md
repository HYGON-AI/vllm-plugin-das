---
name: upgrading-vllm-hcu-upstream-first
description: Upgrade or rebase the HCU vLLM plugin against an explicit official vLLM target, identify carried patches and API drift, and prepare source-bound validation and review evidence. Also use for HCU model adaptation on vLLM 0.36 and for model-weight preload or IPC migration. Ordinary model serving is out of scope.
---

# Upgrade the HCU plugin upstream first

Read the Core release and reviewed upstream commit from
`adapter_extension/src/hcu_vllm_das/version.py` using the CI helper
`.github/scripts/hcu_ci/vllm_target.py`. Keep release selection, candidate wheel
identity and upstream checkout aligned with this target. Check the test map
against the declared release. Never derive a trusted checkout from PR code,
the Plugin build suffix, a moving tag or an unrelated image. Upgrade the
reviewed metadata and test inventory together.

## Verify shared paths before reporting model coverage

Gate optional transforms at the shared execution point. With
`VLLM_HCU_USE_CUSTOM_OPS=0`, check the actual fallback inputs and outputs for
both prefill and decode, including a previously selected graph scope. A G12
reader must receive the original head count and untrimmed indices on rollback.
Keep mandatory dtype conversions, validation and cleanup active.

Run the Qwen4 Core HiSparse handle cases in the shared QSA device suite on both
gfx936 and gfx938. Read the KV dtype from Adapter's architecture map and check
the actual FlashAttention call, including the padded head count and index width.
Change the input after capture and verify both a page miss and a hit. Keep
tests specific to E5M2 storage in their own suite.

Before reserving cards, match the run inventory against `config.json`,
quantization metadata and the weight index. Verify shard provenance across
directory aliases and compare hashes if uncertain. Count each checkpoint once.
Different weight formats need separate evidence. Check coverage by frontend,
parallel layout, sampling, device capability and feature path. A host, card,
wheel or branch change alone never warrants repeating a valid result.
Run only missing cases, failures and the smallest affected regression.

Keep one change set per repository on the requested base. Publish clean launch
commands, original failures and reruns with their own revisions. Update this
skill and the review checklist when an upgrade exposes a shared contract.

Before launching a service on each host and container, resolve both requested
remote commits and check that the relevant fixes are present. Check the CLI
interpreter and actual import paths in the service environment, including
inherited search paths. Compare the contents and file lists of both wheels
and their installed modules against clean archives of the selected commits.
Keep full revisions, wheel SHA256 values, Core and test revisions with each run.
If any check fails or evidence is missing, stop that launch, correct the
environment and repeat the checks. Apply the same rule to Rust, master-off,
shutdown and distributed tests. Recheck remote heads before publishing.
Label pinned controls, temporary candidates and final wheels separately. Attribute
each result to the artifact tested. Report single-layer numerics, full-model
generation and EvalScope HumanEval accuracy separately.
Use Adapter's `tools/vllm_runtime_versions.py` in the actual serving environment
when available. An isolated Python invocation can hide a stale import path.
Retest only the affected cases after correcting a mismatched installation.

For calibrated sparse KV, verify that the checkpoint really contains a K/V
scale pair per calibrated layer. Keep the original Core key mapper and use
the same scales for writes and reads. Test non-unit scales across a page
boundary and graph replay with changed inputs. Check explicit vision exclusions
against class-wide linear quantization. For MTP, inspect the draft layer keys
accepted by Core, including any separate draft checkpoint. Shared embeddings
and an LM head alone do not establish draft coverage. Check actual accepted
tokens and compare cache formats with identical prompts and sampling budgets.

* Reuse the FP8 reader for ordinary QSA and Core HiSparse. Preserve Core's full
  logical indices for residency and mapping. Exercise physical decode, staged
  prefill and mixed batches. Verify 8-to-12 padding on eligible G12 calls and
  the bounded index width at the actual reader. Never infer a replay bound
  from the current indexer length. Check unchanged rows and per-layer scales.
* Check the effective DSpark MoE request on both quantization paths. Inherit
  only an absent override. Exercise explicit auto and conflicting target and
  draft choices. Preserve the target configuration.
* Keep the native Rust service and diagnostic Worker runs separate. Record
  requested graph mode, any Worker downgrade, dispatch counts during evaluation
  and shutdown. If Core disables piecewise capture, first verify the model's
  eager breaks. Test the official VLLM_USE_BREAKABLE_CUDAGRAPH switch in a
  separate run. Record the change in automatic context length as well as
  accuracy. Never apply a single-model experiment as a global default.
  Compare Core's common breakable set with the active platform set and the
  final Plugin policy. For packed NoPE Kpool, reuse the common set only when
  the local reader and graph mode qualify. Preserve explicit compilation,
  opt-out, eager, native indexer and disaggregated paths. Verify the resolved
  config without the environment override, then inspect actual dispatches.

## Preserve multimodal serving by default

Check the checkpoint, processor and Core for supported modalities. Keep the
upstream multimodal entry point in examples, CI and full-model runs across
TP, DP and EP combinations. Do not add `--language-model-only` or set all
media limits to zero to fit memory or bypass a startup failure. Reserve
text-only overrides for an explicit user request, a control or a diagnostic.
Document the reason and the limitation separately.
On the same default graph service, send text and actual supported media
requests separately. For image inputs check that the answer matches the
image. Record commands and results by modality in the PR. Mark blocked or
untested cases explicitly. Text accuracy alone cannot validate media inputs.

## Check shared attention boundaries before adding a model workaround

Trace variable-length prefill from the registered op to the installed kernel.
Device reads such as `.tolist()`, `.item()` or a CPU copy need review when
they depend on current request lengths. Check whether Core already computes
metadata outside capture or protects the in-place op. Reuse its split point
when available. Never wrap a fresh-output helper, disable graphs globally or
change a shared FLA primitive just to handle one model.
For breakable graphs, test the effective entry point in
`tests/vllm036/test_breakable_attention_cpu.py`. Extend the table when
introducing a new dynamic prefill path. Verify PIECEWISE records the
callback and FULL decode stays captured. Replay with different sequence
lengths on HCU and verify results change. Check real prefill and decode
dispatch separately before claiming end-to-end coverage.

## Hybrid sparse attention backports

Prefer Core's FULL_AND_PIECEWISE default with no forced compilation flags.
For Bailing V3 follow upstream #75175 for breakable capture. Preserve explicit
opt-outs and exercise both full decode and piecewise prefill on real requests.
Use FULL_DECODE_ONLY only as a separate diagnostic or documented fallback.
Check the resolved mode and per-worker dispatch before declaring success.

For hybrid indexers, register the in-place break before choosing a kernel
from dummy batch metadata. A decode-shaped PIECEWISE capture may replay a
prefill in the same padded bucket. Verify two consecutive distinct prompts
in that bucket and changing live metadata, then verify FULL decode separately.
Do not infer replay correctness from capture success or a single response.

Inspect the installed Core and the checkpoint's actual schedule, tensor index
and quantization groups first. For Ling 3.3 use upstream #77379 as the CSA
reference. Keep Core's existing Bailing V3 KDA, MoE and multimodal paths.
Use Core's sparse MLA provider and per-model index storage. Do not substitute
QSA scoring for Ling's learned pooling. Check incomplete tails, equal scores,
padding, strided rotary positions and split projection pairs. Include negative
spatial positions and strided 3-D Q/K head slices for Bailing M-RoPE. Compare
both adjacent and NeoX layouts to Core's signed native rotation. Flattening
to fit a generic 2-D kernel alone cannot preserve spatial semantics. Exercise the
portable tests and the HCU selector on both device tiers. Use device-side
visible lengths for captured selection. Replay short and long rows in the
same graph across the dense boundary and test million-token capacity.
Never sort the full capacity for a short request.

For Ling-3.3-flash-Channel-INT4-w4a8 on one eight-card node, start with
TP8 + EP, local AITER MoE, FLASHMLA_SPARSE and multimodal input enabled.
Use the default compilation mode first. Keep the Ling tool and reasoning
parsers active. Check two different prompts in one padded bucket, image
requests and HumanEval 32. Inspect the worker logs through shutdown for
VM faults. Repeat with FULL_DECODE_ONLY only to isolate a failure, keeping
the checkpoint, parallelism, quantization and request order unchanged.

Resolve packed CT members with Core rules before grouping adjacent compatible
projections. Preserve explicit packed overrides, ignored members, channel
scales, TP shard order and replicated projections. Test the real loader,
including partial reloads. Leave homogeneous modules with Core. Disable via
`VLLM_HCU_USE_CUSTOM_OPS=0` and retire the backport once Core provides it.

Verify the target independently before enabling a separate DSpark draft.
Keep `ling3` reasoning and tools. Confirm the actual language-layer backend,
graph dispatch, long sparse requests, and HumanEval for the installed model.
Do not infer W4A8 support from an FP8 recipe or from a passing config probe.

## Check projection storage before reusing a quantized recipe

Compare the actual weight and scale keys, shapes and dtypes in every target
and draft shard. The same channel-FP8 configuration can store grouped output
projections and vocabulary heads in BF16 or FP8. Check the consumer's layout
before applying a linear scheme. For dense consumers, pair FP8 rows with their
own scales before Core renames the weights. Test both shard orders, incomplete
pairs and unchanged dense weights. Keep conversion out of graph replay.
For live updates, test both single-tensor callbacks and packed chunks on
the target and draft. Keep pending pairs local to the selected model and
update. Retain independent copies when receive buffers can be reused.
Validate after the last receive, then clear state on success or abort.
An incomplete offline iterator must still fail immediately.
For paired inputs, exercise Core's first target update with use_load_plan
both enabled and disabled. Verify that both tensors use the full-tensor
fallback, unrelated BF16 weights keep their direct destinations, and the
same plan survives abort and retry. Check both metadata orders and avoid
modifying the Core planner or silently discarding its manifest checks.
Validate the exact checkpoint with the default graph and a separate draft
acceptance window. A result for another checkpoint revision does not qualify it.

## Avoid redundant setup

Check upstream defaults, installed packages and existing CI steps first.
Explain the gap before adding a flag, download, build, install or check.
Reuse verified results for the same environment and artifacts. Recheck after
either changes. Install only missing packages from a trusted source at the
target version and verify the import. Diagnose version mismatches and shadowed
imports before changing the environment.

## Reuse shared operators across models

Before adding a vendor kernel, check the pinned Core interface and the public
Adapter and Plugin APIs. Identify other callers with the same tensor contract.
Keep model semantics in the model. Share discovery, configuration and dispatch.
The selector and runtime must use the same capability check for each vendor
ABI and actual per-rank dimensions. For attention, check Q and KV dtypes,
layouts and index format. Never select by model or checkpoint name or bind TP
to a device family. Preserve real hardware, alignment and topology constraints,
explicit Core choices, defaults and the master switch. Test another eligible
TP and an ineligible shape or format at the same TP.

For example, a caller with gathered FP8 keys can use
`hcu_adapter.bridges.vllm_prefill_mqa.fp8_mqa_logits` with Core's five arguments.
Use the Adapter deployment setting `ops.vllm_prefill_mqa_logits` for provider
selection. Keep paged cache handling separate. Test a standalone caller,
existing consumers, unsupported layouts, a missing package, disabled controls
and changed inputs on graph replay. Report actual dispatch, numerical
agreement and timing separately from model-level qualification.

### Mandatory TP AllReduce checks

Use Core's TP group and fallback chain. A TP size, model name or
`--moe-backend aiter` alone must never activate process-wide AITER.
Only consider ordinary AllReduce on the local multi-rank TP group.
Check IPC topology, dtype, layout and the installed provider's eligibility.
Keep EP, ETP, inter-node communication, other collectives and fused
reductions independent.

Today `HCU_AITER_AR=1` selects the dedicated comparison. Once selected,
ordinary dispatch defaults to 8 MiB. Omit `AITER_AR_MAX_SIZE_MB` from
normal service commands. Preserve explicit limits and provider buffers.
`VLLM_HCU_USE_CUSTOM_OPS=0` wins over explicit selection. Honor operator
and upstream vetoes, `--disable-custom-all-reduce` and batch invariance.
Before changing defaults check dispatch at 8 MiB and 16 bytes on either
side, actual calls and fallback, changed-input graph replay and model G5
against eager. Initialization alone cannot establish actual dispatch.

### Mandatory dense MLA verification

For compatible dense MLA models and devices, run the installed FlashMLA first
with `--attention-backend FLASHMLA`. Include DeepSeek R1 TP, EP, DCP2 and
MTP3. Check page size, KV layout, sharding, LSE and multi-token decode.
Use BF16 computation and default BF16 KV for the current dense DCP2 path.
Run `TRITON_MLA` as a separate native control. Record any unsupported
combination and its reproducer. Preserve Core auto selection, explicit
requests and the master switch. Never force a backend by model name.

Verify the target and enabled draft in the same worker's layer inventory.
Check real requests and graph dispatch. An import, a `FLASH_ATTN` prefill
message or a successful Triton run cannot qualify FlashMLA decode.
Test sparse MLA separately with `--attention-backend FLASHMLA_SPARSE`
on compatible models and keep its cache contract separate.

Prefer `--max-model-len -1` for serving. Record the resolved limit, KV
capacity and a boundary request. When auto sizing is unsupported, find
the largest stable length for the actual checkpoint, devices and layout.
Start with Core defaults, raise `--max-num-seqs` and
`--max-num-batched-tokens` independently and validate the pair under
concurrent long requests with default graphs. Record headroom, preemption
and latency. Separate small diagnostic budgets from deployment commands.

Exercise both target and draft constructors with automatic and explicit
sparse selection. Check the selected metadata builder and the effective KV
type after Core applies layer skips. For shared attention, replay both
orientations of mixed packed and unquantized banks with changed page tables.
Resolve each reader from the owner of its cache.

For reasoning usage, compare every cumulative streaming prefix with the
complete response. Include a prompt-opened span, a repeated opener, nested
spans and a later generated span. Counts must never decrease. Keep native
prompt-aware accounting when available. For models whose template opens
reasoning, verify the rendered token IDs using the native tokenizer, including
any token suffix. Compare usage with the first generated closing marker for
a single open span. Check the disabled mode separately. Report structured
reasoning presence and server token accounting independently. Retain failed
usage evidence even when all generated answers pass.

### Mandatory AITER MoE dispatch rule

For ordinary TP, `--moe-backend aiter` selects the installed AITER package.
The first `aiter.moe.get_aiter_moe_config` query must omit `spec_sol_type`
or pass `None`. Use the resolved Core config for each target and draft,
device, local shard, quantization, activation and token count. Reject
model-name routing and forced internal solutions on ordinary paths.
Preserve Core defaults, explicit alternative backends and the master switch.

The local DTK 26.10 AITER build `g56e760` tries channel W8A8 and FP8 in
`ASM → MOE_C → Triton` order and W4A8 in `MOE_C → Triton` order. Recheck the
installed implementation on every upgrade. Never encode this order in callers.
Check capture sizes and layout compatibility before packing and at dynamic
sizes. Never retry a failed launch with reinterpreted weights. Document any
ABI-specific exception, its failing counterexample and its removal condition.
Distinguish Triton selected and executed by AITER from a Core Triton fallback.

#### Compressed-tensors experts

Treat `--moe-backend aiter` as a public backend choice for channel W4A8,
INT8 W8A8 and channel FP8. Apply the same checks whenever a layer delegates
to the CT base method, including through a subclass. Preserve custom methods.
Select by the Core request, effective projection schemes, stage-local topology
and installed provider plans. Never filter by model name or config class.
Keep a single prepared layout per layer. Check each precision separately.
Do not count an ASM miss, a Triton fallback, a plan query, or a graph
capture without successful execution as a local AITER kernel result.
Run FP8 weights on gfx938 only in the current hardware pool.

Resolve each logical expert and projection, including remote EP experts,
through the concrete config's `get_scheme_dict`. Apply the same MTP name
mapping to targets and `ignore`. Test `mtp.layers.40` mapped to `mtp.layers.0`.
An ignored projection is unquantized. Only a missing rule permits fallback.
Keep the source config intact and avoid a second CT wrapper.
Compare runtime and checkpoint shard names at the same expert index before
falling back to stacked targets. Check nonzero indices, regex aliases and
the dtypes registered by Core. For text towers, a class-only regex has
the same priority as a literal class name. Use Core's path matcher to
distinguish a runtime target or complete shard set from a class match.
Include packed suffixes containing parent paths. A class match for one
spelling must not conflict with an explicit rule for the other spelling.

Numbered rules and explicit class targets take precedence over stacked
aliases. A `RoutedExperts` fallback inferred from `Linear` comes last.
Track its origin even if both classes share a scheme object. Check a direct
`gate_up_proj` or `w13` rule first. For a split match inspect gate, up and
down (`w1`, `w3`, `w2`) separately. Core's fused lookup returns the first
component. Reject missing shards, mixed widths such as 8/4/8 and partial
ignores before registering weights. Reuse a fused lookup only within one
layer, including a miss. Still check both shards and all numbered overrides.
When custom ops are off, delegate before scanning experts. Disabling just
FP8 must leave packed W4A8 dispatch available. Run
`python -m pytest -q tests/vllm036/test_ct_aiter_fp8.py tests/vllm036/test_qwen4_ct_w4a8.py`.

#### Packed channel W4A8

For SlimQuant, the installed fused API selects a plan inside each call.
Keep the original prepared weights, scale units and expert mapping. A tuning
row can exist even though the installed binary rejects its GEMM1 prefill
mode before launch. Share the CT row-splitting path only for this synchronous
rejection on prepared MOE_C Marlin weights outside capture. Remember rejected
row counts per prepared pair and reset them on IPC restore. Never retry a
launch fault, GEMM2 error or new failure during capture. Compare a long
prefill and changed-input graph replay with smaller native batches. Remove
the compatibility path once supported AITER releases guarantee executable
plans. Do not hardcode a model, mode number or serving batch limit.

Resolve Core targets and ignores for every projection before considering
aliases or selecting a backend. Keep `auto`, explicit `deep_gemm`, DP+EP and
offload on their existing paths. For eligible resident BF16 TP and TP+EP on
the Adapter's `AITER_MOE_ARCHES`, route `--moe-backend aiter` through
`channel_moe_method` and `supports_packed_tp` before expanding INT4 to INT8.
`VLLM_HCU_USE_CUSTOM_OPS=0` disables this optimization. No extra opt-in is
needed. Reuse `shared_plan` with the installed `aiter.moe.get_aiter_moe_config`
and the rank-local width. Query without forcing a solution. Validate capture
sizes before packing. MOE_C needs shuffling and a one-time scale conversion.
Local Triton uses signed raw INT4 and the original channel scales.
Reject missing or incompatible plans on the selected
path. Never reinterpret shuffled weights as the original checkpoint.

For the upstream INT8 expansion path, validate both CT K dimensions after
TP sharding. A signed INT32 stores eight INT4 codes. Keep this storage rule
separate from the packed backend's 512 by 256 tile requirement. Include
local widths 128 and 64 in loader tests and rerun the original service
without a MoE override. Record explicit AITER results separately.
Use a paired Adapter exposing `RawCTParameters` for the smaller widths.
The legacy loader retains its stricter shape checks.

```bash
python -m pytest -q tests/vllm036/test_channel_w4a8.py tests/vllm036/test_ct_aiter_tp.py
```

On one idle HCU with the paired packages installed, run
`HCU_VLLM036_AITER_INT8_LIVE=1 python -m pytest -q tests/vllm036/test_aiter_ct_w4a8_tp_hcu.py`.
The flag is test-only. This exercises synthetic TP2, TP4, TP8 and TP8+EP rank 1
on a single HCU. Include a partial prefill and the scheduler maximum. A
positive config lookup alone cannot confirm the installed MOE_C binary
accepts a GEMM mode. Only retry its explicit synchronous GEMM1 prefill
mode rejection outside capture, on smaller token slices with the same
weights, routing and scales. Propagate all other errors. Verify against
independent CT output. On eight idle, identical AITER-capable devices, use
`python -I tools/run_v036_ci.py --tier ct-w4a8-ep8 --junit ct-w4a8-ep8.xml`.
Check the eight rank reports, two changed-input graph replays, local CT
references and the sums after all-reduce. Keep the 3% relative RMS error
limit for each rank and the sum. For independent synthetic experts, scale
only the local reference RMS floor by the positive ratio of local to global
router weight L2 norms. Keep the full-output floor at 0.001.
This test uses the ordinary AITER
expert implementation. Qualify MegaMoE and long prefill separately.
For per-rank diagnostics with the installed packages, run
`HCU_VLLM036_AITER_INT8_LIVE=1 torchrun --standalone --nproc-per-node=8 tests/vllm036/test_aiter_ct_w4a8_tp_hcu.py ep8-dist`.
For Ling W4A8 use `-tp 8 --enable-expert-parallel --moe-backend aiter`.
For uniform TP+EP, query local expert count and full intermediate width,
validate Core's linear map and pass global IDs with that map to local AITER.
Keep Core's single reduction. For channel INT8, check dtype, layout, local
weight sizes, ranks, uniform ownership, maps and reduction semantics. Use the
local AITER lookup with actual M, local E, widths and top-k. Keep model names,
sample widths, routing labels, measured EP degrees and clamp values in tests.
A compatible new checkpoint must work without editing a dispatch table.
For packed W4A8 and channel FP8 resolve the optional SwiGLU limit from Core
once before weight preparation. Share the resolver across providers. Verify
the installed ABI and pass the limit through to execution. Test an absent
limit and two distinct finite limits with the same weights and inputs.
Use Core's checkpoint mapper for storage variants. Gate conversion on
declared packing, dtype and scale semantics. Check decoded values and
unrelated tensors before enabling the same format in another model.
Use Core's resolved activation config (quantization override first). Preserve
the limit, including zero. Only select a clamp-capable raw plan for clamped
SiLU. Fail before launch if unavailable. Never substitute unclamped output.
On ordinary EP use the local automatic plan first. Keep any borrowed tuning
entry or known numerical exclusion isolated, documented and regression-tested.
Do not extend one to a new shape without device evidence. Validate an unseen
shard with and without a limit, remote expert IDs and changed-route replay.
Test SiLU and clamped SwiGLU layers. Report
single-rank, collective and actual service results separately.
Check Core slicing, the layout-specific scale, actual config, shuffle count
and kernel calls, and changed-input graph replay. Keep explicit restrictions
only for a documented ABI such as clamp semantics, IPC raw weights or tiled
EP ownership. Do not force a solution for ordinary CT TP.

For INT8, exercise public CT generation and reload with
`HCU_VLLM036_AITER_INT8_LIVE=1 python -m pytest -q tests/vllm036/test_aiter_int8_ct_graph_hcu.py`.
#### Channel FP8

Within each PP stage, check only the weights owned by that stage. Derive
local expert counts and widths from Core. For TP plus EP, routed TP is one
and each rank owns whole experts. Check equal linear partitions and enough
local experts for top-k. Respect the master switch and Core fallback.

For gated SiLU, accept an absent limit on both the layer and MoE config or
the same finite positive limit on both. Carry it through plan lookup, packing
and execution. Test positive and negative saturation against independent
FP32 QDQ with the kernel's BF16 rounding order. Cap the gate only above
the limit and clamp the up projection on both sides before multiplication.
Compare eager and graph replay with changed inputs and mixed, local-only,
remote-only and padded INT64 routes.
Verify target and MTP selection, FULL and PIECEWISE dispatch counts and
draft acceptance on the same requests. Keep simulated ranks and cross-host
PP results separate.

For channel FP8 on gfx938, use
`python -m pytest -q tests/vllm036/gfx938/test_deepseek_v3_channel_fp8_hcu.py`.
Record the returned solution and the actual graph result separately.
On eight idle gfx938 devices, run
`python -I tools/run_v036_ci.py --tier ct-fp8-ep8 --junit ct-fp8-ep8.xml`
in an isolated environment with the matching Core and Adapter installed.
Require one passing report per rank. Reuse the M=1 packing for 1, 4 and 17
tokens, change route ownership on replay and check every local output before
reducing it. The local expert graph and the separate collective use synthetic
weights. Compare the sum against unsharded FP32 QDQ. Keep the default
single-device suites independent of this allocation.
For dedicated multi-HCU pools, configure `HCU_CI_MULTI_RUNNERS` as described
in `docs/validation/hcu-release-upgrade.md`. Keep these jobs on trusted main
with the same resolved image as the single-card jobs. Require each selected
rank to pass, retain partial XML on failure and reject unexpected passes.
An unconfigured pool or a registration check provides no execution evidence.
Qualify an eight-rank service separately with real weights, TP reduction,
observed backend, live graph dispatch, generation and accuracy. Check the
draft separately when using MTP. Do not infer EP coverage from pure TP.

## HCU naming and runtime decisions

Use HCU in project identifiers, comments, tests, documentation, logs and review
messages. Check consumers before removing a legacy symbol. Preserve external
ABI names when required and record the compatibility constraint for review.

Use capability checks and actual per-rank resources for runtime decisions.
Record the driver and toolkit versions as evidence. Avoid exact version gates
for allocator and cache sizing. Preserve explicit Core options and verify
the master switch, default graph and long prompts on the installed packages.

## MTP checkpoint loading

- Check Core's `is_unused_checkpoint_weight` first. Preserve any upstream
  implementation. If a draft lacks the hook, derive eligibility from its
  existing name mapper and the exact weights shared with the target.
  Keep the default loader and the original order of the retained files.
- For V4 MTP, retain raw `mtp.<index>.*` aliases and compare the surviving
  absolute layer names with Core. Verify actual safetensors headers as well
  as the index. Report selected shard sizes separately from measured I/O
  and time to readiness. A filtered file list alone proves neither speedup
  nor successful generation.
- Exercise the split target and draft configurations used by the V2 loader.
  Identify the draft from its own architecture. Follow the Core mapper
  for layer numbering, including when the constructor receives the target
  configuration. Preserve all files if an explicit draft is unrecognized.
- Read each draft projection's dtype from the safetensors header and resolve
  its quantization group and `ignore` against Core's mapped name. An FP8
  target can have BF16 draft weights. Keep ignored BF16 projections unquantized.
  Test a real FP8 projection with its required scale removed and require
  loading to fail. Update the mapping and its tests together when Core changes.
- Compare retained names with the unfiltered draft loader on mixed shards,
  aliases, scale-only files, and shared heads and embeddings. Disable the
  optimization with the master switch and preserve Core's fallback when
  no shard qualifies. Recheck these contracts when upgrading the mapper.
- Record files selected, tensor names and shapes, weight iteration time,
  model startup and request accuracy separately. A shard count alone
  cannot measure I/O or end-to-end speedup.

## Packed DSA checkpoints and MTP

- Check the target and draft separately. Compare the safetensors names, dtypes
  and physical order against the CT groups and the actual Core layer prefixes.
  A packed target can carry either INT8 or packed INT4 draft experts.
- For a packed DeepGEMM target with genuine INT8 experts in the draft, use
  `--speculative-config '{"method":"mtp","num_speculative_tokens":3,"moe_backend":"auto"}'`.
  Keep the official INT8 oracle first. Test TP, PCP with DeepEP HT, and DP
  with DeepEP LL independently. Check the selected kernel on the draft.
  Reconcile deferred reduction only after the combine implementation reports
  a reduced result with no remaining TP shards. Preserve explicit backends.
- Test the masked INT8 fallback with
  `python -m pytest -q tests/vllm036/test_ct_int8_ll_hcu.py` on an idle HCU.
  Include a zero-count expert, change the counts and inputs on graph replay,
  and compare live rows after both projections. Use Core's FP32 scale
  parameters when checking BF16 checkpoint scales. Record transport,
  MTP acceptance and end-to-end accuracy separately from these component tests.
- On a dedicated eight-card node use an isolated environment with Core, Adapter
  and the vendor libraries installed. Run
  `python tools/run_v036_ci.py --tier ct-int8-ep8 --junit ct-int8-ep8.xml`.
  This tier installs the Plugin and requires one successful report per rank.
  It uses synthetic channel weights, real DeepEP communication and a test
  group manager. Check the HT receiver's FP32 scale per token. Replay both
  LL and breakable PCP HT after changing inputs, expert IDs and routing
  weights. HT must run the dynamic dispatch outside recorded segments and
  feed the next segment through a stable output buffer. Verify target and
  draft capture separately on the model. A complete target capture can
  still leave the draft waiting for receive counts on its first prefill.
- Apply the [CT expert rules](#compressed-tensors-experts) before using a
  single-decoder alias. Keep aliases local to the draft and honor the master
  switch. For GLM MTP, require uniform packed W4A8 across all decoder
  projections when Core has no native target. Test exact and regex aliases,
  an unrelated layer, missing experts, mixed schemes and ignores on both sides.
  Include a draft copied after Core promoted `Linear` and explicit targets
  sharing that scheme. Exercise W4A8, W8A8 and absent defaults with DeepEP
  HT, LL and allgather. Cover numbered-only W4A8, expert zero alone, a later
  expert alone and a single projection. Verify actual methods, parameter
  names and dtypes for target and draft. Run
  `python -m pytest -q tests/vllm036/test_channel_w4a8.py -k "single_mtp_decoder or stacked_expert_rules"`.
- For a BF16 Core indexer without a native scale, verify the INT8 row pairs
  before grouping by child. Exercise scale-first, weight-first, intervening
  modules and reload. Compare dequantized values against a high precision
  reference using real shards. Check each registered reader separately.
  Explicit packed GLM FlashMLA can select Core's generic
  `GlmMoeDsaForCausalLM` even when the platform V3.2 reader passes. Verify
  both and the standalone MTP reader with
  `python -m pytest -q tests/vllm036/test_indexer_weights_cpu.py`. Preserve
  the original stream when custom ops are disabled or Core owns the scale.
  Include SlimQuant and compressed-tensors in the load-plan matrix. Record
  the cold load before planning. Test real shared rows of `wk_weights_proj`,
  separate allocations and multimodal remapping. A successful plan build
  alone misses errors in how Core credits writes to shared storage. Check
  the fused BF16 rows and storage address after two updates with different
  scales. Omit `weights_proj` in between, require Core to reject the missing
  parameter, then retry with the same plan. Keep unrelated direct writes.
  For remapped layers, check ownership at the final module path. Test the
  GLM Loop coda and damp gates on plan reuse. Planning must never satisfy
  the model's per-update validation.
- Report loading, first forward, graph capture, generation and MTP acceptance
  separately. A completed weight load alone does not qualify a topology.

## vLLM 0.36 release

Start each new Plugin and Adapter change from the latest upstream `main`.
Push to the personal fork and target `main` in both repositories. Keep the
CI selector release at `v0.36.0` while that version is the Core baseline.
Verify the trusted branch and the runtime version independently. Keep package
publication on its dedicated release branch.

### Required upstream CLI check

Verify the target tag, installed `vllm serve --help=all`, resolved options and
actual dispatch. Run the upstream defaults first. Publish a minimal command
separately from the CI harness. Keep only model requirements, deployment
topology and the feature under test. Never force a backend or inject a
platform selector to make a baseline pass. For each unavoidable deviation,
document the reproducer, affected scope, control result and removal condition.
Apply the same rule to all models and both frontends. For Rust, change only
`VLLM_USE_RUST_FRONTEND=1` and check the selected frontend and ignored options.

For Qwen4 and Qwen3.8, use at least 64 sequences in the capacity run. Record
the limit, completed requests and observed concurrency separately. Compare
MTP3 with and without `--use-replayssm`. Test `--prefix-match-unit 64` with
`--enable-mamba-shared-prefix-checkpoint` on sibling prompts against cold
outputs. Check the actual architecture and PLE weights before exercising
Engram. Verify CPU residency, shared mappings and ETP shards independently.
Require a KV read after a write for Mooncake Store. Exercise image inputs,
reasoning and both streaming and non-streaming tool calls on each frontend.

In 0.36 leave GDN ReplaySSM admission and the state layout to Core. Do not
activate the 0.33 single-rank fallback. For Qwen4 PLE, test co-located DP
replicas with `embedding_across_dp` off. Compare the device, inode and length
of the shared mappings in both workers, including per-row scales. Test
`embedding_across_dp=true` separately, since different vocabulary shards
cannot share the same table. A true configuration flag or pinned CPU weights
alone do not demonstrate physical sharing.

### EP communication and MoE computation

For a standalone service, omit `--all2all-backend` and check the resolved
Core backend. On HCU v0.36 expect `allgather_reducescatter`. Check both the
configured group and the target prepare/finalize implementation. Keep
explicit DeepEP throughput and latency cases separate, including the
Mooncake producer and consumer. Never infer a KV role from DP size.

Test explicit `--all2all-backend deepep_auto` independently of Core `auto`.
For packed channel W4A8 validate linear TP1 DP8 EP8, shared storage and the
native buffer before graph capture. In mixed graph mode only decode FULL
buckets use LL. On PIECEWISE-only breakable V2 runners, use the synchronized
padded bucket size against the decode capacity. Small prefills can also use LL.
Keep eager fallbacks on HT. Never choose from unsynchronized per-rank rows.
Do not force FULL on a host-reading indexer. Check both capture paths and
verify changed inputs and overlapping requests on the same DP rank at replay.

On a dedicated, idle DP8 service, run these commands from the matching
Adapter checkout, once with the default backend and again with explicit
`deepep_auto`. Use the served model name and the actual API port.

```bash
python -m tools.vllm_ifb_probe --model "$MODEL" --dp 8 --rank 0
python -m tools.vllm_ifb_probe --model "$MODEL" --dp 8 --rank 7
```

Require a correct short answer between nonempty long-stream events, with
one stop and one length increment on the requested engine alone. Keep the
two rank probes sequential so their counter windows stay independent.
Check graph replay and backend selection separately. Both layout admission
logs during capture cannot establish the communication path of a live batch.

For DSpark, test both the target configuration and the object returned by
`dspark_agrs.draft_config` before loading shards. The copied draft has its
own AG/RS construction backend while the target retains DeepEP auto. Check
ownership, quantization metadata and token capacity after copying. A copied
draft must remain eligible for DSpark without activating target graph capture.
Reject an unowned AG/RS object or a mismatched quantization record.

Verify `--moe-backend` independently. Keep `deep_gemm` for packed channel
W4A8 validation. With the generic INT8 fallback, measure expansion and
check the selected kernel before claiming AITER. Exercise the shared
channel path with both MTP and DSpark. Report the target and draft separately,
including the actual backend, token budget, graph evidence and scores.

### Local FlashAttention and batch invariance

Let Core negotiate KV layout from all workers and backends. Never force BHSD.
Check the recorded layout, cache views and actual local FA call. With Core
0.36, FA alone on one or more workers selects LBHNC (BHSD). A mixed group
requiring NHD or an explicit `VLLM_KV_CACHE_LAYOUT=NHD` selects LBNHC (BSHD).
Run `python -m pytest -q tests/vllm036/test_paged_attention.py`.

Keep `FA_BATCH_INVARIANCE_ENABLE` unset in normal service recipes, benchmarks
and default G5. Use a fresh process for each comparison. For an explicit
`VLLM_BATCH_INVARIANT=1` run, check that the local FA provider sees
`FA_BATCH_INVARIANCE_ENABLE=1` before import. Respect an explicit zero and
the custom-ops master switch. If another import already loaded FA with the
flag off, restart the consistency run with both variables set before launch.
Never mutate a loaded module to change its capability.

Run `VLLM036_HCU_TEST=1 python -m pytest -q tests/vllm036/test_flash_batch_invariance_hcu.py`.
The child sets the FA flag for this test only. Compare the same decode request
alone and with prefill, on BHSD and BSHD, in eager and changed-input graph
replay. Check BF16 plus the card's native FP8 KV format. Keep graph gathers
within the DTK 16,384-token allocation. Report byte equality separately from
FP32 tolerance, generated token equality and top-5 logprob comparisons.

### E5M2 graph parity

For a 16K table with 256 columns, run the installed Plugin on gfx936 or gfx928:

```bash
VLLM036_HCU_TEST=1 python -B -m pytest -q tests/vllm036/test_paged_attention_hcu.py::test_e5m2_gqa4_live_vs_capture_bound
```

Compare prefill at Q=K=5 and decode at Q=1 with K=6, 7 and 8. Keep the inputs
and E5M2 bytes identical across eager with the live K, eager with the capture
bound and graph replay. Check both layouts, changed pages and actual vendor
dispatch. Report end-to-end G5 separately. A short-answer match with explicit
RMSNorm and SiLU settings does not establish default graph parity.

On gfx928 or gfx936 run the installed Plugin's
`tests/vllm036/test_e5m2_scales_hcu.py` with `VLLM036_HCU_TEST=1`.
Check both BHSD and BSHD. Capture ragged (3, 11) and rectangular (7, 7)
prefill separately with their actual query bounds. After each change of input,
page IDs and scales, compare the replayed KV bytes, output and prefill LSE
exactly with eager execution on the same buffers. Keep the independent FP32
reference. These small tables do not exercise the large-table capture path.
For a model mismatch, record actual and padded queries, page-table dimensions,
KV dtype, dispatch and the first divergent token. Hold loading strategy,
parallelism, frontend and performance mode fixed while changing one factor.

When a hybrid state block pads a 16K context to 272 columns of 64 tokens,
run `test_flash_attention_hcu.py::test_e5m2_padded_table_short_prefill_graph`.
For BF16 queries, remove unreachable columns only when Core's resolved
model limit matches the capture bound. Count a full last page for every
padded row. Keep the paged fallback if the sum exceeds 16,384 tokens or
the bound is unknown. Never use the lengths from an example batch to size
a replay buffer. Recheck both layouts with changed page IDs at 9, 67 and
16,384 tokens. A single cropped row can remain a view. Also replay two
rows of 129 pages at a limit of 8,191 and four rows of 68 pages at 4,096.
Swap short and cross-page requests. Change each row's last page and verify
that the contiguous copy follows the new IDs while the original table stays
intact. Compare each row with an independent FP32 reference. Revisit the
guard when the vendor wrapper removes the fixed capture workspace.

Apply the same graph safety check to BF16 and FP16 KV with 64-token
pages. DTK 26.10 captures the multi-token gather with capacity 16,384
even when the next request has a much longer prefix. Use Core's paged
attention for captures that can exceed that capacity. Preserve ordinary
local FA for safe shapes and eager execution. Record this distinction
when reporting a service launched with `--attention-backend FLASH_ATTN`.
Keep the guard independent of the model name and the optimization switches.

Run `tests/vllm036/test_flash_attention_hcu.py::test_dense_prefill_graph_crosses_gather_limit`
on both HCU device tiers. Cover one 257-page row and two 129-page rows,
change the page IDs after capture, and compare with independent FP32
attention on short, long, then short inputs. For a model regression, use
default graphs, MTP, a long prefill and a second request that reuses its
prefix. Check worker logs for `KERNEL VMFault` and `Invalid address access`
even if the parent exits successfully. Keep short-suffix output parity
separate from the capacity and long-context checks.

### SlimQuant W4A8 storage

For fused KDA inputs, inspect the individual checkpoint declarations and
exclusions before accepting a fused INT8 rule. Keep Q/K/V row scales, the
unquantized gate input, replicated Fa and rank-local padding in Core's order.
Scope aliases to the projections created on the current stage. Test the master
switch both ways. Storage correctness must survive disabling optimized kernels.
Validate every original shard after cold load, direct plan reuse and layerwise
reload. A parameterless parent can miss the per-layer quantization hook.
Exercise Core's actual finish path, including a missing scale and a missing
child, and replay a graph captured before a complete update. Record simulated
rank tests separately from distributed runs and whole-model accuracy.

For packed SiTU experts, check the installed kernel against Core's activation
on real tensors. Verify the sigmoid input, clamp order, signed nibble position
and both row scales independently. A high-nibble factor observed on one ABI
does not establish the convention for another. Size the resident weights and
conversion workspace before planning a multi-node launch.
Select packed execution once before weight allocation, only for auto with
custom operators enabled, a compatible provider and an active pre-mutation
guard. Keep Core routing, shared experts and reductions. Check complete local
shard ownership and reject partial updates before mutating live weights.
Test both TP and EP with changed inputs and expert IDs across graph replays.
For the signed-nibble BoltOps interface, convert the high-bit scale by 16
once. Keep this conversion out of other providers. Verify zero-filled
gate/up rows and packed down columns when Core pads the logical TP width.
Report the number of active routes, local experts and simulated ranks.

Keep the synthetic SiTU graph test in both installed device tiers. Reuse
the same test via single-node torchrun for TP and TP+EP. Construct the real
parallel config before creating the groups and honor Core's resolved custom
all-reduce setting. Compare every rank with an independent CPU reference,
including per-TP activation quantization. Change router logits as well as
hidden states during replay. Separate this from checkpoint accuracy.
When running individual device tests, copy the device tier's plugin setup.
The repository disables entry points for ordinary pytest collection.
Keep these test-only settings out of service commands.

For latent MoE input and output transforms, check the active runner and
the actual destination dtype. Keep native quantized targets and exclusions
intact. Pair a declared INT8 matrix with its own FP32 row scales before
Core shards it into a dense BF16 projection. Storage conversion also applies
with custom operators disabled. Exercise both arrival orders, recycled
receive buffers, aborted updates and the first and reused load plan.
Keep the metadata trace separate from a live transfer. Check whether the
draft actually uses the same loader before claiming draft support.

When Core renames a DSA projection after applying its public mapper, use the
active text loader's ordered mapping during layer construction. Replay the
first matching rule for each candidate name and keep only exact round trips.
Check exclusions across those aliases before using a dense inclusion. Never
mutate a shared target or draft config. Verify the original checkpoint with
an adjacent quantized projection and its scale, then compare the floating
projection against a reference. This covers the projections only.

Follow Core's checkpoint lookup order for sparse indexers. Read
`quantization_config`, then `text_config.quantization_config`, then
`compression_config`, advancing only when the prior value is absent or
`None`. Check how Core constructed the local target and MTP
`wk` layers. When Core rebuilt a layer in BF16 without a native scale,
use the same INT8 selection rules as the linear loader, including exclusions
and mixed-precision lists. Test both orders of the weight and per-row scale,
missing pairs, and reload. Leave native scales and `wq_b` to Core.

For the packed AITER backend, test Core's real `replace_parameter` with both
raw views and a separately allocated shuffle. Core can retain the checkpoint
storage. Check that each runtime weight uses the installed parameter storage,
that the provider recognizes the pair, and that scales are transformed once.
Measure allocated memory after releasing the preparation temporaries. For
R1 EP8 the two INT4 weights per layer and rank total 672 MiB at local geometry
(32, 7168, 2048). Compare eager output and graph replay with the original
provider output. Test IPC restore separately and keep the legacy provider's
existing eligibility and IPC restrictions. Use `--moe-backend aiter` for the
packed test and record the auto result separately.

For numbered experts on slow mounts, compare Core's
`--enable-ep-weight-filter` against the same launch without filtering.
Verify local expert placement, replicated scales, MTP and generation before
recommending the flag. Respect incompatible static mappings and draft
layouts. Record foreground load and readiness times separately from
background prefetch. Multithreaded safetensors loading in 0.36 bypasses
this per-expert filter.

### DSpark checkpoint loading

Inspect the target and draft shard counts separately on each host. For V4.1
PCP and DP drafts, cover both the default DeepEP low-latency constructor and
the private AG/RS constructor. Use Core's checkpoint predicate and native
name mapping. Keep mixed shards, channel scales, context projections, enabled
confidence heads and Markov heads. Preserve an upstream predicate, the master
switch and Core's fallback when all keys are unknown. Run
`python -m pytest -q tests/vllm036/test_pcp_dspark_draft.py` and repeat a
paired Mooncake run with the same weights and graph policy. Compare shard
counts and observed transfers separately from wall time and cache state.

### Parallel hardware validation

Use all authorized idle devices on each node while independent work is pending.
Map physical IDs to the container first. Exclude reserved devices and running
jobs. Assign disjoint groups to device CI, frontend comparisons, KV and MoE
tests. Keep contiguous groups available for multi-rank jobs. With the matching
Adapter checkout, validate the whole batch before dispatch, for example

```bash
python -m tools.hcu_ci_preflight --devices 0,1,2,3,4,5,6 --group ep-int8=0,1 --group frontend=2 --group device=3 --group ep-bf16=4,5 --group kv=6
```

The scheduler owns the reservation. Check actual worker PIDs, memory, logs
and progress after launch. Distinguish staging from inference. Reassign freed
groups promptly and record any idle capacity due to storage, memory, topology
or lack of independent work. Release only processes owned by this run.

### FP8 paged decode on vLLM 0.36

Run the native short-prefix tests on both gfx936 (E5M2) and gfx938 (E4M3).
For BF16 queries with four query heads per KV head, head size 128 and
64-token pages, verify that gfx938 single-token decode reads the original
pages through Core's stride-aware attention. Confirm the vendor entry on
gfx936. Check both BHSD and BSHD, non-unit scales, KV bytes, page crossings
and graph replay against the same FP32 reference. Keep prefill and other
geometries on their existing paths. Recheck this exception before removing
it on a vendor library upgrade. A correct write alone does not qualify decode.

```bash
VLLM036_HCU_TEST=1 python -B -m pytest -q tests/vllm036/test_paged_attention_hcu.py tests/vllm036/test_paged_attention.py
```

### Hy4.1 Flash

Inspect both the outer and text configs and the indexed draft tensors.
For component tests resolve the decoder config with Core's
`get_config(path, trust_remote_code=False).get_text_config()`. Flash can
store the IHC and RMS parameters exclusively in `text_config`. Do not
substitute the draft head epsilon, the vision width or a hardcoded default.
Run the gfx938 IHC test on standard and Flash checkpoints, including
changed-input graph replay. This checks a component using real weights
with stubbed attention and MLP. Count full-model requests separately.
Run the W4A8 and W8A8 targets separately with the upstream HY4 reasoning and
tool parsers. Verify that Core owns both registry entries. Restrict HCU
sparse attention to the Flash decoder under the custom-op switch. Check
duplicate and undeclared draft tensors and missing target weights.
Run `python -P tests/vllm036/test_hy41_flash.py 1 "$MODEL"` against an
installed wheel and a local Flash VL checkpoint. For the text-only M-RoPE
control, confirm that Core resolves the VL class with `--language-model-only`, then compare all three text M-RoPE
axes with Core, including signed PD offsets. Keep media requests, standard
HY4, token transport and position staging with Core. The reported byte
counts measure CPU position storage only.
Keep the official Engram CPU-offload setting. A pinned host allocation
failure can report accelerator error 2 even with ample free HCU memory.
Reproduce with one process per rank, the observed NUMA placement, the
actual shard dimensions, and all four tables live at once. A single-rank
success or a low memlock limit alone does not diagnose the failure.
Record `cat /sys/module/hycu/parameters/no_system_mem_limit` before and
after loading when the file exists. The host-wide setting in
[cookbook #832](https://github.com/HYGON-AI/inference-cookbook-das/pull/832)
is not a vLLM flag. Do not change it from a plugin, launcher or CI test.
Check allocation and device visibility independently even when it reads Y.
Use the shared registered-host allocator only after the native private
CPU table allocation reports this code. Never patch torch.empty globally,
retry a failed copy, change shared mappings or silently move tables to HCU.
Test both custom-op settings, verify pinned storage and device reads on
reload, then check actual table placement, all ranks loaded, graph runs,
HumanEval and shutdown separately. Distinguish a passing extracted code
block from a complete answer when the response hits the token limit.

Separate the router projection from expert quantization and sigmoid top-k.
Inspect both the checkpoint gate dtype and Core's GateLinear parameters.
On Hy4.1, a BF16 checkpoint gate can run as FP32 even for INT4/INT8
experts. Check the actual backend table before claiming native packed
execution. Keep Core's FP32 default. When comparing #554 with a new HCU
or shape, record logit errors, top-k set changes, slot permutations,
normalized weights, changed-input graph replay and latency. A speedup on
synthetic activations alone cannot qualify a new default. Test #808 after
the projection independently. Preserve the model's reasoning template and
parser. Track truncated thinking separately from failed code.

Keep context length, total generation and reasoning budgets separate. For
the Hy4.1 long-context check, run each checkpoint at 65,536 context and
32,768 output tokens. Verify a near-limit retrieval with measured prompt
usage and an exact answer outside the scoring window. Report actual
concurrency separately from the KV capacity estimate.

First keep the upstream thinking template with no extra budget. For a
controlled comparison set `thinking_token_budget` at the request top level,
keep thinking enabled and rerun all 64 HumanEval tasks in a fresh directory.
Keep the prompt set, temperature, batch size and retry policy fixed. Reconcile
each run with its own HTTP successes, token histogram and FULL/PIECEWISE
dispatches. Report empty answers, truncation and wrong answers separately.
Never substitute selected retries into a score or turn a benchmark budget
into a server default.

When reasoning uses up the response budget, check the checkpoint limit,
the service's effective `--max-model-len`, available KV capacity and the
request's `max_tokens` separately. Allow for the rendered prompt and tool
schema. Raising the context limit alone leaves the generation cap unchanged.
For a longer run preserve thinking, the task IDs, decoding parameters and
judge. Use a new output directory and a fresh metrics window. Report recovered
and newly failing IDs, output length, truncation and empty answers for each
checkpoint. Never replace failures with retries in the earlier score. A long
output allowance does not demonstrate long-input retrieval or concurrency.

Exercise an actual AITER W8A8 plan and the no-plan branch separately.
A missing tuned CSV may still yield a valid vendor Triton plan. In the
isolated miss test, control only the local plan lookup. Leave the provider
identity and Core fallback intact. For live vendor Triton, verify the
actual return, changed-input graph parity and independent raw-weight CPU
results. Report both absolute and normalized errors across implementations.

Test Core's slot0 draft with hidden correction separately from fuse012
with logit correction. Preserve the checkpoint's correction mode and
Core validation. Record target generation and draft acceptance independently.
For HY4 Flash with `fp8_ds_mla`, use Core's Flash MLA class for both
ordinary and direct-projection sliding windows. Test both paths and
keep the generic MLA sliding-window restriction intact.
For [the 0.36 backport](../../docs/hy41_dfly_hcu.md), verify both
compressed-tensors and HCU W4A8 targets on gfx938 and gfx936. On gfx936
check the serialized CT groups in Core's model architecture config.
Admit only channel INT4 plus INT8 or channel INT8, each with dynamic
token INT8 activations. Keep FP8 and mixed floating-point groups out of
the gfx936 bridge. Keep standard HY4 admission independent. Scope the target
attention class to the draft instance. Keep Core checks for sink, logical
top-k snapshots, RoPE, group identity and physical KV aliases. Reject
unverified patch versions. Record the exact pairing of wheel and patch.

On 0.36 inspect the resolved graph mode after worker initialization. The
ROCm default list includes standard HY4 but omits the Flash architectures.
Exercise the HCU Flash policy for both text and multimodal configs and
keep the upstream opt-out. A FULL_AND_PIECEWISE request followed by
FULL_DECODE_ONLY is a downgrade. Count actual prefill and decode replays
in the same interval. Size capture buckets for the tokenized prompt, not
only the maximum concurrent sequence count.
For DFly7 qualify TP8+EP with default capture sizes on each platform. Keep
separate W4A8 and W8A8 reports for each of the Python and Rust frontends.
Bind each isolated 32-chat window to its frontend and log source. Require
positive FULL and PIECEWISE counts during scoring and record NONE separately.
Keep tool probes and any TP4 capture-size experiments separate. Check one
decode engine for TP8+EP, require acceptance at each of the seven draft
positions and reconcile the accepted, verified and proposed token deltas.
On gfx936 and gfx938 run the expanded-query tests against the installed
`hcu_vllm_das.models.hy_v4_flash.dfly_inputs` on v0.36. The device and
qualification tiers require 12 cases each for DFly5 and DFly7, with 512
target rows and 768 or 1024 draft rows. Compare the
input, slot and reuse kernels with the CPU reference, including the guard
regions. A checkout of the legacy `vllm_hcu` package can hide a wrong import.
Run the installed tier with the shared `tests` package and fixtures present.
To isolate these components run
`python -m pytest -q -m hcu tests/models/hy_v4/test_flash_dfly_expanded_query.py --junitxml=dfly-inputs.xml`.
Run the Adapter `tools.vllm_evalscope_matrix` check with the
`vllm_hy41_dfly7_v036.json` manifest on the four original windows from
one architecture. Record the model config check, device kernels, actual
graph dispatches and independent scores separately. Report the full
model as unverified until the real weights have been loaded and scored.

Bind CPU replay ExtensionContext to the installed vLLM version. Compare optional DSpark weights with the same native loader. Check both INT8 and channel FP8 empty batches through the public linear forward. Run replay scripts in separate processes with the matching Adapter. CPU doubles do not certify device kernels or RDMA.

### Respect explicit Core GDN choices

Keep the default serve command free of GDN overrides. For a decode control
run, set only `VLLM_GDN_DECODE_KERNEL=triton`. Verify that decode uses Core,
that vendor decode and Qwen4 replay stay inactive, and that prefill is
unchanged. Check the effective compile identity as well as the Core log.
Use the same checkpoint, graph mode, MTP depth and seeds for both runs.
Report duplicate tool calls separately for streamed and non-streamed replies.

### Qualify a new HCU wheel

In a disposable Linux environment with the candidate Adapter and Core wheels,
run the command matching the allocated hardware. The runner rebuilds the Plugin.
Use `--list` only to inspect collection. It never verifies hardware.

```bash
python -I tools/run_v036_ci.py --tier qualify-gfx928 --junit gfx928.xml
python -I tools/run_v036_ci.py --tier qualify-gfx92a --junit gfx92a.xml
python -I tools/run_v036_ci.py --tier qualify-gfx936 --junit gfx936.xml
python -I tools/run_v036_ci.py --tier qualify-gfx938 --junit gfx938.xml
python -I tools/run_v036_ci.py --tier qualify-gfx946 --junit gfx946.xml
```

Save the exit status, detected architecture, installed module check and JUnit.
For multi-HCU changes, run gfx938-cp2 with two devices and gfx938-dp8 with eight.
Run w4a8-megamoe-ep8 separately on eight identical gfx936 or gfx938 devices.
Require both CP2 stream directions and all three mixed-device checks. Check the
exact DP8 transport or EP8 kernel case on each rank. When a pytest ID changes,
update the runner and negative tests together and rerun on hardware.
Verify Core `_C.rms_norm` with BF16 and changed-input replay, both KV layouts
(LBHNC and LBNHC), E5M2 on gfx928/gfx936 and E4M3 on gfx92a/gfx938/gfx946.
Run the shared FP16/BF16 FlashAttention writer, ragged prefill and mixed
PD tests in both full device tiers. Mark E5M2-only writer cases in mixed
modules with `kv_e5m2`. Keep the dedicated E4M3 suite on gfx938 in these
two tiers. Cross-format numerical controls do not qualify a model's KV path.
Except on gfx928, require AITER INT8 MoE at M=1, 16 and 128 against Triton.
The complete wheel check has 25 cases on gfx928, 52 on gfx936, 136 on
gfx938 and 112 each on gfx92a and gfx946. Check the collected parameter values, including both
activation dtypes, layouts, scale variants and query shapes. When changing
the grid, update `_qualification_params` and the CPU collection tests together.
Both serial and sharded device runs compare fresh pytest collection with
JUnit by module and parameterized test name. Reject missing, duplicate or
foreign cases even when pytest exits successfully.
These are operator checks. Track public backend routing, full device tiers,
model accuracy and distributed runs separately. Keep gfx946 pending until
a supporting toolchain, wheel and physical runner are available.

### Release evidence

Prioritize the vLLM manifests and production call paths when triaging
repository-wide skips. Keep other frameworks out of vLLM environments and
pass counts. Record the test revision, installed wheels and loaded module
paths separately for each device family.

For single-token FlashAttention capture failures, run
`tests/vllm036/test_dense_varlen_hcu.py` in the prepared device tier.
Check both layouts with fresh inputs, including one query against 1,024
keys. Report the vendor wrapper, plugin replay and server dispatch counts
separately. Count a targeted rerun only once if the device tier includes it.

Run `tools/run_v036_ci.py` once per allocated tier. On gfx938, keep separate
JUnit files for `gfx938-cp2`, `w4a8-megamoe-ep8` and `gfx938-dp8`.
Confirm the installed plugin modules before reading the rank results. An
eight-rank transport test represents one distributed case. Verify every rank
and retain the original 1024/1025 DeepEP transition and graph replay.

Keep DSV4.1 MegaMoE forward memory reuse opt-in for both CT W4A8 and
Channel FP8. Check `VLLM_HCU_USE_CUSTOM_OPS` before reading
`VLLM_HCU_DSV41_MEGAMOE_FORWARD_POOL` or registering the worker callback.
With the master off, preserve the quantization providers and explicit
`--moe-backend deep_gemm_mega_moe` selection. Run the portable registration
checks in `tests/vllm036/test_activation_discovery.py` after changing either binder.

Use the paired BF16 and Channel FP8 cases from the Adapter manifest
`tests/manifests/vllm_pp_mtp_v036.json` on gfx938. Check both pipeline stages
even when the worker name includes TP and EP suffixes. Compare the three
per-position acceptance deltas with the total accepted tokens in the same
request window. Keep tool calls and short graph probes outside HumanEval.

For Channel-FP8, exercise both router and draft weights through the host's
`replace_parameter`. v0.36 may copy an equal-size repack into the original
checkpoint storage. Validate the installed physical layout and bind the
storage checks once to the registered parameters. Reject subsequent changes
of storage, stride, dtype or device. Exercise the shared installer for HT,
LL, the HT side of auto and the DSpark draft. Keep auto's LL copy independent.

Build both DSpark AG-RS prepare/finalize types in portable CI before loading
weights. Review the host function bodies on every source mismatch. Verify
that both independent managers leave the global EP group untouched, then
run the variable-row draft replay. With bounded SWA replay the worker
profiles global padded rows. Reserve the same extent for PCP Engram and MoE.
With replay off, retain the rank-local bound for eligible Channel-FP8 workers.

In a clean source run set HCU_ADAPTER_SOURCE_ROOT to the Adapter release checkout
alongside VLLM_TARGET_ROOT. Keep both source workflows on the same host commit.
GLM4 registration uses the actual host API. Installed suites must load their wheels.

For each target branch, check that the shared Quality Gate covers the PR base.
On the submitted SHA, verify Code compliance, Code security, Code quality and
All required checks separately from the v0.36 source job. Keep the legacy HCU
matrix scoped to its release. For a missing device run, check the default
branch for the trusted `pull_request_target` workflow and verify the approved
image digest and PR authorization. Report missing runs separately from skips.

Check both PR jobs on the submitted commit. The hosted `static-and-select`
job compiles changed Python, checks test registration, runs CI and upgrade
contracts and exercises the layer split controller on CPU. The parallel
`source` job checks the upstream tree, wheel and proxy. Inspect the selection
artifact for the actual PR diff. When moving or renaming tests, check every
explicit `file.py::test_function` against the top-level definitions with the
CPU registration check. Verify actual collection in the target environment.
Counts of registered selectors, selected jobs
and passing tests measure different things. Check required model paths before
claiming coverage of optional inputs. Record the authorized
device workflow independently, including when it has no run on a new branch.

If `ready-hcu` appears without a device run, compare the event timestamp and
PR head with Actions. Check the base repository's default branch for the
`pull_request_target` workflow, its target branch filter and the `labeled`
event. A successful docs push can skip image resolution and both devices.
Verify the approved image digest and the authorization result separately.
Changing the default branch requires administrator access. An existing label
does not replay its event or authorize later commits from an untrusted author.

For a red confirmation, check the child run and its trusted main SHA first.
Distinguish parent queue handoff, image resolution and actual device failures.
Use the job-scoped GitHub token for API reads. Never print it or relay child
logs to the coordinator. Reproduce queue handoff with both the parent run and
confirmation job initially queued. A passing fork test still requires a
trusted main rerun after merge.

Keep fork code out of the trusted PR workflow. Select files through the
paginated PR API on the frozen main revision. Check both paths of a rename.
Only the authorized dispatcher can write Actions. It must dispatch main with
the validated PR number and exact head, and use the run ID in the response.
Bind the child to that active parent confirmation job before any PR checkout.
Use one 15-minute monotonic deadline for both the parent run and its
confirmation job to leave the queue. Recheck parent identity on every poll.
A queued parent never grants access even if its job list is stale.
Only an exact, running confirmation authorizes the child. Reject cancellation,
identity changes and expiration. Recheck the live PR and base after the wait.
Use the same bounded GET policy in the dispatcher and child resolver. On
timeouts or HTTP 502/503/504, retry at most twice after 2 and 4 seconds within
the original queue deadline. Cover parent status, jobs, PR metadata, changed
files and the final PR check. Revalidate fresh responses. Reject permission
errors immediately and never repeat the dispatch POST.
An automatic run cannot supply a candidate image. Require a successful source
check and both hardware jobs on that same child before reporting success.
Test cancellation, stale heads, skipped devices and a foreign run ID. Never
enable unsafe checkout to fix a fork error. A PR cannot validate its own
new trusted entry point until that change reaches the default branch.

Register repository files used outside the installed package and test tree
in `PORTABLE_AUXILIARY`. Exercise a partial archive before running the full
suite so missing benchmark scripts fail before installation or collection.

Use a Linux checkout or extract a git archive on Linux before testing. Verify
that tracked symlinks such as adapter_extension/src/triton_tmp_dir/minimax31_prefill_triton.py
resolve to Python source. A copied file containing only a link target invalidates
the checkout. Preserve the failed run and repeat the whole tier from the exact commit.

Keep tracked `*.log` files when transferring sources. The portable runner and
`--parallel-portable-junit` check the QwQ evidence under
`docs/validation/qwq32b-v033/{811,nmz10}`, the shared source contracts,
the standalone selector and the MiniMax prefill forwarder before installation.
The QwQ `SHA256SUMS` file covers six original files per host with CRLF
normalized to LF. It identifies historical test inputs only.
The preflight requires no Git metadata and leaves `--list` and the source
tier unchanged. If it fails, recreate the tree from the intended commit in a
fresh directory on Linux. Do not replace a missing log with an empty file,
copy another run's output or change the digest to match a damaged checkout.

```bash
git archive --format=tar HEAD -o ../plugin-v036.tar
mkdir ../plugin-v036-clean
tar -xf ../plugin-v036.tar -C ../plugin-v036-clean
cd ../plugin-v036-clean
(cd docs/validation/qwq32b-v033 && sha256sum -c SHA256SUMS)
python -B -m unittest discover -s tests/ci -p test_v036_portable_inputs.py
```

Run `python tools/run_v036_ci.py --tier portable --portable-workers 4 --junit portable.xml`
on a CPU host with capacity for four independent torch imports. The default
is one process. Compare the collected IDs against serial execution, require
every shard report, and record omitted external fixtures. To include the three
RSIbox checks, set RSIBOX_ROOT, RSIBOX_LIVELAB and VLLM_HCU_BASE_ROOT to the
checkout, its core/livelab directory and the matching historical Plugin tree.
Do not report those checks as passed if their fixtures were absent. Run the
mixed Hy4 gate flags on CPU and gfx938. Check packed expert mutation via the
Adapter Worker and retained checkpoint tensors via Core's layerwise loader.
Test both the empty and partial inverse RoPE ranges. Explicit Layer Split
must respect global rollback and per-op disable on supported PCP widths.

Run the pinned upstream Mooncake proxy through its ASGI route on CPU using
HY4_PD_PROXY_PATH. Verify both response modes, one shared request ID, tools,
reasoning, multimodal inputs and the producer's single-token budget. Preserve
the external owned stream test when that separate proxy is supplied. A mocked
HTTP transport does not attest the HCU or RDMA data path.

For DeepSeek V4.1 Layer Split PD, compare the actual tensor dtypes and sources
on both hosts, including wo_a and the Markov head. Matching directory names
and config files can hide different BF16 overrides. Use the same verified
checkpoint and DSpark width at both ends. Check the V2 producer's eager draft,
the consumer's actual graph mode, hybrid cache ownership and draft context.
Record producer bytes, consumer external KV, transport errors, proposal and
acceptance counts separately from request scores. Count the short smoke and
the full 32-task evaluation independently.

For a two-host PCP8 producer and DP8 consumer, validate with
`--transfers-per-task 8 --expected-decode-engines 8 --draft-width 5` for
DSpark5. Check for 256 transfers over 32 fresh tasks. Record the NIC deltas
on both endpoints in bytes. The hardware counters also include protocol
traffic. Preserve the first run when a task spends its entire budget thinking.
Recheck the longest prompt and KV capacity on both hosts before increasing
the context and generation budgets. Keep the original seed, sampling,
concurrency and effort for that comparison. Report isolated decode graph
dispatches separately from mixed probes, even if only FULL was dispatched.
An exact P/D receipt and zero transfer errors do not establish accuracy.

For two-host acceptance, capture raw port_xmit_data on the producer and
port_rcv_data on the consumer immediately around the same idle-to-idle
EvalScope window. Keep four separate files. In the paired Adapter, use
`python -m tools.vllm_evalscope` with PyYAML installed. Add
`--rdma-tx-counters tx.before tx.after --rdma-rx-counters rx.before rx.after`
to the strict Mooncake arguments. Each port delta must cover the payload.
The two port-wide counters can include other traffic. Record per-engine
external KV and draft increments. With PCP8 and DP4, keep eight transfers
per task and change the expected decode engine count to four.

Check the isolated graph result even if accuracy and transport pass.
For example, DSpark5 can produce only 6-token FULL batches at D. Read the
`graphs.batches` histogram, preserve the failing status and keep direct
prefill probes out of the evaluation window. Verify owned process exit,
device release and binding warnings separately.

For the v0.36 DeepSeek V4.1 Layer Split producer, start with
`vllm serve "$MODEL" -pcp 8 --enable-expert-parallel --enable-layer-split --enforce-eager`
and add the paired transport and draft settings. Leave both
`VLLM_HCU_DSV41_PCP_ATTENTION` and `HCU_VLLM_PCP_IMPL` unset on both nodes.
Only the explicit CLI switch requests early Plugin bindings. The parsed
configuration must still pass Flash PCP4/8, EP and cache layout admission.
Plain PCP and decode keep their existing defaults. Do not assume an
additional-config-only Python caller requests CLI startup bindings.
The v0.36 DSA Layer Split producer requires eager cache
writes. Omitting `--enforce-eager` on this producer fails validation before
weight loading. Preserve that negative test and measure the consumer's
default graph independently. Leave other producers at their model defaults.
Run the cold starts in `test_layer_split_migration.py`
with `-k v036_cold`. Verify explicit stock, a disabled attention provider
and the master kill switch reject the unsupported sharded cache plan.
Use W4A8 weights on gfx936. An FP8 indexer cache is
independent of weight precision. Run FP8 weight cases only on gfx938.

For gfx936 W4A8, retain the local SHCA builds of Mooncake and DeepEP.
Scan both checkpoints inside their serving containers with the paired Adapter's
`python -S -m tools.vllm_pd_checkpoint scan "$MODEL" --full --workers 8`.
Use fewer workers on a busy filesystem. Keep the two-pass content check for
release validation.
Save each scan as a separate JSON file, then run
`python -S -m tools.vllm_pd_checkpoint compare p.json d.json` on the saved reports.
For legacy FP8 checkpoints, inspect any disagreement between index and shard
headers before launching. If the only change is a same-shard `.scale` entry
stored as `.weight_scale_inv`, use the paired Adapter's explicit `scale-index`
command in a separate directory. Reject duplicate tensors, wrong owners and
partial matches. Repeat the strict full scans and serve the verified paths.
Keep proxy-only decode and direct prefill graph windows independent.
Check the actual tensor types of wo_a, lm_head and the Markov head even for the
same model release. Record the indexer and graph mode selected by each device.
Treat graph capture and replay as separate observations. Keep the HCU-specific
RDMA libraries when moving newly built wheels across nodes.

For Hy4 W4A8 on gfx938, keep the stock PCP selection, use the Hy4
connector and set DFly5 on the consumer. Check a deterministic direct
chat against the proxy before the independent EvalScope window. Record
per-engine idle metrics on both sides before and after the window.

On gfx936, test the default delayed mHC dispatch before trying an AITER
override. Check the resolved breakable flag on the decoder, including when
the environment is unset. The V4.1 FP8 reference indexer needs a break for
host metadata. Expect PIECEWISE on that path and keep explicit graph modes
and MXFP4 decisions intact. Check runtime dispatches in an isolated log window
using the paired Adapter's EvalScope options `--graph-logs decode.before
decode.after --expected-graph-mode PIECEWISE`. Count the target dispatches
and DSpark proposals separately. The FULL bridge installation message alone
cannot establish draft graph replay.

For V4.1 Flash W4A8 on gfx936 DP8, verify both Engram table registrations.
The default shared CPU path can register the first 94.42 GiB table and
still fail on the second with a host registration error. In that case,
retest the D side with the upstream option
`--engram-config '{"embedding_across_dp":true,"dp_shared_memory":false}'`.
Check the resolved configuration and eight ranks with two 11.80 GiB shards
each for the 1017 checkpoint. Keep CPU offload and the graph settings.
Do not disable sharing globally or apply this decoder setting to PCP.
Record direct D HumanEval and tool checks separately from PD acceptance.
The latter requires live peer traffic, external KV, RDMA bytes and no
transport errors during the same measured request window.

On 0.36 replay the actual DSpark loader with out-of-order WKV rows and scales.
Keep explicit CT targets and ignores. For a synthetic context projection, check
all draft WKV schemes before stacking. Never make missing scales optional.
Test PCP with and without KV transfer. Only the selected Layer Split producer
may use the per-layer owner protocol. Exercise mapped allocation failure and
require successful host registration, UVA checks and release on the fallback.
Run the Engram replay with the checkout ahead of installed wheels in the import
path. A CPU replay cannot attest physical pinning or RDMA.

For greedy discrepancies compare the same local input with the prefill split
at the proxy boundary. Record the first divergent token and both log
probabilities. Keep the unsplit baseline and report ties separately.

Exercise the installed CudaGraphManager.capture loop with an explicit stream
and a descriptor-only forward factory. Include a decoder replay manager from
a different model, FULL with and without warmup, and PIECEWISE. Preserve
native inputs and the stream across wrappers. Passing the outer capture
does not establish that replay graphs or a second architecture still work.
For the 0.36 V4.1 delayed mHC op, check the selected implementation at runtime.
Core forces this op on. A custom_ops exclusion alone cannot test its native
fallback. If the gfx938 TileLang build rejects the barrier, use the existing
HCU_VLLM_MHC_IMPL=aiter policy on both endpoints and record the actual provider.

Exercise set_attn against the installed DFlash signature including kernel
block sizes. Check transfer polling and divergent hybrid hits on both
connector roles. Use the request protocol until layerwise transfers have
their own implementation. Include test_prefill_gather.py in targeted checks
when touching shared attention helpers. Collect it with vLLM imports blocked
and also run both strided layouts in the full portable suite.

For standard Hy4 CT, test PCP8 EP8 HT prefill and DP8 EP8 LL DFly5 decode
as two separate eight-card nodes. Keep the legacy 16-rank checks. Exercise
N-1 prompt replay on a block boundary, compare against local decode and
record RDMA bytes, external KV, graph mode and real draft acceptance.
Distinguish Hy4-preview MTP3 from Hy4 DFly. Record standalone and proxy
tool calls separately, including truncation and retries.

Use EvalScope HumanEval tasks 0–31 for accuracy. Follow the model's upstream
recipe for reasoning, chat templates and tools. Verify parsed tool names,
arguments and finish reasons. For reasoning models require nonzero reasoning
tokens on the actual assessment, and inspect the stop reason of every answer.
When the prompt supplies the opening reasoning marker (e.g. Step-5), also
run the Adapter audit with --require-reasoning-content. Report structured
content separately when upstream usage counts zero tokens. Keep the failed
token check and do not convert characters to tokens.

Check the installed FlashAttention API and the Plugin independently. A
vendor varlen entry that reads a device scalar during graph capture fails
even when eager results match. For encoder-only calls, exercise the shared
dense helper with both BF16 and FP16, changing cumulative lengths and input
tensors on each replay. Run `VLLM036_HCU_TEST=1 python -m pytest -q tests/vllm036/test_dense_varlen_hcu.py tests/vllm036/test_paged_attention_hcu.py`.
Keep padded-page fallback evidence separate from contiguous vendor dispatch.
Keep the raw Adapter vendor test result even when the Plugin passes.

On v0.36 keep the upstream aliases `--reasoning-parser deepseek_r1` and
`--reasoning-parser step5`. For Step-5 use `--tool-call-parser step5`.
Check the rendered prompt and generated IDs separately. When the template
ends in an opening marker with optional whitespace, count only generated
IDs before the closing marker. Verify cumulative streaming and non-streaming
usage against generated IDs. Avoid logging response text. A marker in an
earlier turn or a closed prompt must not initialize the next response.
Only specialize the stock unresolved R1 aliases. Keep registered parsers,
the shared R1 class, extraction and tool parsing untouched. With
the Plugin already activated during collection, run registration tests
against private maps rebuilt by Core's `register_lazy_reasoning_parsers()`.
Verify the original maps and their bindings are unchanged after pytest.
Run both focused tests and the full portable tier to catch ordering effects.
With `VLLM_HCU_USE_CUSTOM_OPS=0` keep both aliases unchanged. On upgrade, recheck
Core's prompt handling and remove the correction when it already counts
these tokens. Run
`python -I -m pytest -q tests/vllm036/test_prompt_reasoning_cpu.py tests/vllm036/test_step5_config_cpu.py -k reasoning`
after installing the wheel. Test prompts with a terminal opening marker,
its trailing newline, closed or missing markers, and generated openers.
Compare streaming and non-streaming usage against output token IDs from the
actual checkpoint. Check both the default path and a fresh process with
`VLLM_HCU_USE_CUSTOM_OPS=0`. Require both `--require-thinking` and
`--require-reasoning-content` on a new isolated 32-task run.

Record the EvalScope version, checkpoint, sampling options and output budget.
Run generated code in isolation. Keep no-thinking probes separate. Check the
paired Adapter's tools.vllm_evalscope report and retry truncations with enough
context, retaining the original results.

Keep the default reasoning-effort run and each supported override as separate
32-task reports. Record any non-truncated wrong answers individually. Use the
same sampling settings for Python and Rust comparisons and a separate parsed
tool-call probe. Never silently combine the best answers from several runs.
For GLM-4-32B-0414, retain the tokenizer's original template for the plain
text baseline. Pair Core's `examples/tool_chat_template_hermes.jinja` with
`--tool-call-parser hermes` for a separate tool run. Exercise auto, named
and required calls, both with the default and with parallel calls disabled.
Check the actual function name and typed arguments for each probe. Keep the
raw template and the alternate template scores separate.

When diagnosing a slow TP launch, time the interval between worker starts
before interpreting the shard loader timing. Upstream 0.36 resolves NUMA
binding before selecting concurrent spawn. Keep automatic binding for the
baseline and record both the resolved binding and the worker start method.
Do not credit a change in worker launch time to safetensors prefetch.

For IPC, disable fallback in the test, verify tensor references on every rank
and exercise the preloaded service with a real workload. Verify sibling exit
on both healthy and unresponsive workers within the upstream timeout.

When Core owns Qwen4, retain its registry, parser and execution path. Check
explicit INT8 PLE tables across nonadjacent shards with missing weights and
missing row scales as negative cases. For Mooncake, test multiple writers to
one slotted pull request, including one failed peer. Only release pages once
all writers are closed. Run the native cache planner over TP1/2/4/8 and check
compressed blocks and draft reservations on sync and async paths.

For 0.36, exercise the Core child-first weight finalizer. Verify every static
routing publication runs exactly once, after expert packing. Target and draft
may use different child-construction APIs. Test both with the native attention
policy. Resolve MiniMax DSpark and Qwen2 against the installed registry. Do
not transplant the old config source patch or mutate upstream functions.

Compare each PD evaluation's request count with transfers and retry logs.
Set the EvalScope request timeout above the expected decode time and record
the retry policy. Check failures in both worker logs and metric deltas. Count
retries separately from unique HumanEval tasks.

For Hy4, read the actual architecture, draft metadata and tensor index before
selecting a speculative method. Keep Preview MTP3 and standard VL DFly5 results
separate. The latter checkpoint has no next-token layers. Its slot-0 fusion
does not select the MTP or DFlash CLI method. Check the Core parallel validator
before enabling drafts on a PCP producer. Validate two eight-card nodes with
PCP8+EP8 DeepEP HT for prefill and DP8+EP8 DeepEP LL for decode. Include the
matching direct decode control, draft counters, real graph replay, transfer
bytes, external KV tokens, RDMA and a block-boundary prompt. A connector smoke
test or an HT-only run cannot qualify this pair.

When extending a local INT8 MoE profile, qualify the exact geometry, dtype and
device. Prefer a local vendor match. Require numerical comparisons on every
rank and a negative fallback case before reusing a global profile.
Qualification tables apply only after local selection. Never use a measured
shape to disable automatic TP layout selection. Distinguish a true vendor
miss from a returned plan incompatible with resident weights. Test an
automatic hit, a true miss and an incompatible hit on the same geometry.
For local channelwise W8A8 TP, validate the automatic M=1 MOE_C layout
and capture grid before shuffling. Leave mixed grids raw. Reuse the resident
plan for the whole batch only when AITER chooses both GEMM tiles from the
live row count internally. Recheck this contract when upgrading AITER.
Avoid per-forward provider lookups, splitting rows or raw fallback with
packed weights. Verify changed inputs, unsampled prefill sizes and reload
against a reference on each available architecture. Do not generalize this
contract to ASM, Triton, EP or other quantization formats without evidence.
Route v0.36 W4A8, W8A8 INT8 and channel FP8 lookups through
`moe/aiter_plans.py`. Use the quantization resolver to validate layouts and
the native query form only for consumers requiring the vendor dict ABI.
Do not add a selection cache to a model. Each quantization family has its own bounded LRU. Cache keys separate
process, device, provider, resolver, shape (including M), dtype and policy.
Keep graph fingerprints current when changing the common resolver.
For EP, ASM, Triton, W4A8 and FP8, key selection by live M. Keep automatic
and explicit policy entries independent. Count vendor queries across layers
and separate cold lookup, warm hits and eviction from synchronized eager and
graph timings. Include an unseen M such as 17. For qualified resident W8A8
MOE_C, require one intact batch and no new provider query on that input.
Test alternating formats at 256 and 257 shapes per format for two rounds.
Verify eviction within one full family leaves other families warm. INT8
retains immutable scalar metadata only. Verify fresh native dicts, mutations
by another layer and collection of additional vendor tensor attributes.
Keep routing tensors, weights, execution errors and graph state out of caches.
Keep numerical safety guards until changed-input replay and reference
comparisons pass on the affected configuration.


For Step-5, keep Core's text, VL and MTP registration. Check the exact
checkpoint tensor index, packed expert ranges, ignored BF16 layers and INT8
output-head scales after the wrapper's weight mapper. Do not infer whole-model
precision from the repository name. Run the paired Adapter step5-csa gate
before claiming the sparse path. Record BF16, E4M3FN and E4M3FNUZ separately.
Do not report a hardware generation the HCU does not implement. Verify
the official paged and decode kernels on the actual device, then validate
weight loading, graph replay, generation and MTP counts separately.

Before updating a PR, use the [v0.36 HCU review skill](../vllm-hcu-mr-review/SKILL.md). Keep its hardware checks aligned with this release.

Read [the release ownership and acceptance guide](../../docs/validation/hcu-release-upgrade.md) before porting model code.

Validate current official vLLM recipes and the HCU cookbook against the actual
checkpoint. Keep upstream CLI defaults. For GLM Loop, distinguish MXFP8 from
channel W4A8, test both TP and DP+EP, and check the actual frontend and MTP
limits. Any new tuning variable must respect the master switch. Do not change
vendor API names in Core. Run Adapter's `vllm-mooncake` PD and Store checks
before qualifying non-default connectors. Separate CPU Store, SSD, local PD
and two-node RDMA evidence.

Keep one release map for each active minor version. Derive CI paths and job
names from its release, including selector, candidate image, Dockerfile, runner
and tests. Leave archived measurement paths and checksums unchanged.
Run the dedicated `gfx938-cp2` and `gfx938-dp8` tiers only on allocated
two- and eight-card hosts. Report all ranks and require nonempty passing JUnit.
A selector pass does not imply hardware coverage.
For DeepEP DP8, select each rank's device and load the same vLLM general
plugins as serving before allocating the buffer. Keep both 1024 and 1025
tokens and test graph replay after the HT path. Record the native RDMA hint,
RocSHMEM heap bytes and device XDP capacity on allocation failures. The
Adapter owns capacity handling. Keep manual XDP overrides out of the default
test, check the original buffer size and verify the environment after init.

Keep the normal paired kernel installation. Check vLLM startup without
sgl_kernel metadata or imports on every supported architecture. Test both an
installed image and a clean isolated process. Distinguish device evidence from
mocked architecture tests. Do not remove SGLang's ABI pins.

For GLM-5.3 W4A8 test TP8, TP8 with MTP3 and DP8 with EP8, DeepEP low
latency and MTP3 separately. Do not combine TP8 with DP8 in a single-node
case. Test PCP8 with EP8 and high throughput separately. Check the selected
draft quantization, the real combine operation and both short and long
prefills. Follow the HCU sparse MLA policy below for both prefill and decode.
Prefer compatible upstream metadata APIs within the selected backend.

Prefer native Core ownership. For GLM-5.4 compare upstream PRs 77252 and 77220,
use the platform-selected DSA entry point and name local code HCU. Check for
native registration first, reject partial collisions and remove the bridge
when Core owns the checkpoint. Verify physical and effective layer counts,
shared weights, quantization exclusions, gates and separate MTP loading before
testing real W4A8 generation. Keep model registration separate from operator
selection. Use the common switches and backend configuration. Document the
exact Core, Adapter, Plugin, hardware and test commands together in both MRs.

For GLM Loop conditional generation, inspect the visual tensors and processor.
Preserve the engine architecture and use the shared GLM5 Next image processor
only on the Rust frontend. Keep explicit user overrides. For constrained image
tests limit video slots separately. Test multiple distinct images with identical
text via Adapter's `tools.vllm_image_probe`. Report text-only evaluation,
image preprocessing, visual question answering and video coverage separately.
For the GLM5 Next processor in Core 0.36 set `VLLM_USE_RUST_FRONTEND=1`
on both services. Check `--attention-backend FLASHMLA_SPARSE --kv-cache-dtype fp8_ds_mla`
with a paired Adapter that exposes `forward_packed_bank`. Exercise the target
and draft, separate page tables and physical page strides for the prefix and
window, and graph replay after changing both index sets. Compare the merged
output with one FP32 softmax over both banks. Exercise the master switch and
the older per-tensor path separately. In a PCP run check replicated decode,
the indexer and the cache gather even on a rank with no active query rows.
Register backported eager backbones through `graph_defaults` only while
the plugin owns them. Leave the explicit opt-out and graph mode to Core.
Confirm PCP high-throughput dispatch sees breakable PIECEWISE at runtime
without exporting a graph override. If Core rejects multimodal PCP, record
that limitation and keep text-only PCP separate from multimodal DP tests.
Run the following from the paired Adapter checkout against the same service.
Keep generation settings and text identical across all six requests.

```bash
python -m tools.vllm_image_probe --model "$MODEL" --sizes 224 448
```

Inspect the actual visual input tensor before changing normalization or
channel order. Compare it with the checkpoint's processor metadata and the
reference processor on the same pixels. To isolate preprocessing, launch
the v0.36 Rust renderer in a separate terminal. The model type override
belongs only to this standalone renderer. Never pass it to the engine.

```bash
MODEL=/llm-models-qua/GLM-5.4-Channel-INT4-w4a8
RS="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/vllm/vllm-rs"
"$RS" render "$MODEL" --hf-overrides '{"model_type":"glm5_next"}' --host 127.0.0.1 --port 27689
```

From the Plugin repository, check RGB and patterned inputs at 224, 448 and
896 pixels and both orientations of 224 × 448. Require BF16 equality, matching
grid geometry and exactly one contiguous run of the checkpoint's image token
at the declared offset. Equal token counts on transposed grids cannot prove
correct patch order. Preserve the 224 and 448 answer gates independently.

```bash
python tools/diagnostics/check_glm_image_render.py --model /llm-models-qua/GLM-5.4-Channel-INT4-w4a8 --port 27689
```

Keep this diagnostic outside graph
capture. Record the observed answer labels, prompt token counts and finish
reasons by size. If the video warmup exceeds memory, use
`--limit-mm-per-prompt '{"image":1,"video":0}'` for the image test only.
Do not change the general multimodal defaults. Recheck tool calls independently
when the Rust frontend warns that a Python option has no effect.

If rendering matches but the answers fail, compare the input to the first
decoder layer with the vision tower output and the checkpoint's text
embeddings at the actual placeholder indices. Check all three MRoPE axes
against the image grid. Use eager mode without prefix caching for hooks,
then remove the hooks and repeat the original graph test. Preserve each
resolution's failures even when every intermediate tensor agrees.

For GLM Loop, check for the installed AITER persistent metadata API before
selecting the metadata builder. The local D576 path keeps the upstream common
metadata and page mapping. Validate empty rows, discontiguous pages, FP8 scales,
both attention banks and changed-input graph replay. Require separate engine
metrics for the graph mode actually used, including automatic downgrades.
For later cycles, compare the merged output against one FP32 softmax over
the prefix and window together. Vary the physical page strides and scales
independently, then change the logical indices, page table and sequence
lengths after capture. Do not infer a fused kernel capability from an
unrelated platform's architecture predicate.

Use the Adapter's `FP8_KV_DTYPE` map for GLM Loop device tests. Record query
and KV formats independently. On 0.36 the fused MLA writer converts to E4M3
even with E5M2 KV requested. Reuse Core's materialized norm and RoPE outputs
with the Adapter E5M2 writer for that format only. Check raw cache bytes
including a value outside E4M3 range, padded slots, changed pages and scales.
With custom ops disabled reject unsupported E5M2 instead of relabeling bytes.
Run `tests/vllm036/test_glm_loop_sparse_hcu.py` on each card family and
report model accuracy separately from the kernel and graph checks.

Before declaring that a checkpoint cannot fit a node, sum tensor bytes from
safetensors headers. Separate expert and replicated weights, metadata, staging,
KV, communication buffers and graph pools. Record the method actually selected.
For channel W4A8, the INT8 fallback doubles expert storage. Check packed
DeepGEMM via the common MoE selector and a supported EP topology. Measure per-rank
peak, startup, an actual request and draft acceptance. Report automatic graph
downgrades separately. Never infer runtime capacity from the on-disk size alone.

Schedule independent suites and model checks concurrently across all allocated
idle HCUs. Use all eight devices on each fully available and authorized node.
Confirm host processes, physical IDs, memory, utilization and container visibility
before each assignment. Respect the approved subset on shared nodes and expand
only when authorized and the remaining devices are free. Keep node names and
addresses in local job records. Track devices, ports, process IDs and results by
revision. Refill freed slots with the next applicable case. Stagger compilation
or model loading when CPU, host memory or shared storage limits concurrency.
Keep scheduling masks out of ordinary serve examples.

Compare native dense projections against Adapter's `--linear-backend boltops`
(`--gemm-backend boltops` is an alias). Keep MoE and quantization dispatch
independent. Check actual execution, dynamic full-graph tracing and changed
inputs on replay. Verify default extensible KV growth through first decode.
Run the MiniMax BoltOps registration test before other imports in its own
interpreter. Preserve each case in the combined JUnit report and fail the
tier on any missing, skipped, errored or failed group.

Build the Plugin in a fresh staging directory. Verify the installed Python file set
and bytes before running device or portable tests. Never reuse a stale build/lib.
Keep native prefill metadata, typed token writes and compressor projections on
0.36. Use compile_factors for graph identity. Test explicit PCP opt-in, master
rollback and native model ownership separately. Classify gfx938-only tests in
both the marker and runner selection, and reject skipped device results.

Keep the dense FA2 replay matrix in both device tiers. Test single-token Q
and K independently, BF16 and FP16, both cache layouts and changed lengths
at constant token count. Compare fresh outputs with an FP32 reference. The
DTK 2.8.4 workaround belongs only in the shared dense inference call. Leave
public eager dispatch, other wheels and paged decode unchanged. Recheck the
original vendor API separately when upgrading DTK and remove the workaround
once its wrapper captures both one-token cases without a host read.

For local FlashMLA check both the fused MSA entry and the split page expansion
plus sparse prefill path. Verify changed page tables and prefix bounds in captured
DeepGEMM H16 calls. A module named paged_mqa_logits may expose only
fp8_fp4_paged_mqa_logits. Keep that ABI mapping in deepgemm_api and respect the
configured backend and operator switch. BoltOps GEMM validation belongs to the
Adapter L1 matrix. Do not infer model dispatch or latency from a kernel check.


Build `adapter_extension/`. Pin Core to `770a0d5eab903ce8c34f7fd24334cb190dabae94`.
Run the current `tests/vllm036` suite through `tools/run_v036_ci.py`. Validate the actual release in installed subprocesses, compare the
workflow checkout with version.py and keep all existing JUnit and authorization
checks. For channel INT8 indexer weights, exercise the actual Core reader for each
entry point, including multimodal wrappers and draft loaders. Detect the local
BF16 destination and CT scheme at Core model creation. Never add reader
class allowlists. Test an unregistered reader and preserve native handlers.
Pair WK and its
scale before child grouping. Use Core's mapper for rule lookup and leave the
stream in checkpoint names. Cover both arrival orders, interleaved vision
weights, native scale ownership, ignored projections and split reloads.
Verify W4A8 and W8A8 checkpoints independently with real tensors. Keep the
packed KV layout decision in Adapter and record whole-model results separately.

For every upgrade, derive the full three-part release from trusted Core
metadata and check it against the release test map. Keep the approved Daily
and release repositories in that map and compare the Daily path with Adapter
`ci/line_card.json`. Read the registry from `HARBOR_SITE`. Never hardcode a tag,
date, digest or version-specific override key in the workflow. Test a different
release and repository before merging. A trusted manual candidate takes priority
over the release-specific digest override. When both are absent, resolve the
versioned Daily tag once per run on the internal image builder. Require the
same immutable digest on both devices. Do not check out PR code or expose
credentials during lookup. Fail on malformed overrides or a failed lookup.
Record the digest as run evidence only. Repeat resolution on the next run.
Report source checks, independent wheel runs and hosted HCU jobs separately. Check that the
default branch contains the PR workflow and that a reviewed image digest is available before
counting hosted coverage. A missing or skipped device job provides no hardware evidence.
Keep the ordinary vLLM startup check independent of the optional kernel package. For the
full CI image, check both `sgl_kernel/native_ops` and `sgl_kernel/hisparse_private` against
RECORD and inspect each binary for gfx936 and gfx938. Run the large-union HiSparse cases with
the paired wheel. A successful small-cache test alone does not exercise the private resolver.
Use a complete Linux checkout for installed tiers. Before installing, validate the root and
extension READMEs, root setup.py, artifact loader and GLM4 recipe for portable tests. Include
`tests/models/hy_v4/test_flash_dfly_expanded_query.py` in both gfx936 and gfx938 device
and qualification runs. Reject a partial archive and retain its failure separately on retry.
For mixed compressed-tensors checkpoints, share the per-group format predicate across method
selection and indexer loading. Test scale-first and weight-first reloads, a real scale owner
and the custom-op switch. Apply the [CT expert rules](#compressed-tensors-experts)
under both DeepEP modes.
For INT8 test the compressed-tensors consumer with explicit aiter, verify that auto still reaches Core, then replay changed inputs and reloaded weights. Record eager, graph and official Triton errors independently.
On 0.36 prefer the native SHUFFLE-aware paged MQA dispatcher when both page sizes agree with the writer. Test 32 and 64 pools per page, partially supported legacy ABIs, and real prefill and decode separately. Confirm NUMA policy, KV growth and AWQ execution in engine logs.
### vLLM serve 参数与 CUDA Graph 验收

日常服务从 `vllm serve /models/Qwen3-8B` 开始。四卡用 `vllm serve /models/Qwen3-8B -tp 4`。自动适配上下文只加 `--max-model-len -1`。服务端通过已安装包的入口自动发现，不设置 `HCU_ADAPTER_HOST` 或 `VLLM_PLUGINS`，也不要求用户先运行 unset。检查实际选中的平台、注册的扩展和执行后端。若自动发现失败，修复打包或注册。隔离单测使用的变量不得泄漏到服务命令。文档先给最短启动命令，CI 复现参数和历史故障命令另列。

优先 BF16 计算。模型和引擎默认已选 BF16 时省略 --dtype。运行时检查引擎配置的 dtype 和 kv_cache_dtype 两个独立字段。gfx92a、gfx938、gfx946 用 fp8_e4m3，gfx928、gfx936 用 fp8_e5m2，支持打包缓存的 MLA 模型另测 fp8_ds_mla。AWQ 权重和 INT8 MoE 均需单独确认实际计算精度，保留已有 FP16 回归。动态 W8A8 参考官方 TritonExperts 的 INT8 分支，核对两次 GEMM 的 BF16 舍入和模型输出精度。

PP2 + MTP3 单独运行，保持默认图模式。核对两阶段 worker、SpeculativeConfig、/metrics 中的草稿数、接受数与三个位置的计数。分别记录 PCP2 + EP + MTP3 和 DCP2 + EP + MTP3。禁止用纯 PP 的结果替代复合策略。启动后的短回答不能替代 32 题并发回归。

验证时记录当前 Python 与 vllm 入口所在环境、安装的两仓版本和实际命中路径，禁止从 PATH 借用另一版本的 CLI。默认启动先做真实请求，再单独测有显存上限的边界条件。从新终端复验，既查 CLI 位置也查包导入来源，防止镜像的 PYTHONPATH 遮蔽本地 wheel。并发测试隔离各自的打包目录。

v0.36 的 Qwen4 QSA 从官方 qsa_indexer 取得元数据和缓存，沿用 get_kv_cache_config 的 manager_config，仅替换必要的 spec。图调度分别验按解码宽度和按 token 数索引的路径。HCU FP8 KV 匹配复用 Adapter 的 FP8_KV_DTYPE。架构匹配后还要检查本地算子可用性。配置测试、设备测试、模型精度分开记录。

Qwen4 QSA 优先用 Core 的 `--attention-config.hisparse_config.auto_total_host_mem_gib`。
沿用 Core 分页、预填充和换入管理。旧 `hcu_qwen4_hisparse` 仅供兼容，不同时启用。
HCU 选点已展开，物理行号已计入页间填充。用非零偏移和非紧凑页复测，禁止二次展开或重复计算填充。
对照相同权重、TP、KV 精度的开关两组。短请求和 HumanEval 通过后仍需另验主机换入字节、长上下文与 MTP。

Qwen4 W8A8 先核对 Core 加载后的 `text_config.layer_types` 和 `indexer_n_heads`。
正式架构 `Qwen4MoeForConditionalGeneration` 沿用 Core 的 Qwen4Exp 实现。
用真实主注意力 builder 复测，长度取自 raw indexer，KV 页地址取自主层。
分别验长预填充、混合批后缀、目标 FULL 和草稿图。
`VLLM_HCU_USE_CUSTOM_OPS=0` 后移除显式 HiSparse 配置并重启。两者冲突时应报错，
避免把驻留描述符当成完整设备 KV。关闭总控和草稿层均保留每组 8 个查询头。
gfx936 单卡显式 E5M2 驻留卸载时，整批放不下但混合批的长预填充后缀整体可容纳，
才能单独暂存后缀。保持一次读取的行数，24 头 1024 行拆成两次 512 行会改变结果。
超预算、捕图、草稿、动态验证或上下文并行均保留原有读取方式。
用 `tests/vllm036/test_qwen4_{graph_dispatch,mixed_prefill}.py` 测分派，
再用 `tests/vllm036/test_qwen4_hisparse_hcu.py` 对比实际 FP8 读取与全设备结果。
HiSparse 在捕图前同时绑定驻留解析和紧凑搬运算子。保留 Core 可承载的几何；
仅当 Adapter 已选私有解析器且配套搬运可用时才使用同一套实现。
分别测试冷缺页、命中、重写、捕图及改变输入后的重放，并记录实际载入的算子来源。
验收服务另查 FULL 和 PIECEWISE 实际执行、热前缀与真实主机页搬运。
投机解码按真实选点宽度和最大并集核算设备容量。只有 Core 明确拒绝该几何、
总控开启且配套算子已验证时，才在当前索引组内切换实现。计划和失效仍归 Core。
覆盖最大无重叠并集，回放时改变有效行数和选点，逐字节核对换入数据及无效行。
将不依赖 KV 精度的 Core 回放用例放在 `tests/vllm036/test_core_hisparse_hcu.py`，
同时纳入 gfx936 和 gfx938 设备测试。单独保留 gfx936 的 E5M2 读取用例。
用字节行验证搬运只能证明驻留与回放正确，不能据此判定整模精度或服务换入通过。
按当前 Core 的采集间隔跑足解码步数，再核对同一服务的缺页与主机到设备字节增量。
区分预留容量、前缀命中和真实换入。强制长度的压测与自然停止的精度评测分开记录。

Qwen4 W4A8、W8A8 的 Python 和 Rust 前端分别记录完整的 HumanEval 轮次。
同一题分数变化时，先对齐用户提示、采样参数、模型、KV、MTP 和并发数。
区分超长截断、EOS 前代码块未闭合、判题提取错误和代码断言失败。保留原始分数，
不可修补生成文本再计分，也不可跨轮拼分。另开窗口，先逐题，再对同一题并发重放。
使用独立缓存盐并核对实际返回的 token ID、首处分歧、结束原因和候选对数概率。
不要在报告中输出思考正文。客户端并发不证明同批调度。只有核对 Worker 的实际
批次和开关后才能报告批次不变性，普通服务保持官方默认配置。

Qwen3.8 Flash Next 与 Qwen4 复用同一套分页 QSA。先用 BF16 索引 Q、压缩 K
和压缩页表调用 `qsa_paged_select_tokens_func`。2048/4 配置输出 int32 的
`[M, 2051]`。固定同分顺序的专项才设 `deterministic=True`。主注意力使用自己的
BF16 Q、主 K/V 和主页表，把上述索引原样作为第四个参数传给
`sparse_gqa_paged_attn_func` 或 `sparse_gqa_paged_attn_fp8_func`。
FP8 读路径分别传入同设备、单元素 FP32 的 K 和 V 缩放张量。设备 CI 运行
`test_paged_selector_feeds_both_readers`。服务另验实际选点和读取调用，
区分视觉、文本和草稿层，避免仅凭后端名称或视觉 FA 判定文本路径。
BF16 主缓存读取复用 Adapter 的 `SUPPORTED_HCU_ARCHES`，不按已实测的卡型缩小范围。
必须检查本地原生符号、总开关和输入布局。每种卡型分别验证每组 8、12 个查询头，
维度 256，至少 512 行时使用匹配的本地读接口。其他形状和缺失接口走 Core。
gfx936 的 BF16 选点沿用 Core。gfx938 在满足形状约束时可使用本地选点。
设置 `VLLM_HCU_USE_CUSTOM_OPS=0` 后，BF16 选点和读取都须回到 Core。
FP8 必需的读取接口仍保留。关闭总控时，预热和捕图均应保留原始头数和完整索引宽度。
用短序列和长预填充检查开、关、再开启时的裁剪和补头，分别断言索引宽度与头数。
先命中本地路径再关闭开关，验证已缓存的函数也不会绕过开关。服务需重启后重新捕图。
W8A8 的 PLE 可能只在父配置的 compressed-tensors 规则里声明 INT8。
按实际表前缀和分片名调用 Core 的 `get_scheme_dict`，覆盖不含表名字面量的正则、
128 个分片、忽略规则和部分匹配。不能根据 Linear 通配规则推断嵌入表格式。
在没有当前 vLLM 配置的上下文中重载已构建的表。将权重和逐行缩放分组，
正序和逆序都须成功。缺少任一组时在最外层加载结束时拒绝。

AITER 普通 AllReduce 由总控和算子开关共同控制。选用时默认分发上限为 8 MiB，显式配置优先。不要改写全局环境、融合算子或 IPC 缓冲区大小。双卡分别跑 Adapter 仓的以下两条专项命令，核对阈值两侧、通信结果和改变输入后的图重放。记录延时和拓扑，不能由一组测量推断所有卡型的最优值。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 -m tools.vllm_ar_probe
HCU_AITER_AR=1 python -m torch.distributed.run --standalone --nproc_per_node=2 -m tools.vllm_ar_probe --adapter
```

1. 先看目标版本 `vllm serve --help` 和已安装代码。使用官方 CLI、官方键名及默认值。只为模型契约、设备分配、复现或验证目标加参数，并在 MR 标明原因。TP=1 省略 TP。TP=4 在已分配的前四张卡上用 `-tp 4`，不再附加可见卡变量。仅共享节点指定非默认卡、隔离测试或调度器要求时显式限制设备。CI 的回环地址、端口、模型名、上下文和并发上限只用于测试。
2. 不默认添加 `--trust-remote-code`、`--dtype`、`--enable-prefix-caching`、`--compilation-config`、`--enforce-eager` 或固定 KV 预算。扩容测试禁止固定 KV 容量。专项验证才显式选择后端、KV 类型和并行策略。已有参数能表达的意图不再加私有变量。自定义优化必须尊重 `VLLM_HCU_USE_CUSTOM_OPS` 与单算子禁用设置。
3. 每个主要模型族先走默认图模式，再用相同权重、输入、预算、并行度做 eager 对照。Adapter 仓库运行 `python -m tools.vllm_model_suite --compare-graphs --manifest tests/manifests/vllm_frontends_v036.json --model-root /llm-models-2 --out results/graphs`。默认进程仅加官方 `--cudagraph-metrics` 采集证据。短预填充、解码、变更输入和长请求都要测。核对捕获完成、实际运行模式、FULL/PIECEWISE 调度计数和输出。降级、仅完成捕获、超时或缺少指标均须单列，不得计为双模式通过。统计反映调度次数，不能当作底层 HIP 图 launch 次数。
4. MR 分开列出实际运行命令、硬件、两仓提交、对应结果与限制。HumanEval 32 题保留题号级记录，分数变化必须回查。算子图重放、模型图调度、端到端精度是三种独立证据。
5. `--max-model-len -1` 和 `auto` 由官方做容量适配。普通启动可省略长度。专项验证分别覆盖完整上下文可容纳、受限 KV 池缩短、可扩展 KV 预热后二次计算。核对引擎决策、`/v1/models` 的最终正整数和长请求。用 Adapter 的 `python -m tools.vllm_model_suite --manifest tests/manifests/vllm_autofit_v036.json --model-root /models --out results/autofit`，只在缩短用例中单独施加 2 GiB KV 上限。
6. 面向用户的命令优先使用 `--max-model-len -1`。即使开启自动适配，也要排查固定 KV 字节数、过小的 HiSparse 主机预算等间接上限。普通命令省略压力测试参数。启用 HiSparse 时按实际 KV 格式、并行布局和目标并发核算主机预算，比较开启前后的自动长度。若能容纳模型上限，优先验证完整窗口。自动适配不可用时再给出实测最大可用长度和限制原因。分别报告模型上限、服务上报长度和实际成功的最长输入。

### Kernel and loader checks on 0.36

- Read the installed implementation before changing a constructor digest. Compare shared expert policy, EPLB placement, MTP allocation and names captured by the constructor against the pinned upstream version. Retain the source guard for future changes.
- Let the upstream DSpark dispatcher handle active AKR layers. For gfx938, qualify Q and every byte of KV, including padding, partially filled pages and graph replay. Check blocks of 32 and 64 with the installed `_C`. A different FMA schedule must keep native dispatch.
- For C4 block-flat logits the 0.36 Triton call takes six arguments. Reserve both the radix scratch and the logits through the official workspace API. Use the vendor's grouped GEMM defaults if the optional W8A8 mode selector is absent. Do not swallow missing dependencies within the selector.
- Validate INT8 selection and conversion through the compressed-tensors consumer. The Core oracle must remain unmodified. Compare sharded export with the native stride-aware saver and check that live pointers and strides survive reload.
- Count all device and portable failures before and after a change. Re-run focused failures and the whole tier separately. Keep hardware, installed pair, upstream commit, command and raw results with each report.

### Carrying a release forward

Start with the pinned upstream tree. Check imports, renamed symbols, dispatch signatures and constructors before changing patches. Follow each move through the public consumer and its tests. In 0.36 preload moved to `vllm.preload`, IPC loading to `ipc_weight_cache_loader`, and KV planning uses groups with per-layer specs. Review cache allocation, transport and layout together. Avoid aliases for removed spec classes and blind updates of source hashes.

Record the baseline and the new run separately for source, portable, device and device-gfx938. Use independent environments and checkouts when overlapping tiers because the installed tiers rebuild the package. Preserve failure details even if a later phase cannot collect. Run each failed node after repair and repeat the full tier before reporting success.

Run hardware modules in a fresh interpreter as well as in the suite when they
construct a real `VllmConfig`. Activate `load_general_plugins()` before patching
the selected CustomOps and creating that config. A preceding module may have
already activated mHC in a serial run. Keep the platform health checks enabled
when splitting tests across cards. Reproduce the gfx938 shared FP8 dispatch
case alone with `python -m pytest -q tests/vllm036/gfx938/test_shared_act_quant_dispatch_hcu.py`
in the installed device test environment. Both disabled operators and a
post-install dispatch change must retain the unfused path.

For independent device tests use the [multi-card CI commands](../../docs/validation/hcu-release-upgrade.md#多卡并行执行设备测试).
Set `--device-workers` to the confirmed allocation, up to eight. Honor the
scheduler's visibility mask and any reserved cards. Inspect each worker's
device and collected cases, then compare the merged JUnit with the serial
inventory for the same optional inputs. Keep qualification and distributed
tests separate. Report per-rank coverage without counting repeated validation
or the dedicated qualification subset as additional device cases.

For a cancelled single-card job, check the last file start, completed
file durations, and the runner allocation. Preserve fresh processes for
import and Graph contracts. A partial progress line cannot replace a
validated JUnit report. Check the timeout on the trusted workflow ref,
including the parent job that waits for both device jobs.

For V4.1 CT W4A8, resolve MegaMoE through `native_w4a8_provider()` and expert projections through `ct_w4a8_runtime.get_ops()`. Check the installed `deepgemm.mega` ABI and the tiled gate/up scales separately from standalone HIPC projections. The contiguous GEMM requires 128-row expert tiles and `hipc_channel_scale`. Keep the original channel scales for MegaMoE, which applies its own conversion.

Check collection as well as execution. Every test module under `tests/vllm036/gfx936` or `gfx938` needs a hardware marker and must appear once in its own device tier. Run `python -m unittest discover -s tests/ci -p test_v036_gpu_classification.py` and inspect `python -I tools/run_v036_ci.py --tier device-gfx938 --list`. Repeat with `DSV41_W4A8_CHECKPOINT` set to the verified checkpoint directory for real projection coverage. Track W4A8 staging, LightOP expert projections, HY4 gated output and full-model MegaMoE separately. A DeepGEMM service run alone cannot establish MegaMoE coverage.

Run the shared V4.1 W4A8 staging and projection tests on gfx936 and gfx938. Distinguish standard weights from checkpoints with additional INT8 output projections. An isolated projection test may use either variant. Both ends of a PD deployment must use the same variant and verified shards. Keep channel-FP8 model tests on gfx938.

Check both contiguous high-throughput projections and masked low-latency projections with LightOP. For the masked path compare only live rows and include empty, partial and full experts. This checks the local compute kernels. Verify DeepEP dispatch and combine on the distributed path separately.

Keep the HIPC layout decision in the shared DeepGEMM binding. On gfx936, a capacity hint of 128 for four experts selected mode 1070, which requires the same storage viewed as `[E,N,K/2]`. Other configurations can need N32. Run both cases with and without the optional small-batch heuristic. Preserve five-argument providers without retrying a failed kernel.

On an idle, reserved node with eight peer-connected HCUs of the same architecture, run `python -I tools/run_v036_ci.py --tier w4a8-megamoe-ep8 --junit ep8.xml`. The ranks must enter the same IPC collectives in the same order. Check all eight reports. This exercises 384 synthetic experts, three different batches and two-slot reuse. Record full-model routing, graph replay and two-node Mooncake separately.

Cross-check Python and Rust using matching weights, backend, prompt IDs and decoding parameters. Verify the actual frontend, HTTP response, model identity and output quality. Record skipped devices, per-case failures and command lines in the existing two PRs. A successful arithmetic response alone does not qualify a model.

Run CI selection self-tests before source, portable and native tiers. A marked
case in a mixed file needs both its architecture lane and its pytest marker.
Record skips, selection errors and unavailable devices separately.
For FlashAttention verify both head/sequence layouts on a changed-input graph.
Keep Core's GDN checkpoint and non-unit beta paths. When evaluating AITER, check
the routed expert class reported by every layer and repeat with custom ops off.
For PCP use an MLA model on MRV2. For GQA DCP check TP divisibility, KV head
replication and the DCP size before reserving devices. Record actual MTP
acceptance separately from an ordinary EP startup. Follow the command examples
in the paired adapter's docs/frameworks/vllm-ci-gates.md.

MiMo-V2-Flash Channel INT8 on BW1000: trace `TRITON_ATTN_DIFFKV` via the
Core registry even when the outer command names `FLASH_ATTN`. Do not change
the global platform FP8 default. For E5M2 both the packed writer and reader
must view the same bytes as E5M2, keep Q unquantized and propagate the Core
V width. Verify separate K/V scales, prefix reuse, MTP3 and Graph replay;
check `tests/vllm036/test_bw1000_diffkv.py` before the full service run.
Earlier isolated Core edits do not qualify the Plugin implementation.
With the Plugin on the 1216 image, TP8/EP8 and MTP3 returned 42 and scored
96/100 on HumanEval 0–99 (no request errors or truncation), matching the
same-image isolated Core run in score, not in failed IDs. The older 1215
run scored 98/100. Record AITER unsupported-layout fallbacks separately.

Qwen3.8-Flash-Next Channel INT8 on BW1000: check *every* split PLE shard for
the same static symmetric channel INT8 scheme and `int-quantized` format before
selecting per-row scales. Preserve FP8 and explicit dtype paths. Run
`tests/vllm036/test_bw1000_ple.py` and inspect actual checkpoint scales.

For its TP4 MTP3 path, verify gathered `fc_hidden` on the default compressed
tensors Triton kernel. Project a matrix of token × HC rows and restore the
branch axis; never truncate or broadcast a dropped branch. Run
`tests/vllm036/test_bw1000_mtp.py`, then verify compiled service and generation.
Do not enable the separate TP2 IPC quantizer. The legacy fine-grained prefix
flag maps to `--enable-mamba-shared-prefix-checkpoint` on 0.33; record both
argv forms, keeping the 64-token match unit and prefix caching enabled.
With both PLE and MTP changes, BW1000 TP4 served real chat and scored
99/100 on HumanEval 0–99 (1215 reference: 100/100). Task 32 failed with
a normal stop. No requests failed and no outputs hit the token limit.

For DeepSeek-R1-W4A8-V2_6 on nmz gfx938 or 811 BW1000 gfx936, read
[the combined qualification and checkpoint-scale MOE_C bridge](references/r1-w4a8-gfx936-ep8.md).
Keep the nmz E4M3/expert-TP and 811 E5M2/EP8 commands and evidence separate.
Do not pass normalized x16 scales into the legacy native ABI or remove AITER's
generic W4A8/EP router guards. Keep unmatched hosts on the existing prepared API.

For the dense DeepSeek-R1-Distill-Llama-70B W8A8 TP2 port, read
[clean-Core qualification](references/deepseek-llama70b-w8a8-clean-core.md).
Qualify the existing E4M3 provider at the model's local 32-Q/4-KV/head-128
geometry; do not introduce MoE/MLA providers or carry unrelated model commits.

## K100_AI fallback on vLLM 0.33

Port the 0.28 `VLLM_HCU_USE_CUSTOM_OPS=0` startup policy, not its platform
class. Use `optional_custom_ops_allowed()` before optional probes, packing
and publication; keep `custom_ops_enabled()` for explicit master opt-ins.
Preserve the actual worker variable and normalized compilation factors.
Keep mandatory ABI providers and explicit MoE backends outside the switch.
See `adapter_extension/README.md` for scope. Compare fresh default/OFF
processes with identical inputs on the target hardware; record startup and
accuracy separately from CPU routing checks.

## Serial model queue and handoff

For the shared nmz20 two-card queue, handle one model per Codex conversation.
After hardware acceptance, make the model's local commit, update this Skill
with the reusable finding in a separate local change, and open a fresh Codex
conversation for the next eligible model. The
[serial model handoff](references/serial-model-handoff.md) lists the reusable
launch evidence and what to carry into the new conversation.

## Preload is a prerequisite for model adaptation

This project runs **vLLM 0.33**. A vLLM 0.28 Cookbook recipe is a source
for the deployment profile. Resolve every flag and interface against
the installed 0.33 runtime before using it.

Before adapting a model, follow the [weight preload workflow](references/weight-preload.md)
and establish strict IPC on the current 0.33 stack. Use an already-supported
small checkpoint if the target cannot yet load. Show a real request and an
engine-only restart that reuses the same live producer, with fallback disabled.
Reuse matching evidence only after verifying the stack and the live cache identity.

Then bring up the target's own preload path before broader model changes.
If a target-specific load or initialization problem blocks IPC, fix only the
preload prerequisite first. Require the target's own strict IPC request and
restart before proceeding with broader adaptation. Once established, use
preload for every model-adaptation service run and restart. Keep compatible
producers alive, rebuild affected caches when their weight contract changes,
and stop the adaptation loop if strict IPC cannot be restored. A disk-loaded
reference run is separate evidence.

Use the requested release, tag or commit; resolve it to an immutable SHA.
Read the target branch's README and `adapter_extension/README.md` first.
For v0.33, `adapter_extension` is the production project; repository-root
`vllm_hcu` is a legacy reference and must not be built as this release.

For QwQ-32B dense ports, read [NN/LightOp and scoring contracts](references/qwq32b-nn-lightop-v033.md). Keep official TP loading and compiled RMS ownership.

For Qwen4 GPTQ W4A8 on BW1000, read [QSA host-backed decode](references/qwen4-hisparse-v033.md) before enabling HiSparse. Verify actual host gathers, graph replay and cache memory cost.

For coinstalled V4 mixed SlimQuant and Channel-FP8 providers, read
[shared registration and dispatch checks](references/dsv4-coactivation.md).
Do not register competing model wrappers or runner factories.

## Hy3 Channel INT8 EP8

For Hy3-Channel-INT8-w8a8, read [Hy3 EP8 ownership and fallback](references/hy3-int8-ep8.md).
Do not generalize the EP2 native plan or describe the AITER backend label as proof
of native execution. Retain failed component evidence alongside model results.

## DeepSeek-V4-Flash Channel INT8

The gfx936 baseline covers EP8/top6/clamp10. Treat these dimensions as a
regression case. Retain the explicit clamped Triton plan and fail
before native launch if that plan is unavailable; do not use an unclamped
fallback. `tests/vllm036/gfx936/test_deepseek_v4_int8_bw1000_hcu.py` exercises the
same six local EP cases and eighteen changing-route Graph replays as gfx938.
The 2026-12-12 gfx936 original-command startup, main/MTP Graph and both actual
64-client waves passed. Complete HumanEval scored161/164, with zero request
errors and two30000-token truncations; its strict all-stop audit remains failed.
The user accepted the measured accuracy for submission, not a clean audit.
See [current commands, results and Core dependencies](references/deepseek-v4-flash-int8-qualification.md).

For the DeepSeek-V4-Flash channel INT8 candidate, read
[top6/clamp10 and scale-loading boundaries](references/deepseek-v4-flash-int8.md).
CPU admission and scale-name checks do not qualify its sparse MLA, Graph or MTP
execution. Keep its real-weight serving and full-evaluation gates separate.

## vLLM 0.33 MiniMax / GLM 迁移案例

迁移 MiniMax-M3、MiniMax-M2.5 Channel INT8 或 GLM-5.3 Channel FP8 时，先读
[已验证模型的迁移方法与边界](references/validated-model-ports-v033.md)。
其中区分官方复用、双仓差量、后端 fallback 和历史精度证据，避免重复开发或扩大验收结论。

### 草稿模型与多模态复测

- 启动前核对主干与草稿的实际权重。配置声明的预测层数不能证明分片包含草稿。
  复用 Core 的名称映射与加载回执。完整加载时逐层核对，不能把共享词嵌入和输出头
  算作草稿层。分批热更新不能按单批做全量判定。整层覆盖不代表所有分片都已加载。
- MiniMax M3 只有主干时先测无投机基线。外置 EAGLE3 用独立的配置与权重，
  单独记录版本和校验值。不要套用其他模型的草稿或把 EAGLE3 计为 MTP。
  同一请求窗口核对草稿数、分位置接受数、实际输出与主干及草稿的图模式。
- 用跨页的多组数字和交换选项的明暗色图对照，分别改变 KV 精度、前缀缓存和思考模式。
  记录原始失败样本与新增对照，不用替换提示词后的结果覆盖旧失败。
- 预检实际服务进程使用的包、解释器与编译缓存。先检查 Triton 和 Inductor 缓存所在挂载
  的执行权限，避免把动态库写入 noexec 文件系统。无需调整容器挂载或给服务增加常驻参数。
- 单独重建 Python 包并复用镜像原生库时，不要拿 Git SHA 充当配套原生库的构建戳。
  用提交、归档和 wheel 内容核实来源，再按 METADATA 检查当前生效的依赖及版本。
  若镜像 PYTHONPATH 将系统包置于隔离包之前，在独立 shell 清除此覆盖后复查
  实际导入路径和 vllm 入口解释器。不要仅凭 pip 安装成功判定切换完成。

## Choose an owner before carrying a patch

For V4 DeepEP auto transport and the Core breakable Graph boundary, read
[transport ownership and gates](references/dsv4-deepep-auto-v033.md).
Retain the official capture descriptors and the shared-expert replay lifetime.

For V4 Pro mixed W4A8 on two HCU nodes, check the installed provider against
the checkpoint before adapting any cookbook command. The current Pro route
uses TP16 with local BoltOps experts and Core DSpark. Keep the target and
draft graph records separate. Check the real prefill and decode dispatches
after capture. A draft limited to FULL decode does not certify or invalidate
the target's piecewise path. Keep user graph settings and the global switch
authoritative. Exercise the Core default, explicit opt-out and eager separately.

For V4 Pro TP16 on two nodes, compare the current cookbook with the
installed communication library. Check `NCCL_GRAPH_MIXING_SUPPORT=1`
on both ranks' launch environments when mixing captured and uncaptured
collectives on this stack. Keep it scoped to the validated recipe. Check
staggered prompts, eight concurrent requests and a full accuracy window.
Capture completion and short arithmetic alone cannot establish correctness.
If generation degrades, compare V4 ragged decode with Core's standalone
inverse RoPE before changing expert selection or speculation.

For hybrid KV groups, record the final API length and the tightest rank's
post-warmup cache size. A physical block count spans several block sizes.
Compare chunked prefill budgets under the same graph settings and check a
cold long request before claiming support for a context length.

Before invoking packed expert kernels, verify whether the sorter can index
Core's padding sentinel safely. For sorters that require valid IDs, share
`prepare_packed_provider_inputs` at the provider boundary. Preserve active
routes and weights, assign unique unused IDs to padding, and zero fully
inactive hidden rows. Keep Core padding enabled. Replay the same graph with
all-padding, partial and valid rows. Retain a real service test with draft
decoding and the normal capture range. A reduced capture cap or a mocked
expert does not cover large batches, padding changes or actual kernel safety.

For V4 mixed SlimQuant INT4 experts and INT8 attention/shared projections, read
[the scoped implementation and qualification](references/dsv4-mixed-slimquant-v033.md).
Keep DP8/EP8, DeepEP auto, E4M3 and probabilistic DSpark5 unchanged. Full
HumanEval is 160/164 on both v0.28 and this locally validated v0.33 source pair.

For DeepSeek-R1-Distill-Qwen-32B, read [the scoped dense port](references/distill-qwen-v033.md).
Keep Core Qwen2/loaders/RMSNorm and the requested FLASH_ATTN/E4M3/HND contract;
port NN physical layout only, retaining official compiled SwiGLU. The old
HIP SwiGLU override was inactive under the original command's custom-op policy.

Before changing any of the three repositories, read the paired Adapter's
`skills/hcu-adapter-dev/SKILL.md`, its governance guide and its vLLM 0.33
interface reference. The current host checkout of that Skill is
`/public/home/xiesl/inference/vllm_033_updater/code_dir/adapter/skills/hcu-adapter-dev`.
In other environments, resolve it relative to the bound Adapter checkout.
Use the actual 0.33 call site and ownership guidance to record the responsible
repository and why before editing, including for preload changes.

- Core owns models, algorithms, scheduling, cache allocation and official
  execution interfaces. Reuse its supported implementation and registries.
- Adapter owns HCU compatibility for existing Core behavior, including
  device identity, platform admission, ABI bridges and common lifecycle.
- Plugin owns HCU-only capabilities and model-specific extensions absent
  from Core. Use Adapter extension seams and keep the Plugin → Adapter dependency.

For model-specific v0.33 port checks, use the [serving profiles](references/vllm033-model-paths.md)
for GLM-5.2 W4A8, GLM-4.7 W8A8, DeepSeek-R1 W4A8 and HY4 Flash. They record the
validated server commands, provider ownership and the evidence to repeat after
a Core, Adapter, Plugin or DTK upgrade.

For MiniMax M2.5 Channel-INT8 EP8, compare the actual AITER fallback, not just
the backend name. The v0.28 vendor dispatch uses complete BoltOps Triton MoE;
Core's v0.33 fallback has different SiLU/INT8 rounding semantics. The scoped
[BoltOps migration](references/minimax-m25-boltops.md) retains official loading,
routing. Its prefix repair uses scoped public OOT layers to promote attention
and final routed-expert TP reductions to FP32 while retaining BF16 outputs;
do not mistake batch-shape-dependent BF16 reduction drift for KV corruption.
Keep activation-only diagnostics distinct from a full
fallback port, and require original-command service/Graph and complete HumanEval
evidence before accepting the candidate. Kernel agreement alone is insufficient.

## v0.33 hybrid Mamba prefix caching

For the official v0.33.0 release line, do not use the historical
`--enable-mamba-fine-grained-prefix-cache` option: it is absent from the
official CLI. Use the public Core options and let Core own scheduling,
allocation, hash registration and checkpoint materialization:

```bash
--enable-prefix-caching \\
--prefix-match-unit 64 \\
--enable-mamba-shared-prefix-checkpoint
```

The value `64` is a Qwen3.8-27B starting point, not a universal page size.
Before retaining it, resolve the actual `MambaSpec.block_size` for every
prefix-cacheable KV group and require that each group is divisible by the
match unit. Do not force `--mamba-block-size`; leave it to the official model
configuration unless a measured model-specific requirement justifies an
override. The deprecated `--mamba-cache-mode` may still parse in v0.33 but
does not enable fine-grained behavior and must not be used as a feature flag.

KV cache precision is a separate hardware gate. On the current gfx936
validation host, `fp8_e5m2` is the accepted FP8 KV route while the official
runtime rejects `fp8_e4m3` with its gfx92a/gfx938 requirement. Keep the dtype
requested by the target hardware/checkpoint and record the startup gate; do
not infer E4M3 support from a successful E5M2 run.

The shared-prefix option being accepted is not proof that a junction
checkpoint was created. Validate an owner, junction and sibling request, and
record the effective manager page, hit deltas, cold and cached responses,
and MTP/Graph configuration. A sibling hit must be a multiple of
`prefix_match_unit` and not a multiple of the physical Mamba manager page
to demonstrate fine-grained junction reuse. See
[hybrid-prefix.md](references/hybrid-prefix.md).

For a standalone draft config missing from the official registry, first test
public Transformers `AutoConfig.register()` from an Adapter extension before
adding Core registry entries or replacing parsers. Inherit the official config
under a distinct model type, preserve foreign registrations and verify real
`get_config`/save-load paths. See [standalone draft configuration](
references/standalone-draft-config.md); config support does not qualify MTP
execution.

For model-family ports, trace the actual wheel payload, current extension
entry point and selected CI cases before reusing source-tree results. A clean
merge can leave all feature code in an unshipped legacy namespace. Keep config
parsing capability distinct from model implementation/registration; see the
[installed delivery checks](references/standalone-draft-config.md#model-family-delivery).

Compare the actual baseline and target implementations before retaining,
rewriting or retiring each patch. Keep a migration row with its owner, reason,
affected call sites and tests. An identical file or matching parameter names
does not establish equivalent behavior or performance.

Inspect the old callback's body before calling it an optimization: a
nonmutating audit callback need not become a replacement for an official
verifier. Verify the registered target implementation and its observable
behavior; direct verifier calls do not qualify full configuration construction
or model execution.

Confirm that tests call the production owner. A class or timeout formula copied
into a test can pass after the production code regresses. Use real ZMQ sockets
for receive behavior and real FutureWrapper constructors for queue ordering and
exception propagation. Bound possible infinite waits and synchronize on explicit
readiness. Where useful, exercise deliberately broken source in a separate
process to establish that the test catches the regression; never install or
commit that broken source. Reuse existing protocol suites and their CI coverage.
Treat composite patches by subfeature: a passing receive-timeout test does not
qualify RPC deadlines, pipeline queue capacity, fork initialization or worker
lifecycle. Preserve unverified subfeatures in the migration ledger.

Audit Graph configuration per runner before carrying an old wrapper. On v0.33,
the official MRV1 speculative-size method no longer accepts a TP argument or
uses `pass_config.enable_sp`; MRV2 plans its own capture descriptors. Keep the
official size validation and DeepEP HT policy. Register Adapter-owned unsafe
ops only after official split-list finalization, without replacing the config
methods or mutating the shared stock list. Exercise real CPU config objects;
these checks do not qualify custom-SP, DeepEP-auto, capture or model execution.

For DBO, verify per-request phase flags through actual microbatch slicing;
query length alone cannot distinguish a short prefill from decode. At v0.33,
DP1 does not cover this path and hybrid DBO uses MRV1. See
[DBO metadata and workspace validation](references/dbo-metadata.md) for the
algorithm owner, upstream fixes, microbatch-scoped metadata reuse,
split/unsplit profiling and device admission boundaries. Preserved phase flags
and sufficient MoE workspace do not establish correct metadata-cache reuse.

Before retaining a pre-fork block-size hook, trace worker KV specs back into
EngineCore. A target that derives the parent's cache block size from those specs
before scheduler/hash/KV initialization can already propagate a worker-local
choice. Verify real constructors and returned configurations before copying the
old hook. A public metadata-only custom worker can isolate this negotiation,
but does not qualify attention, device KV allocation, Graph, PP computation or
model lifecycle. Separately check actual worker/manager/page/hash geometry on a
frozen real-model cohort, preserving its original accuracy and exit findings.

Parent block-size feedback alone does not qualify hybrid prefill splitting:
EngineCore can select the smallest group's page while Mamba uses a larger one.
After the real scheduler-config conversion, test unequal attention/Mamba pages
with budgets above and below the Mamba page. Preserve finer-hash tail checkpoints
and shared configuration, and use the actual Mamba spec rather than the scheduler
LCM. Equal-page tests cannot detect this mismatch; device/model gates remain.

Trace worker placements through the target's scheduler-config conversion before
testing an offload connector. A worker's UniformTypeKVCacheSpecs may be unwrapped
there; bypassing that boundary can invent a missing-manager failure. For packed
KV, check shared-allocation accounting and retained layer/offset/stride metadata
through the real builder, conversion, connector and block pool. Keep independent
backings, device copies and model acceptance separate from this CPU coverage.

### DeepSeek V4.1 Layer Split paired upgrade

- Pair the Plugin with the Adapter commit that exposes the vLLM parser,
  platform KV-builder selection and worker-localization hooks. Keep Core's
  scheduler and worker lifecycle. The Plugin owns cache-group geometry,
  per-layer main/SWA placement and scratch/transfer semantics. Check the
  companion APIs in actual installs before merging the Plugin.
- Run discovery with the older supported Adapter package. Ordinary startup
  keeps its existing policy. An explicit Layer Split request requires the
  companion hooks. Test both CLI/JSON merging and startup before model
  construction. The target's CLI setting stays out of the PCP1 dSpark draft
  configuration; retain the draft's own replicated SWA pool. Exercise the
  selected worker's runner constructor. When the W4A8 profile worker is
  present, compose its runner with the prefill page-plan mixin and verify that
  the scope stays within real target prefill.
- For the final pair, bind the Adapter/Plugin/Core, native providers, model,
  route and launch parameters to each artifact. Check independent group
  budgets, owner scratch reuse, empty ranks and live-page-only Mooncake RDMA.
  Preserve Core's empty release notifications for pre-schedule aborts and
  full prefix hits. Exercise mixed batches and verify every producer owner
  acknowledges the release with no RDMA descriptors for those requests.
  Measure the original performance and operator comparisons with the same
  requests, backend and prefix/replay policies. Report Graph and prefix per
  admitted topology, including explicit rejection where the path is eager
  only. Preserve normal service exit and device release as separate results.
- Keep the original ordered HumanEval/0–31 requests and scoring protocol.
  Retain raw predictions, reviews, finish reasons, and normalized per-task
  outcomes from the isolated scorer. Preserve historical failures and identify
  earlier CPU/replay or hardware runs by their original heads.

## Run a static preflight

The companion script reads committed trees without checking out refs,
fetching missing objects, importing repository code or using a device.
It requires Python 3.10+. Git supporting `--no-lazy-fetch` can inspect partial
clones without fetching. Older Git can inspect fully local repositories; it
rejects partial/promisor configuration before reading objects. Prepare missing
history separately; the preflight never retries by fetching objects.

```bash
python -I -B skills/upgrading-vllm-hcu-upstream-first/scripts/upgrade_preflight.py \
  --plugin-root /path/to/plugin --plugin-ref PLUGIN_SHA \
  --fork-root /path/to/vendor-vllm --fork-ref FORK_SHA \
  --upstream-root /path/to/official-vllm --target-ref TARGET_SHA \
  --upstream-base OFFICIAL_BASE_SHA --output /path/outside/repos/new-report
```

The JSON and Markdown report list carried file differences, possible module
moves and statically parsed legacy `TARGET_MODULE` guards. Resolved functions
are compared for parameter kinds/defaults, annotations, decorators, generic
type parameters, async status and body AST. Findings remain pending review.
An unevaluable constant reassignment invalidates its previous binding; an
unresolved `TARGET_MODULE` produces a manual-review warning instead of a
comparison against the old module. A bare annotation preserves its binding.
Control-flow writes, container mutations and lexical shadowing cannot reuse a
stale global constant. Unsupported guard arguments remain explicit unresolved
rows; resolvable symbols still receive contract comparison. Constant starred
sequences are expanded without executing source. Later target rebinding makes
the callable unresolved. Wildcard imports invalidate cached targets and callable
bindings because their exports are unknown without execution.
Inherited `GIT_CONFIG` is cleared so configuration
probes and guarded Git operations inspect the same repository settings.
Uncommitted changes are
reported but excluded from analysis; commit or separately bind their bytes.
Report destinations must also be outside each checkout's private Git directory
and shared storage, including linked worktrees and separate Git directories.
For repositories with configured clean/process filters, working-tree inspection
is reported as unavailable because `git status` can execute those filters.
Committed-tree analysis still runs without invoking them.
Working-tree status excludes submodule recursion so initialized partial-clone
children cannot fetch through an older Git. Committed gitlink changes remain
in the report; uncommitted changes inside submodule worktrees are excluded.
When a regular package and sibling `.py` file share a name, module lookup
prefers the package initializer, matching Python's import precedence.
A regular parent module blocks namespace children; dotted parent components
are checked before resolving a child file.
Dotted callable lookup traverses class scopes; a function-local definition is
not treated as a public attribute. Imported and dynamically assigned attributes
remain unresolved.
Direct classmethod guards distinguish bound access from `.__func__`; aliases
or additional decorators with unresolved binding remain review candidates.
Git paths retain arbitrary filename bytes in escaped JSON/Markdown output.
Python AST parsing retains original blob bytes, honoring source encodings and
UTF-8 BOMs without collapsing distinct non-UTF-8 literals.
Working-tree entry counts treat a rename/copy and its two paths as one record.

This is **not a complete Plugin inventory**. Enumerate Adapter entry points,
OOT registrations, backend/quantization registries, dynamic imports, native
extensions and build changes separately. `plugin_declared_metadata`, when
present, describes the legacy root version file; inspect the production
`adapter_extension` metadata independently. Static matches do not validate
ABI compatibility, HCU execution, correctness, model quality or speed.

When a new test file enters the v0.33 portable directory, inspect the actual
source/portable/device file lists and pytest markers. A fixture opt-in alone
does not exclude hardware tests: an unauthorized skip still fails the strict
result gate. Keep suites with process-wide allocator limits in fresh children,
retaining their full assertions, authorization and child JUnit checks. Resolve
Core AST fixtures from an explicit override, the CI's `VLLM_TARGET_ROOT`, or
the installed package spec; a developer's sibling checkout is not an installed
CI prerequisite. Preserve missing-file failures and test the corrected default
without manufacturing a checkout or replacing Core's interface signature.

For NIXL, derive the package and descriptor ABI from the selected Core target.
Module discovery, distribution-version checks and Ray aliases must select one
native provider. A working older `nixl` UCX transfer does not satisfy a target
requiring `nixl_rocm` and compressed Nx5 descriptors. Prefer the target's pinned
official ROCm build before adding a package shim; verify installed native
dependencies, gapped GPU READ/WRITE and real model P/D with Graph and prefix.

For DeepGEMM, check the selected public platform's support gate, Core's package
discovery and the vendor's actual exports separately. A GPU-hidden CPU probe
cannot establish HCU platform activation; real detection may initialize a device.
The vendor namespace `deepgemm` does not establish the official `deep_gemm` ABI.
Inspect runtime exports as well as source, since wildcard/native imports can add
symbols. Retain scale/layout semantics: do not substitute identity transforms,
enable an unsupported platform globally or install a different host's bridge
merely to pass discovery. Qualify each admitted operator and consumer separately.

## Validate the changed execution path

For interrupted checkpoint downloads, live-worker inspection or shutdown stalls, read
[checkpoint recovery and runtime probes](references/checkpoint-runtime-probes.md).
Keep the original checkpoint identity and avoid copying live tensor owners.

For v0.33 CI event availability and the trusted exact-head manual PR route, read
[the release CI guide](../../docs/validation/vllm033-ci-coverage.md#explicit-pr-dispatch-on-v0330).
Keep dispatch acknowledgement, the actual PR checkout and aggregate acceptance separate.
For a private Core image candidate, use the guide's
[publisher and credential boundaries](../../docs/validation/vllm033-ci-coverage.md#publish-a-private-core-candidate-image);
inspect embedded architectures before changing a shared CI image.

Candidate-wheel and installed-image inspection must follow the same Adapter
namespace choice as runtime imports. An infra namespace selects relocated
owners; missing new-layout files cannot fall back to stale legacy copies.
Check the full current companion set (including PCP policy and CLI seams),
and require installed seams in hashed RECORD entries before native inspection.
One repaired catalog entry or a newer image date does not establish that the
remaining interfaces or both native architectures are present. Keep inspection
free of package imports and retain the complete device/aggregate gates.

For a newly published image, prefer a trusted single-run candidate input when
the target workflow provides one; see [candidate CI qualification](../../docs/validation/vllm033-ci-coverage.md#qualify-a-candidate-image-for-one-pr).
Verify the live PR/head, dispatch actor, immutable approved image and concurrency
group before dispatch. Reuse an existing matching run. Keep the shared consumer
and complete source/device/Graph/aggregate gates unchanged; publication or
successful image selection does not establish runtime qualification.

For missing Adapter modules or catalog entries, bind the failed job's resolved
image digest to its actual installed payload before changing either repository.
Check companion modules and selectable backend declarations in both the paired
wheel and installed image without running startup hooks. A merged dependency
or a self-consistent RECORD does not prove that the selected image delivers it;
structural admission still needs the original registry/native/device tests.

1. Freeze Core/Adapter/Plugin sources and dependency heads. Check capability
   and ABI compatibility instead of introducing an exact-wheel runtime lock.
   A public backend selection such as `--moe-backend aiter` is already explicit:
   do not require a second private capability variable just to register that
   backend. Test default discovery on gfx936 and gfx938, preserve official
   auto/triton policy, optional-provider failures and fatal publication guards.
   Capability requirements may remain optional deployment assertions. Test
   actual workers without inherited requirement variables, then keep native
   numeric/Graph and model gates separate from successful registration.
2. Run affected CPU contracts, then installed native numerics and Graph
   replay with changing inputs, then the relevant real model/topology.
   Keep the requested backend, Graph, prefix, MTP and precision settings.
3. Verify every hashed path from raw wheel RECORD CSV, including recorded
   startup hooks and console scripts. Check parent and actual worker origins;
   an interpreter path or a source-only test is insufficient.
4. Judge model quality by the task's agreed evaluation protocol, metric and
   threshold. For example, report the full-suite pass@1 and passed/total
   task count for HumanEval with thinking disabled when requested. Treat
   differences in generated text or token IDs as diagnostic evidence.
   Preserve the original requests, data revision, raw responses, raw and
   normalized scores, per-sample results, finish reasons and token counts.
   Run generated evaluation code only in the isolated scorer. Report format,
   truncation and numerical failures separately, and record score changes
   even when the agreed threshold is met.
5. On a shared node, observe available devices and other jobs before launch.
   Clean up only recorded owned process identities. Keep numerical success,
   process release and normal teardown as separate results.

For a raw accuracy loss involving output formatting, compare saved reference
continuations through the target's public prompt-logprob API. Verify identical
rendered prompt/token IDs and an unchanged BPE boundary; repeat each identical
request within each arm and record the first greedy-ranking difference, token
probabilities and top-two margins. Probe both original continuation prefixes
where available. Teacher-forced prefill has different execution geometry from
free-running decode: a reproducible ranking change narrows the investigation
but does not identify one native leaf, qualify decode, or waive the raw loss.
Keep serving configuration, package/checkpoint identity and lifecycle results
bound separately; preserve the original evaluation and normalization protocol.

For explicit FP8 KV names, writer bytes, mixed query/cache dtypes and native
Flash prefill/decode boundaries, read [Flash KV formats](references/flash-kv-formats.md).

### DeepSeek-V3-0324 channel-FP8 on gfx938 TP8

For the original `--quantization slimquant_marlin` contract, use the public
SlimQuant extension's CT compatibility class. It recognizes only an explicit
legacy request on a compressed-tensors checkpoint; automatic CT and other
quantization names retain their existing owners. Core still owns config parsing,
Linear/expert loading, routing, models and scheduling. A scoped gfx938 TP8
H7168/I256/E256/top8 channel-FP8 expert leaf uses the public AITER API; other
configurations keep official CT dispatch. Never bypass the global ROCm/CDNA gate.
Check genuine gfx938 admission before claiming quantization dispatch, not only
after loading weights; negative-device contracts must preserve official CT.

The audited ASM B8 stage1/stage2 packing is independent of SOL_ID/M tuning at
this exact geometry. Keep PADDED_K in its layout identity and retain strict
handling of unknown keys/other geometries. Preserve the existing known-ASM
SOL_ID/M-tile behavior for other models rather than narrowing shared admission.
Native numerical and changing-input
Graph probes must reuse one prepared weight owner across the tested token sizes.
The source/provider policy participates in Core compile factors. Use the existing
`HCU_DISABLE_OPS=vllm_aiter_fp8_moe` switch; disabling leaves Core authoritative
and does not silently choose another backend.

Treat the kill policy as startup-only: freeze it in the compile factor, latch
drift and require restart rather than continuing with packed/captured weights.
Exercise real Core retained checkpoint storage on reload, not only fresh tensors.

Keep TP8, FLASHMLA, AITER, E4M3 KV, prefix caching, Graph and MTP3 unchanged.
Check both target and draft quantization. On nmz10/gfx938 the frozen source
combination passed124 CPU contracts (10 existing hardware skips),12 native
numerical/Graph cases, the original service and full HumanEval154/164 (93.90%).
The post-feature-commit integration rerun completed153/164 (93.29%); retain both
complete runs rather than choosing the higher score as the final result.
The installed0.28 baseline was152/164 (92.68%) with identical input messages and
token counts; this is one pass@1 run per runtime, not statistical equivalence.
Two64-client prefix waves passed128/128 checks. Qualification uses source
Core/Adapter/Plugin with recorded installed native libraries; the Plugin wheel
payload and CPU contracts were separately checked. Do not extrapolate this to a
rebuilt native stack, a fully installed three-wheel model run, other hardware,
parallel modes or the163840-token context boundary. See
[migration scope](../../docs/validation/deepseek-v3-0324-channel-fp8-candidate.md).

### v0.33 DeepSeek-V3 W4A8 with dense FlashMLA

On gfx936 use `--attention-backend FLASHMLA`, `--moe-backend aiter`, and
`--dtype bfloat16`. Adapter registers the native DTK dense FlashMLA backend.
Plugin supplies the SlimQuant W4A8 AITER `moe_c` path. Core owns scheduling,
KV allocation, and MTP. A BF16 model uses BF16 KV with the default `auto`.
Add `--kv-cache-dtype fp8_e5m2` to use E5M2 KV with BF16 queries.
[Adapter BF16](https://github.com/HYGON-AI/adapter-das/pull/284) and
[Adapter FP8](https://github.com/HYGON-AI/adapter-das/pull/273) describe the two routes.

For a paired qualification run, retain TP8, prefix caching, and
`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`.
Change only the KV dtype and verify the resolved dtype, `FULL_AND_PIECEWISE`,
and the native MoE path in each run. Exercise a shared-prefix repeat and a
near-limit context request. Compare the same HumanEval 64 tasks at concurrency
64 with fixed generation settings. Record Pass@1, per-task failures, accepted
and drafted MTP tokens, and the engine's reported KV capacity for each dtype.

Graph capture or HTTP health alone does not establish successful generation.
When workspace planning moves to construction, build the real layer in CPU
regressions with explicit native leaf doubles and exercise its frozen plan.
Mutate the source configuration afterward and verify reservation and reuse at
the actual workspace boundary; a removed runtime-config import is not a seam
to restore merely to keep an old fixture working. Retain missing-reservation
negative controls. CPU constructor tests do not qualify a model or device.
CPU CLI transport fixtures should use a real temporary local model directory
and explicitly exercise offline resolution, rather than depend on a cached
placeholder repository. For layout-only quantization tests, isolate the
constructor's device-admission leaf while retaining real post-load/reload,
tensor-value, stride and pointer assertions. Match source-origin guards to the
actual Core import path. Keep production admission checks and device tests
unchanged; these fixture doubles do not establish native execution.
For GDN, follow the actual constructor's dispatch selection: an official
CustomOp may replace `_forward_method` after platform dispatch, so overriding
`forward_hip` alone need not execute the provider. An OOT prefill entry does
not imply a public registry for its FLA leaves. Keep the official pipeline
and current prefill/decode configuration semantics; legacy root callbacks or
deprecated switches do not establish coverage in the production wheel.
A formal consumer-alias candidate must preflight all selected Core/provider
ABIs before any publication, retain canonical Core leaves, and reject foreign
owners, partial publication, reentry and inherited incomplete activation.
Freeze effective stage policy and prepared fallbacks before model construction;
include their source identity in official compile factors. Keep Core's official
backend selector authoritative: a selected whole-op/fused route can bypass the
leaf aliases, so require execution evidence rather than counting activation as
coverage. Python guards do not execute inside an already captured device Graph;
serving health must also cover the host boundary before Graph replay.
Inspect actual optional-provider signatures even when the public version is
unchanged. BoltOPs chunk-O has an audited trailing `full_chunks=None` variant;
retain masked varlen semantics rather than forcing full chunks. Distinguish
indexed decode NULL slot 0 (`null_state_index=0`) from prefill's already-gathered
dense per-sequence state: row 0 is valid with no index tensor and needs
`null_state_index=-1` in the observed BoltOPs ABI. Test nonzero row-0 initial
state, output and final state rather than transferring the cache sentinel.
Include actual Triton autotune scratch in bounded device probes: the observed HCU benchmark
cache alone needs 256 MiB. A lower allocator cap can pass decode and fail official
prefill before candidate execution. Preserve that resource failure separately,
keep shapes/tuning/precision checks, and reject zero-like outputs with meaningful
absolute tolerances and an independent decode reference.
For compiler layout drift, inspect the resolved Triton build and actual layout
constructor rather than deriving its API from the Torch version. Preserve the
hardware register mode through layout construction and IR round trips; a
constructor-only probe cannot establish native lowering or changed-input Graph
correctness. Separate compiler failures from reference-allocation OOM and
numerical assertions, and retain each original failure.
Probe the MFMA constructor and explicit enum together: a transpose-only API,
an explicit-only API and a dual API can require different calls for the same
register mode. Bind capability choices as kernel constexpr arguments or actual
constexpr globals so JIT compilation and caching include them. Exercise real
native IR for each admitted architecture; Python constructor success misses
native mode rejection. Keep full kernel compilation/target device-library
availability separate from IR checks and device numerical/Graph qualification.
For optional AutoAWQ dense providers, retain the official configuration,
checkpoint loader and complete fallback through the public quantization
registry. Eager and GPU-Graph success of a pybind callable does not establish
Dynamo support: validate a dispatcher custom op with its FakeTensor rule,
fullgraph compilation and changed-input replay separately. Hash the effective
master/child policy, retain batch-invariant fallback, and keep operator tests
separate from model and HumanEval qualification.
Cover every admitted post-TP shape and each packing-tile branch before claiming
the optimized shape set is qualified. Retain recovered allocator OOM warnings
separately from unhandled OOM, numerical failures and performance qualification.

For `torch.library` exit errors, inspect the actual provider's registration:
a Library already owns its namespace, so qualified definition names can leave
duplicate namespaces in cleanup metadata even when dispatch succeeds. Reuse an
applicable upstream fix in that provider rather than suppressing weakref errors
or replacing Torch cleanup in Core/Adapter/Plugin. Cover explicit destruction
and natural child-process exit alongside eager, fake and compile contracts.
Source fixes and diagnostic repackaged wheels remain distinct from a rebuilt
provider release and its device/model qualification.

Resolve an installed provider's recorded commit against its actual source
repository before rebuilding: similarly named mirrors can lack the wheel's
newer ABI. Compare all relevant package files, not only the repaired module;
publish against the maintained source without downgrading algorithms. Label
a local PEP 517 source build separately from a released or CI-produced wheel.
For packaging profiles, native dependencies and source/installed test isolation,
read [native provider validation](references/native-provider-validation.md).
Validate its source/wheel/installed payload and raw RECORD, then rerun affected
CPU, native/Graph and model gates. A new venv can change a registered console
script's interpreter prefix; audit that exact generated script separately
while preserving every payload check and the original RECORD verification.
Inspect real wheels built from recursive checkouts for submodule `.git`
pointers. Exclude Git control metadata in the distribution manifest and verify
the remaining package payload is unchanged. No JIT `.so` in a wheel does not
mean it has no native assets: inventory source-controlled HSA code objects
separately from newly compiled JIT modules and qualify their execution.

Audit installation destinations independently of import isolation. On Python
3.12, `-S` can leave a venv executable using the base `sys.prefix`; injecting
its site-packages into `sys.path` changes package discovery, not pip's write
location. Check `sys.executable`, `sys.prefix` and `sysconfig.get_path("purelib")`
before installation. Use an explicit candidate `--prefix`/`--target`, or a
normal venv interpreter whose prefix has been verified, then verify actual
installed files and RECORD. Check build-backend child interpreters separately.

When a Plugin facade delegates its module identity to Adapter, update the
exact alias-to-owner entry in `tests/vllm036/conftest.py`. Require both facade
and destination RECORD entries, the canonical Adapter module object and its
expected installed path. Retain negatives for either missing record, a
same-path substitute, missing canonical binding and a foreign checkout; do
not exempt the Adapter namespace as a whole. See the ownership tests in
`tests/ci/test_v036_installed_module_ownership.py`.

Chained jobs must wait for completed cleanup, checkpoint post-seal and RECORD
receipts, not just a terminal-looking state string. Write final status only
after the last check, using an atomic snapshot. Preserve consumer failures
and restart only unexecuted work in new output directories.

After a pause or executor restart, recheck the controller's recorded process
identity, descendants, listener and output files. A saved `RESOURCE_WAIT` or
`RUNNING` receipt does not establish that work is still alive. Preserve the
original receipt and record interruption separately; distinguish no service
or samples from an interrupted evaluation before starting a new attempt.

Check the interpreters spawned by structural gates too. A parent launched
with `-I -S` can spawn a normal interpreter whose sitecustomize preloads an
older Adapter, even with an empty PYTHONPATH and HOSTnone. Use a matching
installed owner for that child and retain the first failure; do not regenerate
documentation or relax freshness assertions to hide package-origin drift.

For installed lifecycle tests that launch a bare CLI, prepend the tested
venv bin directory to that arm's PATH, check the selected script and shebang,
and record actual server/worker origins. Preloading the correct parent package
does not select the child CLI. Preserve a wrong-PATH attempt as invalid harness
evidence, clean up its owned identities, and rerun the unchanged original tests
and deadlines in a new output directory.

For pipeline parallelism, count workers and distinct GPU trace ranks as
TP times PP. Hybrid cache projection can preserve globally indexed groups
whose local layer list is empty: allocate only worker-owned layers and check
model-runner setup on stages with no local recurrent layers. Keep global
group indexing intact. Reuse the official planner implementation when it
already handles this case, then validate any remaining stage-local fix with
a serialized hybrid checkpoint and changing prompts/batches. A zero output
head can test startup and communication, but cannot establish model quality.

Re-read device identity and total capacity after an environment change; an old
absolute free-memory threshold can become unreachable and a prior utilization
fraction can become too small for the same weights. Record a new budget and
its changed validation scope before launching.

A shared-node memory preflight is an observation, not a reservation. Preserve
the actual worker admission failure if free memory changes before startup;
do not report a weight-loading failure or a model score for that attempt.
Check when the target measures admission relative to distributed initialization:
a standalone Torch probe omits communicator allocations. With explicit fixed KV,
lowering the admission fraction does not lower that KV allocation or Graph demand.

Matching package entry-point hashes do not establish matching installations.
Compare the complete owned package payloads and native libraries before using
an old score as a control. A quantization method can retain its class while
an Adapter rebinds its execution callable; inspect actual operators/kernels
and topology before attributing an accuracy change to the framework.

For a package-only precision difference, vary one existing provider switch per
fresh process while preserving the full installation and original requests.
Inspect actual worker bindings and probe kernels: changing scaled-MM does not
also isolate mHC. Equal aggregate scores can hide different failed samples and
different generated content. A checkpoint-weight numerical probe with synthetic
activations helps locate a boundary, but does not prove model-level causality.
Keep compile failures and missing process-tracking evidence visible; rerun a
corrected diagnostic separately instead of treating missing results as passes.

Platform API semantics do not establish a kernel's physical lane width. For
warp reductions, check the active compiler target and generated reduction
scope before choosing lane IDs or shared-memory partitions. Preserve the
Adapter's platform identity. Check every executed fusion independently and
keep thread-group branches uniform at that physical width; fixing an unfused
projection does not qualify a fused post/pre or its normalization epilogue.
An exact projection and squared-sum regression
with changed-input Graph replay can expose duplicate lane contributions;
validate the real model separately before claiming its accuracy is restored.

An unchanged serial request has different scheduling and cache history from
the original cohort. Retain both full-cohort and serial results, including
baseline failures. Reproduction on the baseline does not establish numerical
equivalence or erase an earlier candidate failure.

## Prepare a reviewable change

Refresh the target branch, relevant open/merged requests, commits and review
threads before publishing. Compare full hunks and dependencies, including
other release lines when related. Update an existing open request for the
same fix; after it merges, prepare only a still-needed narrow follow-up on
the new target. Old-head test results retain their original scope.
When a new target enables an existing fused kernel, prepare its affected
constructor, kernel and model checks. Preserve both sides of any shared CI
selection file; a clean patch application does not qualify the new runtime.

Include the problem, ownership decision, exact test commands/results,
evaluation scope, remaining dependencies and AI assistance in the PR.
Record unmerged requests with URL, base/head, state, dependency and remaining
gate. Keep local validation, remote CI, review readiness and merge readiness
distinct. Do not mark a whole upgrade complete from a partial feature matrix.

Trace a prepared CI image to the current publisher's workflow and exact
repository, then verify its manifest digest and runtime metadata. A valid
release image can live outside the Plugin's historical image repository;
update an explicit repository allowlist with executable positive and negative
guard cases. Keep image configuration, source checks and actual device jobs
as separate evidence. Registry provenance alone does not qualify the runtime.

If a selected test fails on a missing official Core interface, inspect the
installed Core payload and the publisher's package index before rebuilding
an image. Reusing the same archived wheel preserves the defect. Keep the
original test selected and deliver the required interface through Core.

For images shared by multiple device tiers, inspect embedded code objects in
each GPU extension and record the actual build targets. A Python-only wheel
refresh over native libraries for one architecture cannot qualify another.
After a complete compatible build, rerun installed portable contracts, then
the actual image's selected native/Graph jobs on each supported architecture.
Record a locally assembled image separately from a successfully published
digest and a runtime-qualified image; a pull-only registry token cannot
publish it. Keep private source artifacts in an authorized private channel.

For three-way repair, resolve the live target Git ref: PR metadata `base.sha`
can lag the branch. Preserve independent changes and compare interface owners
when a conflict reveals a newer merged implementation. Check expected head and
live base again before a normal non-forced publication.

Inspect the actual fork job environment before relying on variables/secrets.
An authorized published release digest can supply an explicit project baseline
when variables are unavailable; preserve overrides and reject mutable/foreign
images. On Actions runner v2.338.2, an empty container credentials object is
valid while present empty username/password fields fail template validation.
Omit unavailable fields for forks; never send secrets to them or relax gates.
After checkout restores its temporary HOME, package metadata may still hit Git
ownership refusal. Trust only the exact checkout path in the ephemeral job,
never `safe.directory=*`, and verify another foreign checkout remains rejected.
A successful container start still requires the actual selected tests to pass.

A workflow can intentionally skip its GPU job for pull_request_target events.
Treat the automatic green summary as structural evidence only. If the project
provides an authorized manual PR test route, inspect its current trusted
workflow and concurrency group before dispatching, then verify the fetched PR
head, merged source and installed wheel identity in the resulting device job.
Do not infer that a draft flag caused the skip or that a manual run qualifies
a newer PR head.

The portable script tests use temporary Git repositories:

```bash
python -I -B -m unittest discover \
  -s skills/upgrading-vllm-hcu-upstream-first/scripts -v
```


Check the actual Core APIs in a prepared image before replacing it with a newer
dated tag. Compare complete source changes and verify package/layer hashes;
rebuilding against the same archived wheel cannot supply a missing interface.
When native, build and dependency inputs are unchanged, exact target Python over
verified published binaries is only a partial candidate. Preserve its provenance
and regenerate RECORD; required native, image and device gates remain separate.
Inspect actual embedded HIP bundle targets in a scratch library copy, not an
architecture substring in a diagnostic path. DTK llvm-objdump --offloading can
extract files beside its input. A gfx938-only library cannot qualify gfx936;
even a compiled dual-target wheel still needs execution on both architectures.
Keep private Core source/wheels in the original private project or an authorized
internal publisher; publishing a candidate does not repin consumers or a release.

When a published runtime lacks a newly merged Adapter capability, deliver the
host wheel and its exact required native-wheel build together. Verify wheel
RECORDs, namespace ownership, build ABI and the host's kernel requirement before
offline installation. Compare the installed payload with the prepared wheels,
verify installed RECORDs and embedded architectures, then rerun the affected
full CI matrix. Publish a unique candidate digest; keep shared consumer changes
and device/model acceptance separate from artifact delivery.
Run metadata-only image inspection with isolated no-site startup, adding the
system interpreter's package directories without executing `.pth` or
`sitecustomize`; a disabled host can still import Torch during bootstrap.

For optional container credentials, distinguish cross-repository PRs from PRs
inside a repository that is itself a fork. Compare head/base repository identity
and event type rather than head.repo.fork. Cover cross-repository and both kinds
of same-repository PR, push and manual events while retaining secret escaping.

When the public Adapter Worker wraps Core execution with a health guard, Plugin
inheritance tests must preserve that Adapter method and reject a Plugin override.
Do not remove the guard to satisfy an outdated direct-Core identity assertion.
Exercise published and proposed compatible Adapter pairs, then the unchanged
portable selection. These tests do not qualify guard behavior, device numerics,
model quality or clean lifecycle. Track exit-time errors even when pytest exits0.


When modular MoE reserves per-expert capacity, retain batched tensors and pass
live-token counts to the target's official masked activation API; GEMM masking
alone leaves activation processing padding. Check both Core and Plugin wrapper
signatures at the actual target. Admission must follow all switches selecting
the scatter/gather provider, whose tile limits may differ from GEMM alignment.
Keep dispatch capacity guards and update positive decode fixtures to fit their
allocated bound, with separate oversized refusals and retained RED evidence.


Trace the complete inherited activation method chain: accepting keyword
arguments does not prove forwarding. Keep that chain real in CPU regressions
and double only its final provider. Verify native batched semantics separately;
a binary may accept the same operator signature yet implement flat counts only.
Retain a failing old-binary result and bind native/Graph successes to the actual
coherent Core build, architecture and submitted source.


## 已有 MR 的目标版本边界

Adapter 目录迁移须作为组合兼容变更验证：Plugin 通过 `adapter_api` 解析实际
owner，覆盖静态导入、动态 `_seams`、延迟 RMS 导入与精确模块身份检查。
`hcu_adapter.infra` 缺失才选择旧 root 布局；新布局中的 owner 或传递依赖缺失
必须报错，不重试旧模块。保留真实模块和共享状态，不复制导出或增加 Adapter 旧路径壳。
使用两种布局实际安装的 wheel 和真实 metadata 加载全部 extension factories，
独立阻止 Torch/宿主/provider 导入。安装态 alias 验证仍须同时检查 Plugin facade
与 Adapter 目标的 RECORD、路径及模块对象身份。目录兼容通过不代表模型或设备验收。
配套依赖合入后，核对最终 tree 并补验实际安装组合；历史结果保持原提交范围。
兼容修复的合入结论须绑定本 MR 的改动与相关验证，不能等同整个升级验收。
相同基线失败保留失败记录与对照范围，另行跟踪；更新过时的 Draft/依赖说明。

处理已提 MR 时，仍以本次选定的目标版本为交付范围。旧分支请求先作为功能迁移和证据输入；
核对目标版官方实现与当前 owner 后，仅迁移仍缺少的能力。没有明确的旧版维护要求时，
不要为修复历史 CI 新建旧发布线请求，也不要直接改 base 夹带跨版本差异。
较新开发版、较旧 wheel 或组件移植的结果只能定位问题；正式验收须在目标发布线的完整组合上重跑。

静态目标解析只接受无转换、无格式参数的 f-string。`!s`/`!r`/`!a`、
格式宽度/精度、嵌套或空格式参数均须保留为 unresolved 并触发人工复核；
不能丢弃这些 AST 字段后检查另一个模块，再给出静态 unchanged 结论。

For RMSNorm provider migration, inspect both exact-target IR and the actual
compiled serving kernel. Eager native's intermediate low-precision cast may
be elided by default Inductor; do not add an extra multiply solely to match
an eager oracle. Compare official eager, official compiled and the provider
under the same inference/autograd context and compiler configuration, with
changed-input Graph replay. Saved-tensor precision policies can differ with
gradients enabled. Bind generated code to runtime traces; vLLM AOT Inductor
output may be nested under VLLM_CACHE_ROOT/torch_compile_cache rather than
the top-level Inductor cache. Keep FP32 epsilon, residual precision and input
preservation checks separate from intermediate-cast diagnosis. Small constant
inputs near sqrt(epsilon) with an independent FP64 scalar oracle can expose
epsilon narrowing hidden by random unit-scale inputs. Check ordinary and
fused exports separately. A public inference API may default to an in-place
output; provide a separate output for a non-mutating official op and validate
its actual ABI before activation. Do not change compiler settings or force
eager to make the comparison pass. Bind vendor behavior to the tested build;
component repair alone does not prove a HumanEval failure's cause. Retain
per-task pass-set comparisons and exact-release model gates.

Include two successive residual additions without returning an otherwise
unused intermediate residual: default compilation can remove its low-precision
store, whereas an opaque mutating provider or an observation-only output can
force materialization. Single fused calls can miss the resulting composition
difference. Cover the legacy mutating ABI independently from a functional layer.
Measure the actual provider against official compiled IR at relevant shapes;
a transparent decomposition can add launches and intermediate buffers even
when component numerics pass. If official IR covers the required behavior,
consider official ownership of compiled execution and assess eager vendor
dispatch separately. Revalidate the resulting model path before acceptance.

Use the same compilation pipeline for the reference and candidate. A direct
native implementation under ordinary `torch.compile` is not equivalent to an
official IR wrapper compiled without vLLM's functionalization and lowering
passes. Compare genuine Core and OOT layers through the target release's
compiler passes, retain its default arithmetic policy, and record selected IR
providers and generated kernels. Follow the target wrapper's dynamic-dimension
and backend-lifetime contracts; a one-shot backend cannot survive a Dynamo
analysis restart. Disable compile caches only in a diagnostic that needs to
observe passes, and validate normal serving with its intended caches intact.
If independent builds of identical kernel source differ, add a Core-vs-Core
control and inspect selected launch configurations before assigning the cause
to the Plugin. Preserve the failures and full-model gates.

Budget serial device jobs from measured cold execution, including portable
startup, every provider subprocess and the remaining native matrix. Inspect
actual timeout annotations before changing the bounded job budget; preserve
all selection, authorization and aggregate gates. Upload each component's
JUnit alongside the final aggregate so a later cancellation retains completed
evidence. Component logs or XML do not qualify an unfinished aggregate, and
an increased budget is not a passing rerun. Reuse live runs and retain the
original timeout result when validating the corrected workflow.

For provider CI, inspect the final pytest log and result artifact as well as
job status. A session-level version pause can exit successfully without running
any cases; a benchmark driver can then produce no CSV. Record those as no
execution or unavailable performance evidence, retaining the original guard.
Bind real pass/fail/skip counts and timings to the exact submitted head and
dependency matrix. An independently green compliance aggregate, successful
wheel build or selected native subset does not qualify that correctness or
performance job. Diagnose the compatibility limit and rerun its affected
matrix after repair; do not bypass the pause to claim release qualification.

Check each job's actual driver: direct benchmark scripts may execute even
when another job's pytest session is paused. Count JUnit launcher cases,
CSV measurement rows and numerical regression cases separately; selected
benchmark timings do not qualify unrelated kernels or model accuracy.

For same-host Mooncake HIP IPC, inspect ROCR visibility separately from each
process's HIP/CUDA compute mask. The tested DTK2610/gfx938 runtime crashes on
the first 64-byte copy with disjoint single-device ROCR masks, also in a direct
HIP program without Torch or Mooncake. A shared ROCR list of the two allocated
peers with separate HIP/CUDA masks passes two changed-input waves in direct HIP
and the original Mooncake buffer API. Verify relative HIP indexes, PCI buses,
full destination bytes and untouched regions. Preserve the failed masks and
record this as a deployment condition for the tested runtime; do not generalize
it to other builds or claim a native source fix. Keep P/D model output, Graph,
accuracy, performance and server lifecycle gates separate; changing SDMA or
transport would be a distinct diagnostic.

For GLM DSA channel-FP8 with explicit AITER on HCU, do not globally admit the
ROCm/CDNA helpers. Retain Core models, CT loading and TP, and qualify a scoped
expert provider. Audit vendor MOE_C packing separately from execution MODE/M
tiles; PADDED_K affects storage and unknown packing fields stay strict. Preserve
raw canonical weights until post-load packing, include the provider policy in
compile factors, and keep metadata/shuffle checks separate from GPU numerics,
changing-input Graph and full GLM/MTP/HumanEval qualification. See
../../docs/validation/glm53-channel-fp8-candidate.md.

For MiMo-V2-Flash Channel INT8 EP8, read [MiMo migration and validation](references/mimo-v2-flash-int8-v033.md). Preserve MOE_C mapping admission and native/fallback validation boundaries.

## MiMo current FLASH_ATTN / E5M2 recipe

Read [current command and Core dependency](../../docs/validation/mimo-e5m2-current/README.md).
The older score belongs to a separate configuration; distinguish CLI backend from actual kernel.

For GLM-4-32B-0414 BF16 Linear NN, read [scoped post-load layout and validation](references/glm4-linear-nn.md). Preserve Core logical parameter shapes/loaders, use the paired post-load seam, and keep fresh-process rollback and actual graph evidence distinct from performance qualification.
Retain Core storage for individually UVA-marked weights, regardless of the
offload configuration. For sharded export, preflight aliases before copying
and bound logical CPU conversions to the current shard; test real Core reload
and weak-reference copy lifetimes rather than only inspecting tensor shapes.

### CI import inventory

Run from the Plugin checkout after fetching the pinned upstream release in a separate Git checkout.

```bash
python -I -B skills/upgrading-vllm-hcu-upstream-first/scripts/upgrade_preflight.py --ci-inventory --plugin-root . --upstream-root ../vllm-upstream-v036 > /tmp/vllm-imports.json
```

Read the two Git commits and group findings by module and symbol. Conditional imports and dynamic exports need review. The inventory reads committed files only. Empty scans and syntax errors fail this step. The source, portable and device test jobs remain responsible for behavior.

### Mooncake and PP with speculative decoding

- Use the upstream MooncakeConnector for ordinary P/D. Check which class now owns scheduler and worker creation, request metadata, transfer planning, registration and teardown on each rebase. Reuse the upstream planner when it already coalesces contiguous runs. Qualify custom PCP/PD independently.
- On isolated endpoints, compare a new long prompt through the upstream proxy and a standalone reference. Require matching content, positive transfer bytes and count, external KV at decode, and no receive, transfer or expiry errors. Record the backend, protocol, host count, KV format and graph mode. A same-host test does not establish cross-host RDMA performance or Mooncake Store coverage.
- Use the adapter's `python -m tools.vllm_mooncake_probe --help` for the live gate. Preserve nonzero exits and skipped device tests as incomplete. For PP2+MTP3 record both PP ranks, drafts, three draft tokens per draft, accepted tokens by position and actual graph dispatches. Keep precision results separate from smoke gates.

### HCU 稀疏 MLA 的部署与验收

- 模型注册和 MTP 构造禁止写死后端。显式选择交给 Core 校验，auto 交给平台按每层能力、
  KV 布局和总开关选择。稀疏 MLA 要核对注册、实际层、双缓存读取及图重放，不能仅看 CLI。
  保留 FLASHMLA_SPARSE 自身的元数据构建器。E5M2 与打包 DS MLA 编码不可互换。
- HCU 的稀疏 MLA 服务优先使用 `--attention-backend FLASHMLA_SPARSE`。GLM-5.3
  Channel INT4 W4A8 的目标配置还要显式加 `--kv-cache-dtype fp8_ds_mla`。
  两项同时写进单机、P 端和 D 端的复现命令。普通稠密 MLA、GQA、其他 KV
  布局按各自的模型和硬件能力选择，不要全局改写 vLLM 的默认值。
- v0.36 的 `glm_moe_dsa` 与 `deepseek_v32` 共用 V3.2 构造器。显式选择上述组合
  时，在实例化前交给 Core 选择后端，保留平台的索引器、PCP 收集、权重加载和 MTP。
  验证查询精度由实际后端能力决定。每行 KV 包含 512 字节 FP8、16 字节缩放值
  和 128 字节 BF16 旋转位置编码，共 656 字节。不要把它传给普通 FP8 读取器，
  不要伪造卡型或删除其他内核的设备检查。
- GLM-5.4 Loop 的多组缓存、滑窗和 LSE 合并需单独验证。DeepSeek V4/V4.1
  有独立压缩缓存路径。不得把 V3.2 路径的通过结果外推到这些模型。
- 先对照 [HCU cookbook 中对应的权重、卡型和并行策略](https://github.com/HYGON-AI/inference-cookbook-das/blob/main/docs/model-deployment/vllm/glm-5.3.md)。
  记录参考版本与实测差异。0.28.1 的 BW1100 单机 W4A8 参考为 TP8+EP8、
  AITER MoE、块大小 64 和 MTP3。不能套用 Flash 版 FP8 权重的双节点结果。
  以当前 vLLM 的 CLI 和能力为准，逐项验证后再精简参数。
- GLM-5.3 Channel INT8 的双机 PP2、每机 TP8 与 PP2+TP8+EP8 分列。
  先对两端的配置、索引、分片头和草稿权重，再检查首级和末级的真实显存。
  区分预检、跨机通信、载入、图重放和 MTP 接受率。不要把单独的 RDMA
  连通测试或配置解析当作模型服务通过。使用 prefetch 时不叠加多线程加载。
- 成功注册和配置预加载仅在 DEBUG 记录。检查默认启动时插件与厂商包的实际输出，
  校验厂商方案表仍填入同一份缓存。不得全局替换 print、重定向标准流或隐藏异常。
- 加载索引权重时，先按 Core 判断当前阶段需要的层，再逐层核对本地 BF16 参数、
  缩放和 CT 规则。用同时含主干、草稿的分片测试两种读取顺序。被过滤的主干半对
  交给 Core 处理，本地 INT8 层缺少缩放必须报错。测精确、正则、ignore 与混合专家规则。
- 跨模型复用量化选路前，按审查技能的融合分片矩阵同时验证主干、复制后的草稿
  配置与远端专家。路径归一化只做在建层阶段，保留 Core 名称映射和显式排除。
  CPU 选路测试和 `HCU_SLIMQUANT_LIVE=1` 实卡格式测试分开记录，不把跳过算通过。
- 对照多模态权重索引、CT 的相对 `ignore` 与 Worker 实际投影表。按 Core 的
  映射关系处理文本塔别名，只允许覆盖类级回退，保留显式目标和 MTP 原名。
  分开验收调度和数值。即便两种图都已回放，短长输入重复输出、候选分数全为
  裁剪下限或未加载的非正通道尺度，都须先定位，再开展精度评测。
- PLE 自动识别只读实际选中文件的头信息。与加载器一致地跳过 `hashstats_*` 和
  `token_lookup`，拒绝未知字段、混合精度或不完整分片。最终服务移除诊断用的
  `--hf-overrides`，复核主干和草稿的实际层表、图调度与回答。
- 逐端核验启动配置、实际缓存布局、主干和启用 MTP 时的草稿层表、生成和图调度。
  省略参数后选择 `ROCM_AITER_MLA_SPARSE` 或 KV 显示 `auto` 时只记对照。
  目标组合失败、被降级或缺少证据时保留失败或未验证状态。记录限制并在公共
  组件中修复，禁止改写旧命令冒充复测。DeepEP 通信使用镜像内安装的 `deep_ep`
  包，按真实 rank 验证分发与合并，CPU 模拟结果单列。

### v0.36 cache and mHC checks

- Check `FLASHMLA` (dense) and `FLASHMLA_SPARSE` by their upstream registry names. Capture the real layer summary, BF16 computation, cache storage, graph dispatch and generation separately. A raw package probe does not qualify an engine.
- On gfx936 qualify the Torch mHC route independently of gfx938. A TileLang import does not establish support for packed BF16 instructions. Check the global switch, operation opt-out and startup without overrides.
- Retain the v0.36 compressor planner and its complete speculative ring tail. Test empty leading chunks with the last request still active, zero local tokens, multiple requests, rollback of every draft position, and a two-process collective. Check the new `get_kv_cache_config().spec` and manager separately. Review constructor changes and class hooks before updating source guards.

### v0.36 sparse prefill, EPLB and HY4

- Preserve the upstream sparse BF16 query dispatcher. Check its prefill and FP8 decode calls separately. Exercise both QK dimensions and reject unsupported combinations. For GLM5Next verify local FP8 Kpool selection on gfx938 TP4 and gfx936 TP8, including unsupported architectures, transfer modes and the global off switch. Require real graph warmup and decode after loading weights.
- Resolve model, decoder and attention types through the upstream class hooks. Test fused indexer weights on both load and reload. Use upstream post-load finalization and EplbStats to verify expert placement, with statistical collection on and off.
- Track source, portable, device and end-to-end jobs independently. Record collection errors before counting tests. For KV migration review both layer specs and group manager policies, including draft ownership. Check preload imports against the actual release before testing IPC.

### Graph replay gate for pooled sparse attention

- Instantiate the HCU metadata builder with and without HiSparse, PCP and DCP. Read HiSparse state from the upstream attention configuration. Test ordinary and draft decode separately.
- On a device, replay the same captured graph with new lengths including an empty row, a full page and a partial page. Validate both 32- and 64-pool pages against the upstream unpacked FP8 result with the same page permutation, scales and padding. A host scalar read during capture is a failure. Preserve the native graph policy in the serving command.
- Report device logits, engine graph capture and end-to-end generation separately. Keep cross-architecture evidence separate.

### v0.36 KV and end-to-end upgrade checks

- Keep native KV planning, scheduler projection, detached checkpoints and draft placement. Verify mixed groups and independent pools, checkpoint alignment, preemption and chunk continuation. A resumed request is in scheduled_new_reqs. Apply a per-request chunk cap before Core clips the boundary for MTP.
- Exercise Mooncake with the native transfer backend and 1D contiguous uint64 columns. Test sender expiration, cancellation, multiple peers, memory re-registration and completion queues. A loopback CPU test complements the separate physical transfer and model check.
- Reproduce production graph mode first. For a template forcing thinking, score only the final answer after the closing tag. Count truncations and invalid answers in the denominator. Label a forced end-of-thinking prefix as a separate completions diagnostic. Compare eager with the same weights, prompts, frontend, KV dtype and sampling settings.

### HCU validation placement and native preload

- Run FP8 **weight** checkpoints only on gfx938. Never start one on gfx936. Inspect quantization_config (including text_config) and safetensors weight dtypes before allocating devices. A BF16 compute dtype or model name alone does not imply BF16 weights. Run BF16, W4A8 (integer weights) and INT8 checkpoints on both gfx936 and gfx938. Do not confuse 8-bit activations or KV with FP8 weights.
- KV cache precision is independent. Test BF16 weights with fp8_e5m2 KV on gfx928/gfx936 and fp8_e4m3 KV on gfx92a/gfx938/gfx946 when available. Use fp8_ds_mla only with a compatible backend and checkpoint. Keep gfx946 pending until toolchain and hardware validation.
- Prefer upstream vllm preload and --load-format ipc_cache. Verify both metadata and shared backing storage, daemon lifetime, and worker cleanup. Keep host-only test isolation out of serve commands. Record device, weight type, KV type, graph mode, CLI and measured results in the existing PR.

- Use inference-cookbook-das 0.28.1 for model ideas only. Resolve CLI options and actual defaults against the installed 0.36 release. Keep normal serve examples free of HCU_ADAPTER_HOST, VLLM_PLUGINS and redundant card masks. Prefer BF16 compute and default graph mode. Record actual graph dispatch and the upstream reason for any fallback. Label isolated CI controls and eager diagnostics separately.

- On 0.36, test actual cache bytes before accepting Triton E5M2. Use distinct K/V scales, padded slots and changed-input graph replay. E4M3 and E5M2 both encode ±2 identically. Check values like 1 and −4 and compare generation with BF16 and local FlashAttention.
- Separate checkpoint format from expert execution. For packed, symmetric, per-channel CT INT4 weights with dynamic token INT8 activations, the generic HCU path expands codes once and uses Core INT8 MoE. Budget one byte per expert weight instead of half a byte. Confirm the resolved backend in the layer summary. Do not report native packed execution or throughput from this fallback.

### Offline EPLB, fake fill and synthetic speculation

- Prefer Core initial_placement with rebalance=false when the loader supports it. Verify EP world, model layer IDs, replica multiplicity, a map round trip and changed-input HCU graph replay. Keep existing hcu_static_eplb for dedicated loaders, separate from --enable-eplb. Do not use map-only checks as model qualification.
- Use Core DecodeBenchConnector for synthetic KV. Compare external KV, local compute and local hit deltas, with fresh prompts each run. Separately run uneven prefills on DP + EP with idle ranks. Confirm actual DeepEP backend and health.
- Use Core synthetic rejection sampling. For MTP3 [1,1,0], check per-position accepted counters, total accepted tokens, drafts and draft tokens. A target average length includes the bonus token. Never mix these runs into HumanEval scores.

### 0.36 loader and scheduler migration

- Source expert count and rank from routed_experts.expert_map_manager. Check replicated experts under TP and keep native ShardQ gather order. Do not infer EP partitions from the TP process group.
- Validate packed methods through the paired Adapter Worker before mutations. Keep native module validators in Core. Check checkpoint, kernel, target transfer and draft transfer separately. If the Worker cannot enforce the preflight, reject routes requiring it before packing.
- Keep checkpoint quantization metadata in model_arch_config. Use quantization_config only for online quantization arguments. Re-run the installed portable lane and both hardware tiers after changing loader fixtures.

### 0.36 native ownership and verification

- Re-export HYV4 Flash text and VL config classes from Core. Test both AutoConfig and vLLM get_config, including the flat VL format. Do not register duplicate models during config parsing. Prefer the official DSpark sample_markov_chain when present. Preserve fallback for recurrent heads and incompatible providers.
- Normal Qwen4 PLE lookup uses Core forward. Lookahead calls ple_ngram_ids with the current tensors. Derive the layer name from the .ple_embedding prefix. Exercise preload, reload and transfer in isolation and after plugin registration.
- Validate HiSparse owner binding with the native owner argument and rollback tests. Observe both torch.Stream and torch.cuda.Stream using stream_id. Component lifecycle evidence does not certify model-level sparse attention.
- Run portable on a Linux checkout with actual Git symlinks. Check the installed tier in addition to focused source tests. Keep previous failures linked to the revision that produced them.

### Native HiSparse and HYV4 on vLLM 0.36

- Bind the host pool with bind_host_cache and use the Core handle for request offsets, valid rows and device sources. Test pitched GPU pages plus pinned host updates across changed-input capture and replay.
- Validate both a small QSA cache and an MTP3 union of 4 × 2051 rows. Bind the resolver and gather before capture. Keep Core gathering unless the shared Adapter capacity check selects its private resolver and the companion gather is registered. Record both operators in the device test and verify actual misses on changed-input replay.
- Exercise SlimQuant after general plugin discovery and test the INT8 PLE path with new graph inputs. On gfx936 run BoltOps from the installed physical package directory and require all five token sizes. Keep FP8 KV format tests separate from FP8 checkpoint eligibility.

- For 0.36 HY4, retain upstream text and VL registry entries, DFly factory and HiSparse handlers. Check both extension and capability selection in fresh processes. Round-trip config serialization and test deliberate owner replacement without changing production bindings. Run isolated -I -S tests in a real installed Python environment with packaging present in purelib.

### Static EPLB on Core 0.36

- Preserve native initial placement and dynamic rebalancing. For an explicit static plan on a linear loader, use Core's per-layer IDs, placement reader, weight views, communicator and router. Check rank agreement before transfer and fail before any request is served on mismatch. Avoid forward hooks and per-model switches.
- Run the two-rank replay with replica and scale checks. Then compare a BF16 checkpoint with the identical EP and TP topology, switching only the initial placement. Record the source of the loads. Synthetic counts qualify the transfer path, not throughput.
- Verify the 0.36 KV reclaim decision, the asynchronous should_schedule predicate, deferred sampling and distinct prefill-token and decode-request graph limits. Check the constructor's defining module for IPC reload tests with plugin registration active.

## vLLM 0.36 权重加载和升级验证

- 日常使用官方 `vllm serve /models/Qwen3-8B`。不要默认加加载参数、平台选择变量或可见卡掩码。CI 仅在隔离并发作业时指定分配的卡。按实际挂载点确认文件系统，不能根据目录名或卡型猜测。
- 分开计时主干加载、MTP 加载和服务就绪，预取结束仅代表预取完成。先查 Core 的 `is_unused_checkpoint_weight`，已有实现则沿用。补充时由 Core 的 `get_spec_layer_idx_from_weight_name` 识别草稿层，按真实加载器保留共享嵌入、输出头、量化尺度和混合分片。禁止按目录、固定层号或分片编号裁剪。总控关闭或层范围不确定时保留完整加载路径。用真实索引和 Core 加载器核对过滤前后的有效权重集合。
- 对同一个 checkpoint、精度、TP、图模式和 KV 预算轮换四组。默认不传参数，多线程只传 `--model-loader-extra-config '{"enable_multithread_load":true}'`，预取只传 `--safetensors-load-strategy prefetch`，顺序读只传 `--safetensors-load-strategy eager`。多线程默认 8 个线程，受分片数限制。禁止与 prefetch 或 eager 组合。加载 eager 不关闭图，不能换成 `--enforce-eager`。
- 本地 NVMe 保留默认。两台机器 Qwen3-8B 的 8 线程比预取快 0.01–0.72 秒，35B MoE 换卡后排序会反转。ParaStor 上 8B 预取约 137–140 秒，多线程约 140–185 秒，主机内存足够时优先试顺序读（11–17 秒）。按并发 rank、同时启动实例和最大分片预留主机内存。更换文件系统、存储负载、分片或版本后重测。
- 区分权重读取、模型初始化、编译、就绪和第一条有效回复。记录实际命中日志、缓存冷热和 HumanEval 32 逐题差异，不能相加重叠阶段或把预取线程耗时当权重耗时。单次最快不改变全局默认。新策略必须通过同一批功能和精度检查。
- 同配置复用一个服务完成健康检查、短长请求、图回放和精度。不同配置同时占用独立空闲卡，避免共享盘被并发读取压满。多轮同权重且显存充足可复用官方 `vllm preload` 和 `--load-format ipc_cache`。校验命中、禁用静默回退、单列守护进程初始化时间，结束时只回收本作业的服务、守护进程和私有缓存。

### Curated v0.36 cross-branch optimizations

- In `HcuFlashAttentionImpl`, delegate `logits_soft_cap > 0` or causal `sliding_window != (-1, -1)` to Core `vllm.v1.attention.ops.triton_unified_attention.unified_attention` over the existing 4D paged KV cache (`LBNHC`/`LBHNC`, BF16/FP16/`fp8_e4m3`/`fp8_e5m2`), keeping zero-softcap full attention on local DTK FlashAttention. Guard `mixed_pd` with `self.sliding_window == (-1, -1)`, keep class default `sliding_window = (-1, -1)` for bare-instance tests, and avoid extra scale caches so HIP Graph replay stays self-contained.
- Route `encoder` and `encoder_only` (BGE/BERT) through `_forward_encoder` + `_run_vendor_varlen` with K/V zero-padded to `_VARLEN_KV_TILE = 256` and device-side unused-tail masking, preserving DTK capture host-sync protection and `PIECEWISE` graph compatibility without importing `AttentionType` at module import time. In `e5m2_scales._scale_rows`, enable `MASK_PADDING` with `cu_seqlens_q.contiguous()` for `float8_e4m3fn` so shrinking valid-token batches during graph replay never overwrite tail padding rows.
- For HY4 Flash, reuse compact logical SWA window indices across layers per stream outside capture (`swa._logical_window`, guarded by `torch.cuda.is_available()`) and launch one arch-agnostic Triton kernel (`swa_graph.write_window`) during capture; fuse IndexPool key/scale scatter into one 64-bit cross-page kernel (`indexpool_ops._write_pool_rows`). Under PCP prefill with `fp8_ds_mla`, import `in_piecewise_cudagraph` from `vllm.forward_context` (not `vllm.compilation.cuda_graph`) and gather encoded 656B rows through Core `vllm.v1.attention.ops.pcp.maybe_gather_indexer_k`.
- Lift forced `enforce_eager=True` on V4.1 Host Engram once Core `Engram._create_embedding` SHA256 matches, and gate DP8 MiniMax3.1 Verify8 small batches (`1, 2, 4, 5, 6`) strictly on `msa_selector == "flash_mla"`.
- When curating optimizations across branches into `main`, drop features already native in Core 0.36 (static EPLB, `RoutedExperts`/`gpt_oss` scale mapping, removed `aiter_sample`) as well as legacy precompiled binary blobs or custom-env workarounds. Verify with `--tier source`, `--tier qualify-<arch>`, `test_curated_branch_opts_hcu.py` (parity + changed-input HIP Graph replay), and pure official `vllm serve` runs (BGE-M3 `FLASH_ATTN` vs `TRITON_ATTN` cosine, `Qwen2.5-14B` `FLASH_ATTN` + `fp8_e4m3` HumanEval 32, and `Hy4-flash-Channel-INT4-w4a8` TP4 Breakable HIP Graph + HumanEval 32 — note Hy4's `chat_template.jinja` delimits reasoning with `</think:opensource>` under default `reasoning_effort='high'`).
- Curate pure-source `v0.28.1-dev` optimizations default-on under the global master switch (`VLLM_HCU_USE_CUSTOM_OPS`, no redundant env vars) while excluding `gfx936`-only precompiled `.tgz`/`.so` assets (`#705`/`#706`/`#709`), v0.28.1 scheduler patches (`#707`), and fixes already native in Core 0.36 (`#712` tokenizer bound):
  - Wire whole-prefill `aiter.ops.ck_gdn.ck_gdn_prefill` (`gdn_ck_prefill.py`) inside `HcuChunkGatedDeltaRule.forward_native` under `gdn_master_enabled()` + `requested_backend("prefill") == "hcu-aiter"`, reusing `GDNAttentionMetadataBuilder._build_chunk_metadata` CPU bounds (invalidated on graph capture) and stream/snapshot-scoped INT64 `cu_seqlens`, with bounded 32768-token grouped carry (`plan_groups`) across both `gfx936` and `gfx938` (`head_dim == 128`, `1 <= h_v // h_qk <= 4`, `transpose_state=True`).
  - Pad 512-element BF16/FP16 rows (`kv_heads * head_dim == 512`, e.g. `2 x 256`) in `attention/prefill_gather.py` to stride 544 under `optional_custom_ops_allowed()`, preserving bit-exact `cp_gather_cache` + `flash_attn_varlen_func` parity.
  - Eliminate Core `Qwen2_5_VisionAttention.forward`'s Q/K `.contiguous()` copy via `qwen_vision_rotary.py` (hooked in `qwen3_vl_tie_embeddings._publish` under `optional_custom_ops_allowed()`), invoking installed `flash_attn.ops.triton.rotary.rotary_kernel` directly on the zero-copy `.squeeze(1)` strided view into contiguous output for any NeoX FP16/BF16 `head_dim <= 256` without FP32 compute or hooks.
- Curate Qwen4 branch optimizations backed by prebuilt installed `aiter` / `boltops` wheels (default-on under `VLLM_HCU_USE_CUSTOM_OPS`, zero new env vars, zero vLLM source edits), while dropping v0.33 private `low_latency_*`/`dspine2` stacks, custom `.hip` builds, and QSA/ReplaySSM fixes already native in Core 0.36:
  - Wire `aiter.ops.fla.fused_gdn_conv_ssm_mtp_decode` (`gdn_mtp_fused.py`) inside `HcuQwenGatedDeltaNetAttention._forward_core_decode_spec_fused_norm` (`gdn_decode.py`) for non-ReplaySSM GDN MTP decode (`Q=1..8`, `head_dim=128`, `ssm_state` FP32/BF16, `NULL_BLOCK_ID=0` safe, retained geometric FP32 Q/K scratch buffers for HIP Graph safety; 1.12x-7.68x on `gfx938` and 1.60x-9.16x on `gfx936` vs Core fused MTP decode, accelerating both Qwen4 and Qwen3.5).
  - Wire `aiter.ops.fla.gdn_conv1d_prefill_mixed` (`gdn_conv1d_prefill.py`) inside `gdn_conv1d.py` (with host `GDNAttentionMetadataBuilder.build` max-length caching cleared during capture) for `gfx936` BF16 pure-prefill `dim=8192` batches (`512..10240` tokens, `min_len >= 3`, 3.41x-9.96x bitwise-exact speedup) while keeping `gdn_conv1d.check_owned()` and `mamba_prefill_checkpoint` intact.
  - Wire `boltops.generic.triton.hc_combine._hc_combine_norm_row_split` (`qwen4/hc_combine_norm.py`, activated in `qwen4_qsa_activation.py`) through an opaque `torch.library.custom_op` for `rows >= 512` on both `gfx938` and `gfx936` (1.15x-2.14x on `hc_combine_norm`, zero decode regression).
  - Wire selective `aiter.ops.skinny_lm_head` (`skinny_bf16_gemm` + `skinny_bf16_gemm_argmax`) and 8-group `torch.bmm` (`skinny_lm_head.py`, activated in `extension.py`) on `LogitsProcessor._apply_head` and `get_top_tokens` strictly for measured-faster BF16 shapes (`gfx938` `N=62080` `M<=64`, `N=124160` `M<=128`, `N=248320` `M<=2`; `gfx936` `N=248320` `M in 17..31|33..48` skinny and `64..512` grouped BMM), honoring `VLLM_BATCH_INVARIANT`, padding masks, and `VLLM_HCU_USE_CUSTOM_OPS`.
- Curate cross-branch Wave 4 official-first / zero-binary optimizations (default-on under `VLLM_HCU_USE_CUSTOM_OPS`, zero new env vars, zero vLLM source edits), rejecting regressions proved on current DTK wheels (e.g., `cbcdd1c3` >40-row E5M2 QSA chunking is 0.63x-0.85x slower now; Core `fused_sigmoid_gate_mul` is 0.28x-0.38x slower at `M<=512`):
  - Enable Core 0.36's official Triton `fused_qk_rmsnorm_rope_gate` on HCU (`qwen3_next_qk_rope.py`, activated in `extension.py`) across all `Qwen3NextAttention` models (Qwen3-Next / Qwen3.5 / Qwen3.6) and all HCU architectures when `supports_fused_qk_norm_rope_gate` holds and `VLLM_BATCH_INVARIANT` is off (4.33x-15.72x inside HIP Graph across `M=1..2048` with exact BF16 parity and 0.0 MRoPE replay diff).
  - Default Core's `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1` on HCU (`shared_experts_stream.py`, activated in `extension.py`) only when `optional_custom_ops_allowed()` is true and the env var is unset (honoring `VLLM_HCU_USE_CUSTOM_OPS=0` and explicit `VLLM_DISABLE_SHARED_EXPERTS_STREAM=0`), eliminating 17-22 us/layer FULL HIP Graph aux-stream barriers across shared-expert MoE models.
  - Reuse the Qwen4 G12/MMAC FP8 reader during Qwen4 MTP first mixed prefill (`attention/qwen4_mtp_prefill.py` + `attention/qwen4_qsa.py`, keeping FULL-graph decode strictly target-only) and preserve BF16 unquantized shared-expert SiLU eager arithmetic (`moe/qwen4_shared_activation.py`), both wired in `qwen4_qsa_activation.py`.
  - Bind HY4 Flash single-group biased sigmoid router shortcut (`models/hy_v4_flash/single_group.py` in `core_moe.py`) under `optional_custom_ops_allowed()` when `num_expert_group == 1 and topk_group == 1`.
- Curate Wave 5 cross-branch optimizations from `proj_033_glm54_W4A8_FP8`, `v0.33.0`, and `v0.28.1-dev` (default-on under `VLLM_HCU_USE_CUSTOM_OPS`, zero redundant env vars, zero vLLM source edits), rejecting single-model bespoke `--enforce-eager` engines (`glm54_c4` hardcoded `H=6144` / 147K USERPTR host KV) and deferring large multi-node RDMA Mooncake P/D protocol rewrites for dedicated multi-node qualification:
  - Generalize `proj_033_glm54_W4A8_FP8`'s token-major BF16 value BMM to a model-agnostic shared `MLAAttention._v_up_proj` hook (`mla_value_bmm.py`, activated in `extension.py`) strictly for `gfx938`, BF16, `H >= 16`, `M >= 1000`, `K % 32 == 0`, `N in {128, 256}` (1.11x-2.07x vs `torch.bmm` in HIP Graph replay across DeepSeek TP2/4/8/DP and GLM-5 shapes; preserving official AITER FP4/FP8/tuned-BF16, AMX, and LoRA).
  - Clean the shared DeepEP low-latency buffer once per forward in `moe/ct_w4a8_prepare.py` (`_clean_shared_buffer_once`, from `v0.28.1-dev` #301, matching `channel_fp8_prepare.py`), eliminating per-layer EP barriers in `deepep_auto` while failing loudly on intra-forward geometry changes.
  - Prepack PCP8 W4A8 MegaMoE weights to DeepGEMM's 5D MLS format at load time (`moe/dsv41_w4a8_megamoe.py:_prepack_mls`, from `v0.33.0` #855) and add forward-compatible `hcu_adapter.bridges.vllm_mhc.fuse_mhc_available()` gating with `_load_mhc_stage2` fallback in `rms_int8.py` (from `v0.33.0` #816).
  - Wire HCU MMAC BF16->FP32 small-M GEMM (`dsv41/bf16_fp32_mmac.py`, from `v0.28.1-dev` #301) into `dsv41/compressor_gemm.py` with hardware-verified per-arch max-M limits (`gfx938`: `N=256/512/1024` `M<=64`, `N=2048` `M<=32` -> 1.26x-10.90x; `gfx936/gfx928`: `N=256/512` `M<=64`, `N=1024` `M<=32`, `N=2048` `M<=16` -> 1.58x-3.77x; cos=1.0000000, capture-safe once compiled).
