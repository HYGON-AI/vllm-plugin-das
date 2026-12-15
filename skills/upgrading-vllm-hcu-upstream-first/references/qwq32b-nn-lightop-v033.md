# QwQ dense port

## Stage every exported shard on CPU

For an NN-marked model, copy every tensor in the current output shard to an
independent CPU allocation, including ordinary embedding, norm, bias and
buffer tensors. Apply `contiguous_format` only to NN logical views. Do not
leave ordinary device tensors for the serializer to stage implicitly, and do
not change the original state-dict tensors or live Parameters. Unmarked models
and state-dict-only checkpoint facades still delegate to the official saver.

Keep Core's alias filtering, filename rendering, shard-size boundaries and
oversized-tensor behavior. Release all CPU copies before staging the next
shard. Extend weak-reference lifetime checks to mixed NN/ordinary shards,
not only all-NN models. Run `test_nn_sharded_export.py` with `-m 'not hcu'`
for portable contracts and with `VLLM033_HCU_TEST=1 -m hcu` on one free HCU.
Check the actual tensors passed to `save_file`, exact serialized values and
same-instance reload storage/stride/identity for tied and untied weights.
Both device tiers must select the HCU cases; portable runs exclude them.

Do not claim every safetensors version rejects accelerator tensors, or that
every Core revision explicitly stages CPU copies. The tested Core and
safetensors 0.8.0 accept ordinary device tensors in the reference saver.
The regression enforces explicit, bounded CPU staging in this Plugin's NN
export path rather than relying on that version-specific serializer behavior.

2026-12-11 follow-up: portable checkpoint/UVA/NN contracts pass 91 cases,
Core model/composition contracts pass 66, and source CI passes 17. CI selection
and version checks pass 31 cases with 371 subtests. One BW1100 passes all eight
real HCU mixed-export/reload cases. The tested `nn_export.py` SHA256 is
`0ff867e2a5907312d30b1ca4d4baa6ce1fe1c9c1786f5d51c5803f4e3a60dfbf`.
The unchanged TP2 serving script passes health and 32-token generation with
FLASH_ATTN, fp8_e4m3 and FULL_AND_PIECEWISE Graph. Runtime source fingerprints
are unchanged, and both allocated cards return to 3 MiB. The original SIGTERM
shutdown still force-terminates workers/EngineCore and emits nanobind warnings;
this is not clean-shutdown qualification. No HumanEval is rerun. Source Python
uses existing installed native binaries; the installed package version alone
does not identify the candidate source.

Keep QwQ-only Skill links, entry-point expectations and source-test declarations
separate from GLM4's additions. This allows the two PRs to merge without dropping
either provider, adding GLM4 features to this branch or weakening exact inventory
checks. A synthetic union with GLM4 head `6af7b63c` passes 169 NN/checkpoint/cache
contracts, 77 model/composition contracts and 50 source contracts. These groups
overlap and are not an additive unique-case count or a combined-model GPU run.

## Respect the Core SwiGLU opt-out

Use Core's `SiluAndMul.enabled()` policy before replacing a QwQ MLP's
activation. With `custom_ops=["all", "-silu_and_mul"]` or `["none"]`, retain
the original Core activation instance and its native/compiled-native path.
Keep the independent NN linear-weight optimization enabled. Explicit
`["none", "+silu_and_mul"]` still selects the LightOp provider.

The QwQ subclass must inherit Core's `forward_native`; only its CUDA/HIP
methods call the LightOp custom op. Do not alias native to a vendor operator:
Core can select native when custom ops are disabled, including for direct
construction of the subclass. Log the selected SwiGLU policy accurately.

Run `tests/vllm033/test_qwq_admission_cpu.py` with real Core configuration and
dispatch, while an import guard makes LightOp unavailable. Cover BF16 decode,
prefill and batched inputs, exact native output and input preservation,
disabled-op bookkeeping, original activation identity and retained NN layout.
Enabled CUDA/HIP dispatch tests use a vendor leaf double; they do not qualify
LightOp numerics or device Graph execution. Model-construction tests isolate
base-model allocation and TP identity, not the dispatch or NN implementation.

2026-12-11: the pre-fix source fails all eight opt-out checks; the two enabled
construction controls pass. After repair, the 14 new cases pass and the
selected QwQ/admission/activation/composition/NN/UVA/export CPU regression
passes 104 cases. These are source-Python CPU contracts using installed native
binaries, not a rebuilt wheel or a new full-model accuracy result.

The source tier also passes 17 cases. A subsequent BW1100 TP2 startup uses
the unchanged model script: FLASH_ATTN, fp8_e4m3 KV, default compiled Graph,
hermes/deepseek_r1 parsers, 16384 batched tokens and 64 sequences. Health and
one HTTP generation request pass (32 completion tokens). The effective Core
configuration has base mode `none`; both rank graphs retain NN source
locations and 64 native SiLU calls, with zero LightOp custom-op calls. This
qualifies the native opt-out path, not an explicitly enabled LightOp device
run. The tested `qwq_dense.py` SHA256 is
`2873765d46db1fc5508f4db12e83783b66afbdf6c3b231cc0a0e3059cfadb4e3`.
All runtime-source and serving-script hashes match before/after. The legacy
helper's aggregate remains false because the Skill documentation changed its
Git-status fingerprint during startup; keep that raw receipt and the separate
runtime-hash comparison instead of rewriting it or claiming every gate passed.

The original script's SIGTERM cleanup still logs `EngineDeadError`, forced
EngineCore termination and nanobind leak warnings, as in the preceding
startup run. Both allocated cards return to 3 MiB / 0% utilization, with no
remaining service/worker or listener. Startup, request completion and resource
release pass; clean shutdown is not qualified. HumanEval is not rerun at the
user's request. This fix and its tests use AI assistance; remote CI remains
a separate gate.

## Preserve live NN storage during sharded reload

The sharded saver fix alone does not qualify in-place reload. Core's original
subtensor filter uses a flat view which rejects NN strides. Keep Core's actual
load implementation for file/source selection, iteration, dtype conversion,
padding and missing-key checks. Only for NN-marked parameters, call it through
a per-call read-through loader view with an alias-aware subtensor filter.
That filter returns original logical tensor views, not contiguous copies.
Never temporarily patch the global filter or the caller's loader instance;
concurrent ordinary-model loads must retain Core behavior. Validate both save
and load owners/signatures before publishing, and health-check both afterwards.

Run tests/vllm033/test_nn_sharded_export.py on each model branch and their
combined provider import overlay. Cover repeated loading into the same NN
model, exact values and forward results, Parameter/storage/stride identity,
parameter/buffer aliases, mixed UVA/NN parameters, custom filenames/shards,
source overrides, padding/dtype handling, failures and concurrent ordinary
loads. Do not replace this with loading into a newly constructed model.

2026-12-11: selected CPU contracts pass (Distill-Qwen 93, QwQ 98; combined
NN/UVA/export/reload contracts 79). The original five-case review probe now
passes every control, fresh-load and same-instance-load case. On one BW1100
HCU, both actual NN methods retain weight/bias storage across two checkpoint
reload waves each; 12 changed-input Graph numerical checks pass in total.
This is a small projection component probe, not full-model startup,
HumanEval, an HTTP weight-update endpoint or pinned-memory UVA qualification.

## Preserve UVA-offloaded storage

When Core marks a Parameter `_vllm_is_uva_offloaded`, skip NN repacking and
retain its original layout, storage and GEMM dispatch. Do not assign a device
copy to `.data` while retaining the UVA flag: Core's loading context only
rebuilds the mapping if the replacement loses that flag. Non-offloaded weights
still use NN packing; no attention, KV dtype or serving flags change.

Run `tests/vllm033/test_nn_uva_offload.py` with the real Core and Adapter.
CPU tests check backing storage, offset, stride, loader attributes, dispatch,
values and reload; a meta-device test enters Core's real
`device_loading_context` and verifies storage identity, not only Parameter
identity or remap count. These contracts do not measure pinned-memory UVA on
HCU, full-model peak memory, throughput or offloaded-model HumanEval accuracy.

2026-12-10 follow-up: the real loading-context storage assertion fails at
pre-fix `d17c6f72`. After the guard, 81 selected CPU contracts pass, including
15 new UVA/control cases, real Core pooling conversion, state-dict-only
GLM-compatible export and bounded shard-copy lifetime checks. Core source is
`3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d`; its loading-context source file is
unchanged from review baseline `6d95a597`. Tests use source Python with existing
installed native binaries, devices hidden; they are not a newly rebuilt wheel
or a repeated full-model accuracy run.
An isolated combined-provider import overlay also passes 53 CPU cases for
both methods' UVA guards and shared sharded export; this is not combined
entry-point activation or full-model qualification.

## Publish redacted evidence only

Archive raw logs outside Git before preparing public validation evidence.
Replace personal/environment paths and RFC1918 addresses consistently across
logs, receipts, commands and task configs, without changing source hashes,
model parameters, numerical results or failure messages. Keep JSON keys unique.
The source-tier privacy regression scans the complete QwQ evidence directory,
including ignored-but-tracked `.log` files. A follow-up commit cleans the
current tree only; do not claim it erases prior Git history, and do not force
push or rewrite shared history without separate authorization.

## Preserve Core conversion subclasses

The NN saver must retain Core's state-dict-only checkpoint contract: if a
checkpoint has no callable `named_parameters`, delegate it untouched to the
official saver. This includes GLM's logical-checkpoint export facade. Compare
real safetensors filenames, keys and values against the original saver.

Allocate derived dispatcher classes normally rather than returning a separate
causal-LM instance. Core's `as_embedding_model` must retain its converted class,
initializer and real pooler, including unrelated checkpoints and disabled NN.
Converted subclasses keep the official Core construction path; NN dispatch is
limited to direct construction of the registered generation class.
Run the real Core conversion regression in `test_qwen2_composition.py` on both
standalone branches and their combination. Only base-model weight allocation
is isolated; CPU conversion checks are not a new model accuracy result.

Fix028 baseline and separate QwQ shared operators from Kimi/MoE/GDN/MTP-only changes.
Keep official033 Qwen2 model, TP loading axes and Parameters. NN packing after loading must preserve logical shape, QKV/gate-up/row shards, bias, Parameter identity and reload storage; GEMM alone does not validate loading.
Scope LightOp SiLU to admitted QwQ MLPs. Check output-first ABI, fake metadata, compiler/Graph and model gates separately. Keep current official compiled RMSNorm ownership.
Core already documents deepseek_r1 for QwQ: split reasoning from final code before HumanEval. A parser-only offline rescore is not a fresh evaluation.
Preserve each host's backend/KV/prefix recipe and native architecture. Keep startup, scoring, dispatch evidence and clean shutdown separate; do not invent missing historical fingerprints.
See [commands, results and limits](../../../docs/validation/qwq32b-v033/README.md).

## Review follow-up: composition, admission and export

Use the shared `qwen2_registry` / lazy `qwen2_dispatch` owner with Distill-Qwen,
not two competing replacements for Core's Qwen2 registration. Keep those shared
files and `nn_export` identical across the two model PRs. Each entry point owns
its exact model route and compile factor, with foreign-owner and fork checks.
Unrelated models and disabled custom ops construct the actual official Core
class. The target is the exact `QwQ-32B` checkpoint basename plus audited model
geometry, not any parent path containing `qwq`. In particular,
`/mnt/qwq-experiments/DeepSeek-R1-Distill-Qwen-32B` must retain Core behavior,
including LoRA admission, without importing the QwQ providers.

The target constructor installs a guarded official sharded-save wrapper.
NN-marked Parameters are copied to contiguous logical-order CPU tensors only
for export; identical aliases share that copy. Partial or differently typed
storage aliases are rejected before writing incompatible duplicate shard keys.
For marked models, stream one shard's CPU copies at a time using Core's byte
split policy and filename renderer with the official safetensors serializer.
Keep Core filtering for ordinary storage groups and its smallest-key rule for
identical NN aliases. Release copies before converting the next shard; explicit
`max_size` bounds extra NN copies by a shard or one oversized tensor, whereas
`None` retains Core's single unbounded shard. Test weak-reference lifetimes,
default/custom patterns and oversized shards against the real Core saver.
Core retains sharded file iteration and copy, with the per-call NN-aware
filter described above for in-place reload. Never replace ordinary state_dict
views with copies, mutate live packed Parameters during export, or duplicate
the packed model on the GPU. Keep non-NN models on the original saver.

Run `tests/vllm033/test_qwen2_composition.py` on each standalone branch and the
combined installation. Retain the real Adapter lifecycle, both activation
orders, target/fallback/disabled cases and existing OS-fork negatives.
`test_qwq_admission_cpu.py` checks the real constructor's LoRA isolation with
only allocation mocked. `test_nn_sharded_export.py` reproduces the original
stride failure and round-trips through the actual Core saver and loader,
including aliases, untouched live NN strides/storage, and owner refusal.
CPU review regressions do not qualify new device, model, HumanEval or
performance runs; preserve historical scores under their original source heads.
