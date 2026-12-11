# QwQ dense port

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
