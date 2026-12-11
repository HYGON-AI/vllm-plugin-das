# DeepSeek-R1-Distill-Qwen-32B dense optimization port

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

2026-12-10 follow-up: the new storage assertions fail at pre-fix `32861b5e`.
After the guard, 76 selected CPU contracts pass, including 15 new UVA/control
cases, real Core pooling conversion, state-dict-only GLM-compatible export and
bounded shard-copy lifetime checks. Core source is `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d`;
its loading-context source file is unchanged from review baseline `6d95a597`.
Tests use source Python with existing installed native binaries, devices hidden;
they are not a newly rebuilt wheel or a repeated full-model accuracy run.
An isolated combined-provider import overlay also passes 53 CPU cases for
both methods' UVA guards and shared sharded export; this is not combined
entry-point activation or full-model qualification.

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

For the unquantized BF16 Qwen2 checkpoint (5120 hidden, 27648 intermediate,
64 layers, 40 query heads / 8 KV heads), retain official model, checkpoint,
TP loader, scheduler, cache and RMSNorm ownership. This is not DeepSeek-R1
MoE/MLA and does not qualify quantized checkpoints, LoRA or batch-invariant mode.

Legacy NN layout originated in Plugin commit `3e119f0`. Instead of copying
legacy `linear.py` / `parameter.py`, the model-scoped provider preserves each
official logical `[N,K]` Parameter and its loader/dimension metadata, then
packs a contiguous `[K,N]` physical backing after loading. The private method
uses `matmul` / `addmm` against that backing. Re-loading copies into the same
logical Parameter. No checkpoint axis, global Linear class or Core file changes.

Legacy LightOp SwiGLU (`cf25784`, `09d56cd`, `d30e90c`, `de83182`) only overrides
HIP dispatch. Both actual reference and target commands disable this custom op
and use official compiled native SwiGLU. Do not force-enable a vendor activation
through `forward_native`: that changes the reference execution policy. An initial
forced-SwiGLU diagnostic was stopped and its partial evidence retained separately;
it does not qualify the final NN-only provider. Keep official compiled RMSNorm:
`e2ca308` / `93df347` retain official IR and residual rounding ownership.

`distill_qwen_activation` publishes a lazy Qwen2 model composition. The exact
Distill-Qwen-32B model basename and geometry must match; other Qwen2 models
delegate to the official constructor without installing dense providers.
Foreign registry owners are refused. Publication uses the Adapter's process-local
lifecycle, checks its registry owner and binds policy/source identity to
the compile cache. Change provider policy only in a fresh process.

### Review follow-up: shared registry and sharded export

Distill-Qwen and QwQ share `qwen2_registry` and one lazy
`qwen2_dispatch:HcuQwen2ForCausalLM` registration. Each entry point adds only its
own exact-basename route, enabled getter and compile factor. Both discovery
orders use that same owned registry object; unrelated, disabled or
geometry-mismatched checkpoints instantiate the official Core model directly.
Do not accept another extension merely because its class name resembles ours.
Keep the two shared source files identical when carrying either model PR.

The target constructor installs `nn_export` before packing. Only Parameters
marked by the NN post-load hook receive contiguous logical-order CPU copies at
the official `ShardedStateLoader.save_model` boundary. For marked models only,
the Adapter-extension wrapper follows Core's byte-based split policy and calls
Core's filename renderer plus the official safetensors serializer. Core filters
ordinary storage groups; identical NN aliases retain its lexicographically
smallest key, with one copy made only when that tensor enters the current shard.
Release that shard before converting the next. With explicit `max_size`, added
NN CPU copies are bounded by one shard or one oversized tensor, not the model;
`max_size=None` still means one unbounded shard, matching Core's API. Regress
copy lifetimes with weak references and compare real filenames/keys/values to
Core for default/custom patterns, small/oversized shards and tied parameters.
Partial/differently typed storage aliases are rejected before serialization;
they are not silently converted into incompatible duplicate shard keys.
Live Parameters, strides, ordinary
`state_dict` views remain unchanged. Core owns sharded file iteration and copy;
the per-call NN-aware filter described above also permits in-place reload.
Do not implement this by globally making `model.state_dict()` return copies:
Core uses those views as load destinations. Do not temporarily repack live
weights or allocate a second packed model on the GPU. Reject foreign saver
owners or signature drift; retain process-local/fork ownership checks.

`test_qwen2_composition.py` discovers the model entry points declared by the
checkout and exercises both publication orders, target/fallback dispatch and
disabled policy through the real Adapter lifecycle. Run it again on the combined
Distill-Qwen/QwQ tree. `test_nn_sharded_export.py` reproduces the original Core
stride failure, then covers real sharded save/load, aliases, logical values,
live storage/stride preservation, ordinary-model passthrough and owner refusal.
These CPU tests do not repeat service, Graph, HumanEval or performance
qualification; the original full-model cohort below remains bound to its
original source head.

The legacy switch `VLLM_USE_NN` defaults on for this admitted model. Explicit
`VLLM_USE_NN=0` or `VLLM_HCU_USE_CUSTOM_OPS=0` disables this provider.
These switches do not change KV dtype,
attention backend or RMSNorm policy. Record opt-outs as separate control arms,
not acceptance for the enabled port.

Keep the original serving recipe: HND, TP1, FLASH_ATTN, fp8_e4m3 KV, bfloat16,
prefix caching, context 131072, batched tokens 16384 and max sequences 64,
with the default FULL_AND_PIECEWISE Graph. `deepseek_r1` reasoning parsing is
used by the accuracy entry point; never score hidden thought as final code.

Regression entry points:

- `tests/vllm033/test_distill_qwen_dense.py`: real Core parameter/load/reload
  axes, bias and batch shapes, official activation/norm object ownership, switches, lazy
  publication, cache identity, late/foreign-owner refusal and failure latching.
- `tests/vllm033/test_package_boundary.py`: declared and built-wheel entry point.
- `tests/vllm033/test_distill_qwen_dense_hcu.py`: ten matrix/bias cases against
  independent FP32 references with changed-input Graph. Includes the LM-head
  matrix size as an extra numerical shape; the model does not repack its LM head.
  Actual QKV, attention-output, gate/up and down projections are all covered.
  Device-tier selection includes gfx938; portable excludes this suite.
- Model-project `tool/probe_distill_dense.py`: real projection/LM-head shapes,
  native numerical comparison, changed-input capture/replay, warmed timings.
- Original `test.sh` / `acc.sh`: target-hardware serving and complete 164-task
  HumanEval with fixed dataset, sampling, parser and isolated scorer.

## Qualified cohort: 2026-12-09, nmz30 / BW1100 / gfx938

The model project is `vllm033-DeepSeek-R1-Distill-Qwen-32B`; paths below are
relative to that project, not this Plugin checkout. Reference 28 and final 33
ran serially on physical GPU 4, using the existing `test.sh` command unchanged.
The final service used port 8203 and `deepseek_r1` reasoning parsing:

```bash
export HIP_VISIBLE_DEVICES=4 CUDA_VISIBLE_DEVICES=4 VLLM_KV_CACHE_LAYOUT=HND
vllm serve /llm-models/deepseek-r1/DeepSeek-R1-Distill-Qwen-32B \
  --trust-remote-code --tensor-parallel-size 1 \
  --attention-backend FLASH_ATTN --kv-cache-dtype fp8_e4m3 --dtype bfloat16 \
  --enable-prefix-caching --max-model-len 131072 \
  --max-num-batched-tokens 16384 --max-num-seqs 64 \
  --host 127.0.0.1 --port 8203 --served-model-name default_model \
  --reasoning-parser deepseek_r1
```

Use the project `test.sh` inside its matching runtime to construct the three-repo
source overlay; the equivalent CLI alone does not select these source checkouts.
This cohort used Core `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d`, Adapter
`b9c0a9f863df6cced8cc2977f198b61b7d90f087`, Plugin base
`0223ab6f62b0d1a02edc6d71d42201713677bd10` plus the archived NN-only patch.
Actual reference Plugin was `f789800ede5cd7ae095295423f199704dc922a11`, not
the newest 28 maintenance head. Python overlays used the target container's
existing native libraries (Torch 2.13 / DTK 2610); this is not qualification of
a newly rebuilt complete wheel installation.

Final gates:

- CPU/package/loader/RMS/cache/CI/tool checks: 107 passed, 350 subtests passed.
- Real HCU numerical and changed-input Graph checks: 10 passed; warmed probe:
  15 cases passed. The earlier 16-case log included rejected SwiGLU diagnostics
  and must not be counted as final evidence.
- Original service: ready, with FULL_AND_PIECEWISE Graph. Archived actual graph
  confirms NN matmul/addmm, official native SwiGLU and official RMS IR.
- Complete HumanEval: reference **143/164**, final **143/164**,
  single-sample pass@1 **87.1951219512%**, aggregate delta **0**.
  Both contain 164 unique tasks and zero request errors, with identical problem,
  test, input-message and per-task input-token fingerprints. EvalScope 1.15.1;
  batch8, seed42, temperature0, top_p1, max_tokens30000, timeout6000. The project
  `tool/evaluate_isolated.py` preserves original generation/extraction/scoring
  while running official scorer bytes in restricted, credential-free Docker
  sandboxes. Do not replace this with host execution of generated code.
- Per-task equality is not claimed: nine regressions and nine improvements.
  All nine regressions reached the unchanged 30000-token limit. Final 33 has
  20 truncated failures and one non-truncated failure (HumanEval/163, Test 3);
  all count in the score. Reference has 19 truncated and two other failures.
- Repeated 1024-token prefix: identical output, cache-hit delta 960. All 64
  concurrent short requests succeeded. One request used 131071 input tokens
  plus one output token, total 131072. This is not 64 full-length requests or
  a long-context quality/performance benchmark; actual KV capacity is 546240.
- Coordinator exited 0 after owned-process TERM cleanup; launcher/API/engine,
  evaluator and scorer exited, no scoring workers remained, GPU 4 returned to
  3 MiB. After deliberate TERM, Core logs an output-handler EngineDeadError and
  Triton nanobind reports shutdown reference leaks; preserve these warnings
  rather than claiming a warning-free exit or patching unrelated Core logging.

Full comparisons, task-level reasons, component logs, contract responses and
lifecycle evidence are in `run/single-gpu-20261209_182455/`. Raw generations and
reviews are in `run/reference028-humaneval/20261209_175750/` and
`run/candidate33-nn-only-humaneval/20261209_205345/`. Service log:
`run/20261209_204839-100726/vllm_server.log`. Source/native provenance, frozen
provider hashes, actual compile graph and final patch are in
`run/migration-audit/`. Failed and partial experiments remain separate.
The project `tool/MIGRATION_STATUS.md` records reproduction and publication
status. These results bind this source/runtime cohort; they are not universal
support for other model families, hardware, provider policies or native builds.
