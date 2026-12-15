# GLM4 BF16 Linear NN layout
Default enabled for this model-local Plugin on gfx936, BF16 glm4, PP1. Core logical weight shape, parameter identity and loader metadata remain [N,K]; post-load storage is contiguous [K,N] viewed as [N,K]. Only selected UnquantizedLinearMethod instances use NN matmul/addmm; no global Core GEMM or loader replacement. Model lifecycle uses the paired Adapter synchronous uni/mp post-load seam. Batch invariant execution and PP>1 are refused; quantized GLM4 and other model types are not converted. This model-local extension needs the paired Adapter lifecycle API and installed Plugin entry-point metadata; do not infer arbitrary worker/executor compatibility.
Rollback in a fresh process: HCU_DISABLE_OPS=glm4_linear_nn bash test.sh. Changing the flag in a running process does not undo packed weights.
Both enabled and disabled activation publish `VLLM_HCU_GLM4_NN_POLICY` to
Core's `envs.environment_variables`. Its value includes the effective
`glm4_linear_nn` switch and SHA256 of the GLM4 implementation and shared NN
checkpoint boundary. The official AOT factors therefore isolate fresh-process
on/off runs even with the same cache root; equivalent policy can reuse its key.
Foreign factor ownership, a changed source identity or a live switch change
fails the health check and requires a restart. CPU tests exercise the real
`aot_compile_hash_factors()` in both switch directions, not HCU compiled-artifact
execution; the latter remains a separate hardware gate.
The paired Adapter must support `register_post_model_load(..., applies_to=...)`.
GLM4 scope is evaluated before the public Worker/executor admission; unrelated
models, quantized/non-BF16 models and non-gfx936 devices do not opt into this seam.
Only the resolved `runner_type="generate"` opts into NN. Pooling/classification,
draft and unresolved runners retain Core dispatch before hardware or host
admission. In particular, Core's default FP32 pooling score head is not rejected
or repacked, even when its GLM4 backbone is BF16. Explicit BF16 pooling heads
also stay on Core; pooling execution is outside this NN qualification.
With `enable_sleep_mode=True`, retain Core weights and dispatch unchanged: the
post-load repack would allocate outside Core's weights pool, so NN is not applied.
Likewise, any nonzero `offload_config.uva.cpu_offload_gb` or
`offload_config.prefetch.offload_group_size` skips NN before host admission,
leaving CPU/UVA and prefetch weight ownership to Core. This includes UVA-backed
weights that still report an accelerator device. Zero-valued offload settings
retain NN admission only for resident weights. Independently check each
Parameter's `_vllm_is_uva_offloaded` marker both in post-load selection and in
`pack_linear`: marked weights keep their storage, stride and original GEMM,
even when the configuration does not report offloading. An all-offloaded model
does not install the NN exporter. Packing allocates explicit `(1, N)` strides, including
single-output and single-input BF16 Linear layers.

Optimized Worker instances adapt `save_sharded_state` only at the export boundary.
Preflight storage groups without copying weights, deduplicate exact NN aliases
using Core's smallest-name rule, and retain Core's filtering for contiguous
storage groups. Serialize with the official filename renderer and safetensors
format, creating contiguous logical CPU copies only for the current shard.
Release those copies before converting the next shard. With an explicit
`max_size`, additional NN CPU copies are bounded by one shard or one oversized
tensor, not all NN projections; `max_size=None` still means one unlimited shard.
Live parameters, pointers, loaders and normal `state_dict()` stay unchanged.
Reload into either a fresh Core-layout model or the same packed GLM4 model.
Packed Parameters carry `_hcu_glm4_nn_layout`; the shared `nn_export` boundary
recognizes this alongside the Qwen NN marker. A per-call loader view only
adapts `_filter_subtensors()` and delegates actual loading to the original Core
`load_weights()`, retaining file selection, padding, dtype conversion and missing
key errors. Copies target the live logical views without replacing Parameter,
storage, stride, loader metadata or GEMM dispatch. GLM and Qwen install the same
owned wrapper idempotently, in either order; the global filter and each loader
instance remain unchanged. Exact aliases
of a packed weight are written once so the Core loader can deduplicate them.
Distinct views of shared storage involving a noncontiguous tensor are refused
explicitly rather than independently copied into a checkpoint that may not reload.
The instance-local streaming exporter does not invoke the shared NN saver;
installing the shared checkpoint hooks earlier leaves GLM export unchanged. The
logical checkpoint snapshot helper still forwards `named_parameters()` options
and identities. CPU regressions cover composition, tied-weight disk reload,
one/two/three-tensor shard copy lifetimes, and filename/key/value parity with
the Core saver for eight size/pattern combinations, without changing live weights.
CPU tests cover real Core save/load and inference after repacking; this follow-up
does not claim a new full-model GPU export or sleep/wake qualification.
Boundary regressions also cover singleton Linear dimensions, tied-weight
export/reload, unsupported shared-storage views, and offload callback exclusion.
Check hardware admission before NN-only execution restrictions. Non-gfx936 or
undetected hardware must return without rejecting Core PP or batch-invariant
execution and without accessing the worker model. On gfx936, PP>1 or
batch-invariant execution also stays on Core: decline the callback before
Adapter admission, without packing, installing export hooks or publishing an NN
layout. Track each live config by weak reference so engine teardown releases
its health-check record while other active layouts remain protected.
The source CI tier runs
`tests/vllm033/test_glm4_nn_admission.py` without Torch/Core/device dependencies;
these control-flow contracts do not replace the historical model accuracy gate.
When registering `das_hcu_glm4_nn`, keep the exact `EXPECTED_ENTRY_POINTS`
table in `tests/vllm033/test_package_boundary.py` synchronized. Both source
metadata and a freshly built wheel must expose this extension without adding
Core platform/general plugin entry points; do not weaken the exact assertions.
028 source: Plugin52c7bf4 linear.py, feature introduction3e119f0. Reuse official033 loaders and only transform after loading rather than copying the old Linear hierarchy.
Validation2026-12-09: TP2 FLASH_ATTN service and HumanEval145/164=88.41%, versus prior143/164=87.20%; same max_tokens30000, temperature0, top_p1, batch8, seed42. Full Graph/compile model execution succeeded. Real rank0/rank1 computation graphs reference glm4_nn.nn_gemm for QKV/o_proj/gate_up/down_proj. Component BF16 CPU/GPU, changed-input Graph, parameter identity/reload and actual Core QKV/merged/row parameter loaders at TP2/TP8 passed. Source evidence in model workspace tool/glm4-nn-validation; report run/20261209_151400/20261209_152837/reports/default_model/humaneval.json.
This qualifies this model/configuration and NN migration, not all028 shared optimizations, other checkpoints/topologies or a performance speedup. No controlled throughput/latency A/B was run. Retain the user's test.sh command array unchanged; test used physical2,3 and port8203 to preserve original service.


## Reproduce the validated serving configuration
Prepare the three-repo source environment and matched gfx936 native extensions first (the model workspace test.sh does this). Use the same `GLM4_PORT` in the serving and evaluation terminals; both examples default to 8202:

    export GLM4_PORT="${GLM4_PORT:-8202}"
    vllm serve /public/opendas/DL_DATA/llm-models/GLM-4-32B-0414 --tensor-parallel-size 2 --host 127.0.0.1 --port "${GLM4_PORT}" --served-model-name default_model --trust-remote-code --attention-backend FLASH_ATTN --enable-prefix-caching --max-model-len 32768 --max-num-batched-tokens 16384 --max-num-seqs 64

Model dtype resolves to BF16 and KV cache dtype to auto, exactly as the user's script. The NN validation used physical GPUs2,3 and port8203 to leave the baseline service alone. Core3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d; Adapter base2a6f61963edd08ea9a3ec8b80c218a830db7dce4; Plugin base3be495445675bd018ebf75fdec6ecdeb71016d8d. Installed/native/source combinations remain separate qualification boundaries.

In the evaluation terminal, set `GLM4_PORT` to the same value before connecting.
The historical run's port 8203 is evidence only, not a second endpoint for this recipe.

    export GLM4_PORT="${GLM4_PORT:-8202}"
    evalscope eval --model default_model --api-url "http://127.0.0.1:${GLM4_PORT}/v1" --api-key EMPTY --eval-type openai_api --generation-config '{"timeout":6000,"max_tokens":30000,"temperature":0,"top_p":1}' --eval-batch-size 8 --timeout 6000 --limit 164 --work-dir /path/to/results --datasets humaneval --seed 42

AI assistance was used; human review is required before submission.

## 2026-12-11 cache and live-reload follow-up

### Same-directory export after enabling NN

Keep the Worker NN exporter's shard boundaries identical to the official Core
saver, including writing an empty first shard when the first tensor exceeds
`max_size`. Skipping that shard shifts subsequent filenames: overwriting a
Core checkpoint in the same directory can leave a stale final shard and make
the standard loader encounter a duplicate key. Do not delete arbitrary shard
files as a workaround, since other ranks can own files in the directory.

`test_same_directory_export_keeps_core_shard_boundaries_and_cold_reload`
exports through the actual Worker API before packing and overwrites the same
directory after packing. A 48-byte BF16 weight with `max_size=32` reproduces
the boundary. Cover aliases, both Qwen-hook installation orders, Worker/shared
Core saver entry points and `max_size` below/equal/above the weight size or
unlimited. Check filenames, per-file keys, cold-reloaded exact values and
shared Parameter identity. This does not add cleanup guarantees for changed
models or changed shard limits, nor replace device/service/accuracy validation.

The production fixes are `9c3f66c` (AOT policy isolation) and `526d522`
(same-model sharded reload), after merging upstream `a4799be`.
`test_glm4_nn_cache.py` covers the actual Core AOT factors in fresh processes
for on/off/on and off/on/off under one cache root, source identity, duplicate
activation and foreign ownership. `test_glm4_nn_reload.py` covers plain/NN,
fresh/same-model, aliases, both checkpoint-hook installation orders, two
different checkpoint waves, unchanged storage/metadata/dispatch, Core padding,
dtype conversion and missing-key errors. Do not replace live NN views with
contiguous copies merely to pass Core's filter.

With devices hidden, the final source-bound contract groups passed 175 and
50 tests; the source CI tier passed 47. The groups deliberately use
UnspecifiedPlatform for accelerator-style Core GEMM contracts and CpuPlatform
for Core configuration/CPU dispatch tests; they overlap and are not a unique
test count. Core Python source was `3e7a4fe`, with installed native binaries;
its sharded loader matches review reference `6d95a597`.

A separate composition snapshot with QwQ PR #644 `4cfeef2` passed 229 and
69 contract tests plus 50 source-tier tests. Preserve both Skill sections,
entry-point expectations and source-tier test selections when merging; the
shared checkpoint module must recognize both GLM4 and Qwen NN markers.
This snapshot resolves those integration conflicts for testing only: #644's
feature commits were not imported into the GLM4 PR, and either PR landing
first still requires reconciling the other branch before merging it.

On nmz30, `test_glm4_nn_reload_hcu.py` passed on one BW1100 HCU: two different
checkpoint waves and six changed-input Graph replays kept live NN storage and
matched the FP32 reference. The allocated physical card 1 returned to 0% VRAM.
This directly tests NN reload on gfx938, not the gfx936-only GLM4 model
admission; that admission remains unchanged. No new whole-model startup,
cross-policy HCU compiled-artifact execution, HumanEval, TP/PP, pinned-memory
offload or performance qualification is claimed. Historical model scores above
are not acceptance results for these follow-up commits.
