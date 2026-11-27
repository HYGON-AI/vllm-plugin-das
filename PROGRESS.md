# HiSparse residency port

- 2026-11-25T01:52:44Z — Started milestone 1 on `codex/hisparse-residency`.
  Read the local migration notes (this checkout ends at §29; §30–§34 are
  absent), the handoff, and the upstream design/control-plane references.
  Scope is plugin code and CPU tests only. Accelerator tests now require an
  explicit opt-in; CPU pin-failure coverage mocks registration/allocation.
  Design: bounded shared slot pools, deterministic LRU, transfer leases, and
  spill acknowledgement before slot reuse. Milestone 2 remains deferred.

- 2026-11-25T02:03:10Z — Milestone 1 completed and CPU validation passed.
  Implemented request-local planners over globally shared slot pools, global
  deterministic LRU, lease protection, completion-gated reuse, failure rollback,
  host-import reservations, deferred cleanup, opt-in connector metadata, and
  explicit CPU transfer execution/acknowledgement. Final review added guards
  against stale resident copies during host import and double consumption of
  top-k iterators. Milestone 2 has not been started.

- 2026-11-25T02:03:10Z — **READY FOR SUPERVISOR REVIEW**
  - Files added: `vllm_hcu/hisparse/residency_planner.py`, `coordinator.py`,
    `manager_glue.py`; `tests/runtime_patch/test_hisparse_residency_planner.py`,
    `test_hisparse_coordinator_plugin.py`, `test_hisparse_manager_glue.py`;
    `PROGRESS.md`. The supplied `HANDOFF_CODEX.md` is included by `git add -A`.
  - Files updated: `vllm_hcu/hisparse/connector_meta.py`, `lease.py`,
    `coordinator_state.py`, `__init__.py`, `MIGRATION.md` (§35);
    `tests/runtime_patch/test_hisparse_runtime.py`, `test_hisparse_runtime_gpu.py`,
    `test_hisparse_worker_state.py`, `test_hisparse_wheel_bridge.py`.
  - Tests: `PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q`
    → **294 passed, 12 skipped, 3856 deselected**, 14 existing torch JIT
    DeprecationWarnings, 28.79 s. The three new modules contain **47 CPU tests**.
    Existing bridge-test failures were fixed (missing enum imports and obsolete
    layout assertions). Accelerator tests now require explicit opt-in, and CPU
    pin-failure coverage mocks registration/pinned allocation. Syntax compilation
    and `git diff --check` passed. All implementation/testing stayed CPU-only;
    no wheel/deployed-tree changes, serving, launcher, model load, or push.
  - Open questions for milestone 2: where should the real scheduler submit the
    top-k extension and initialize host-slot bytes; how should it defer execution
    while `blocked_pages` is nonempty; which completion topology and resident
    groups are required beyond the single-group CPU protocol; how should prefill,
    written-tail pinning, physical-index rewriting, and later GPU greedy
    equivalence be integrated? Current automatic worker load/save remains no-op.

- 2026-11-25T02:14:08Z — Milestone 2 implementation:
  added decode prepare/finish handles, dynamic blocked predicates, written-tail
  and selected-page leases, explicit CPU slot-to-row translation and host gather,
  planner-only scheduler submission, and residency-flag gather installation.
  Tests use synthetic metadata, CPU tensors and fake kernel holders. The first
  decode test run found an existing int32 remap assignment mismatch; the gather
  now preserves the incoming integer dtype. Prefill/device execution remains TODO.

- 2026-11-25T02:16:35Z — Milestone 2 complete: CPU decode protocol, synthetic scheduler
  submission, residency-flag gather installation, and row/index equivalence
  coverage are green. Int32 gather remapping and per-holder registry lookups
  were corrected. No GPU/engine/model execution or push occurred.

- 2026-11-25T02:16:35Z — **READY FOR SUPERVISOR REVIEW 2**
  - Files added: `vllm_hcu/hisparse/decode_step.py`,
    `tests/runtime_patch/test_hisparse_decode_step.py`; supplied supervisor
    handoff `FOLLOWUP_CODEX2.md` is included in the commit.
  - Files updated: `vllm_hcu/hisparse/coordinator.py`, `connector_meta.py`,
    `sparse_gather.py`, `__init__.py`, `MIGRATION.md` (§36);
    `vllm_hcu/patch/platform/core_fix/patch_hisparse_sparse_gather.py`;
    `vllm_hcu/v1/attention/backends/mla/flashmla_sparse.py`; `PROGRESS.md`.
  - Tests: new decode module **23 passed** (8.93 s). Required full command
    `PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q`
    → **317 passed, 12 skipped, 3856 deselected**, 14 existing torch JIT
    deprecation warnings (28.76 s). Syntax compilation and `git diff --check`
    pass. Tests use only CPU tensors, synthetic metadata and fake kernel holders.
    Wheel and deployed-tree sources are untouched.
  - Behavior: written-tail and selected-page leases protect live resident slots;
    blocked predicates/results defer without waiting; host registry fetches and
    physical slot translation produce byte-equal compact rows/remapped indices;
    finish releases leases and optionally applies/acknowledges CPU transfers.
    Scheduler mode is planner-only and requires explicit finish; automatic worker
    load/save remains no-op. Both flags off preserves cache/index argument identity.
  - Open questions / remaining scope: real engine submission and lifecycle
    callbacks, prefill staging, batched global index/block-table conversion,
    device transfer streams/completion topology, multi-group paging, and later
    GPU greedy-equivalence validation remain TODOs. No additional supervisor
    decision is needed for this completed CPU milestone.

- 2026-11-25T02:32:53Z — Milestone 3 implementation:
  added CPU batched index conversion, prefill staging/lease handles, atomic
  multi-group slot ownership/copies, and scheduler submission lifecycle glue.
  Existing suite after initial refactor: 317 passed / 12 skipped. First new
  four-module run: 43 passed. Added batched submission integration and unified
  old written-tail submission with lifecycle ownership to avoid lease leaks on
  mode changes. Full acceptance run is in progress. No device/engine execution.

- 2026-11-25T02:36:07Z — Milestone 3 completed. The initial expanded acceptance run was
  362 passed / 12 skipped. Final review advanced prefill step timestamps and
  added an independent LRU regression; final acceptance is 363 passed / 12
  skipped. Batched global conversion is also exercised through lifecycle
  submission, preserving query order and leaving the input unchanged.

- 2026-11-25T02:36:07Z — **READY FOR SUPERVISOR REVIEW 3**
  - Files added: `vllm_hcu/hisparse/index_convert.py`, `prefill_stage.py`,
    `engine_glue.py`; `tests/runtime_patch/test_hisparse_index_convert.py`,
    `test_hisparse_prefill_stage.py`, `test_hisparse_multi_group.py`,
    `test_hisparse_engine_glue.py`; supplied `FOLLOWUP_CODEX3.md`.
  - Files updated: `vllm_hcu/hisparse/manager_glue.py`, `residency_planner.py`,
    `coordinator.py`, `decode_step.py`, `connector_meta.py`, `__init__.py`,
    `MIGRATION.md` (§37); `tests/runtime_patch/test_hisparse_decode_step.py`;
    `PROGRESS.md`.
  - Tests: `PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q`
    → **363 passed, 12 skipped, 3856 deselected**, 14 existing torch JIT
    deprecation warnings (29.39 s). Four new modules provide **46 CPU tests**.
    Syntax compilation and `git diff --check` pass. Static inspection found no
    `torch.cuda` in new implementation/tests. All execution used CPU tensors or
    synthetic metadata, with no model, GPU, server, launcher, push, or edits to
    wheel/deployed sources. Flag-off input/argument identity coverage stays green.
  - Implemented: batched strided global-index conversion with validity counts;
    host/resident prefill staging with coalescing, masks and source leases;
    atomic page movement across 2–3 resident groups under unequal capacities;
    lifecycle admission, explicit finish, deferral/retry, preemption/resumption,
    and free. Legacy written-tail submissions share lifecycle lease ownership.
  - Open questions / remaining scope: wire real scheduler/worker callbacks and
    cache-byte initialization, choose device stream/completion integration, and
    run later hardware greedy-equivalence/performance validation. The bound CPU
    lifecycle simulator represents one worker; planner-only mode retains explicit
    external acknowledgements. Automatic worker load/save remains no-op. No
    further supervisor decision is required for the completed CPU milestone.

- 2026-11-25T02:59:11Z — Milestone 4 implementation:
  added connector-only scheduler/worker hooks, CPU host-slot byte views and row
  sources, callbacks for admission/finish/free/preemption, match-callback admission
  deferral, and stats/debug snapshots. Initial suite: 383 passed / 12 skipped;
  after runner dry-run and match-callback tests: 386 passed / 12 skipped.
  Added GPU validation playbook and paired matrix/greedy runner; verified CLI
  arguments against installed vLLM source without importing a model or launching
  any server. CPU dry-run tests verify the complete grid and flags. GPU readiness
  explicitly requires a device layout/copy adapter and real per-step deferral.

- 2026-11-25T03:03:07Z — Milestone 4 completed. Final acceptance: 387 passed / 12 skipped.
  Existing connector callbacks now own CPU host source registration, admission,
  explicit per-step preparation, output-driven lease finish, preemption copies,
  request free and statistics. Added a later-session GPU playbook and executable
  paired matrix/greedy runner. Only help/syntax checks and standard-library dry
  runs were executed; no actual GPU, model, server, launcher or benchmark ran.

- 2026-11-25T03:03:07Z — **READY FOR SUPERVISOR REVIEW 4**
  - Files added: `vllm_hcu/hisparse/engine_hooks.py`,
    `tests/runtime_patch/test_hisparse_engine_hooks.py`,
    `docs/hisparse_gpu_validation.md`, executable `night_hisparse_matrix2.sh`,
    supplied `FOLLOWUP_CODEX4.md`.
  - Files updated: `vllm_hcu/hisparse/connector_meta.py`, `__init__.py`,
    `MIGRATION.md` (§38); `PROGRESS.md`.
  - Tests: `PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q`
    → **387 passed, 12 skipped, 3856 deselected**, 14 existing torch JIT
    deprecation warnings (30.46 s). New module: **24 passed** (9.46 s).
    Shell `bash -n`, embedded Python `ast.parse`, Python syntax compilation,
    CLI help, matrix/greedy dry-run tests and `git diff --check` pass. The dry-run
    test checks all nine memory cells and both flag modes without executing its
    deliberately nonexistent vLLM binary. No new code contains `torch.cuda`.
  - Verified: host views share CPU pool storage; registered host fetches equal
    original bytes; callback load/save and preemption copy exactly once; all
    layer/group copies precede completion; free drains leases/host slots;
    snapshots count residency/transfers/leases/blocked steps; flag-off paths
    preserve no-op behavior. Explicit and callback copy reports merge correctly.
  - GPU playbook/runner: exact token-ID greedy comparison with real prefill;
    separate DecodeBench TPOT matrix (GPU 4/8/12 GiB x host 12/8/4 GiB),
    131072 input / 1024 output tokens, paired modes, CSV/raw artifacts and
    acceptance thresholds. Device execution has not been attempted. Wheel and
    deployed sources remain untouched, and no push occurred.
  - Open questions / readiness gates for the later GPU session: derive packed
    device row layouts and valid request/host-slot ownership; submit actual top-k;
    establish device stream/rank completion; prove the engine honors running-step
    deferral. Existing match callbacks defer admission only. Current hook cache
    registration accepts CPU views and rejects device tensors; a no-op paging
    run cannot count as GPU validation. No further decision is needed to review
    this completed CPU milestone.

- 2026-11-25T03:18:12Z — Milestone 5: read the
  playbook readiness gate; added only packed-layout/mapping and explicit top-k
  submission adapters plus their CPU tests. Initial focused run: 45 passed.
  Review added pointer-alignment rejection and cancelled/free/readmitted-request
  completion cleanup. CUDA placement rejection uses test doubles, never a device
  allocation/probe. Existing connector/worker/runner code remains unchanged.

- 2026-11-25T03:21:06Z — Milestone 5 completed. Final full suite: 434 passed / 12 skipped,
  including 47 new CPU tests. Packed row derivation/mapping and explicit top-k
  submission/deferral/completion contracts are tested; the readiness checklist
  marks CPU coverage and remaining hardware evidence separately. This completes
  the requested final CPU-only slice without extending connector/worker behavior.

- 2026-11-25T03:21:06Z — **READY FOR SUPERVISOR REVIEW 5**
  - Files added: `vllm_hcu/hisparse/device_adapter.py`, `submission.py`;
    `tests/runtime_patch/test_hisparse_device_adapter.py`,
    `test_hisparse_submission.py`; supplied `FOLLOWUP_CODEX5.md`.
  - Files updated: `docs/hisparse_gpu_validation.md` readiness-gate checklist,
    `vllm_hcu/hisparse/MIGRATION.md` (§39), `PROGRESS.md`. No other implementation
    files, connector defaults, runner, wheel or deployed-source files changed.
  - Tests: `PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q`
    → **434 passed, 12 skipped, 3856 deselected**, 14 existing torch JIT
    deprecation warnings (30.18 s). The two new modules contain **47 CPU tests**
    (25 layout/mapping and 22 submission/completion cases). Syntax compilation,
    AST inspection and `git diff --check` pass. CUDA rejection tests use placement
    doubles; no hardware/device allocation or probe, model, server, launcher,
    benchmark or push occurred.
  - Verified: packed fp8_ds_mla/fp16 layout derivation vs PagedCacheView; shared
    uint8 views and row/byte strides; dtype, bounds, padding and pointer alignment;
    host/device ID round trips and byte-equal registered-host gathers; explicit
    per-group top-k rows/counts; typed Deferred gates for running/blocked/in-flight
    requests and stale tables; request/group/worker completion ordering and
    duplicates; cancellation/free/readmission cleanup and handle ownership.
  - Remaining hardware work: create real packed layer views and validate the
    kernel ABI/valid-KV ownership; wire live indexer inputs and the caller's
    Deferred branch; replace fake acknowledgements with stream/event/rank
    completion; then run the existing greedy/memory/TPOT playbook. Device policy
    deliberately rejects CUDA with NotImplementedError, and the fake completer
    copies no KV bytes. No further CPU abstractions or hardware results are
    proposed or claimed by this milestone.

- 2026-11-25T04:33:09.952824+00:00 — **READY FOR SUPERVISOR REVIEW 6**
  - Completed the interrupted M6 audit with five severity-ranked fixed defects;
    see `docs/AUDIT_CPU_PROTOCOL.md` for references, regressions, invariants/gaps.
  - Files: engine_glue.py, engine_hooks.py, index_convert.py, runtime.py;
    test_hisparse_audit.py (14 cases), corrected test_hisparse_engine_glue.py;
    AUDIT_CPU_PROTOCOL.md, MIGRATION.md §40, PROGRESS.md.
  - Full CPU suite: **448 passed / 12 skipped**, 3856 deselected, 14 existing
    warnings; diff check clean. No GPU execution during resumed audit work.
  - Open limits: adversarial long traces, caller-supplied aliased storage and
    distributed worker failure/rank deduplication; wheel ABI integration is M7.

- 2026-11-25T04:49:58.566952+00:00 — Milestone 7 Part B completed after separate M6 commit `cc32a68`.
  Implemented connector-invoked engine translation, attention argument preparation,
  allocator host ownership/leases and verified CPU movement/completions. Read the
  actual wheel contracts; AST checks keep fake attributes/signatures accurate.
  Added a kernel-padding regression that tests attention normalization, and
  corrected the old uncomputed-lookahead admission expectation. Full suite green.

- 2026-11-25T04:49:58.566952+00:00 — **READY FOR SUPERVISOR REVIEW 7**
  - Files added: integration/__init__.py, engine_patch.py, attention_patch.py,
    manager_patch.py, data_movement.py; four test_hisparse_integration_*.py
    modules and _hisparse_integration_fakes.py; docs/GPU_BRINGUP_PLAN.md.
  - Files updated: connector_meta.py, sparse_gather.py,
    test_hisparse_engine_hooks.py, docs/AUDIT_CPU_PROTOCOL.md,
    docs/hisparse_gpu_validation.md, MIGRATION.md §41, PROGRESS.md.
  - Tests: required full CPU suite → **518 passed / 12 skipped**, 3856 deselected,
    14 existing warnings (37.95 s); 70 new integration cases. Syntax/AST,
    runner shell syntax and diff checks pass. No device-call text in new code.
  - Flag-off entry points preserve identity/no-op behavior; importing integration
    modules changes no environment/registry and loads no runner/kernel holder.
    No GPU, serve, launcher or model execution during M7. No wheel or deployed
    source edits; no push. Prior GPU-window artifacts are separate from M7 evidence.
  - Open hardware/integration gates: bind actual computed-KV/allocator ownership,
    real indexer/tails and a caller that obeys forward deferral; install/validate
    attention wiring; device streams/events, kernel ABI, DP/EP and graph lifetime;
    exact greedy/128k correctness, memory accounting and performance. No M7
    hardware result or GPU readiness is claimed.

- 2026-11-25T05:37:15.501759+00:00 — M8 Part A audit complete: slab-tail view geometry and failed planner-only preemption cancellation repaired with regressions. Full CPU suite: 520 passed / 12 skipped (36.09 s). No GPU execution; wheel/deployed sources untouched.

- 2026-11-25T05:48:40.504440+00:00 — M8 Part B complete: persistent per-group runtime state, real resident-block adoption, group attention construction, installed gather context wiring, transactional multi-layer worker copies, and explicit device-copy rejection with CPU fallback. Full suite before final two worker cases: 533 passed / 12 skipped; runtime/worker focused suite after them: 15 passed. No device execution.

- 2026-11-25T05:54:47.392434+00:00 — M8 Part C complete: four Triton operators plus in-place CPU twins, get_impl/cache_ops dispatch, backend factory, shared hot index-group buffers and executable CPU protocol verification. 35 CPU operator/fallback tests pass; four device comparison tests are explicit opt-in and skipped. Full suite: 570 passed / 16 skipped (36.85 s). CPU dry-run: CPU_PROTOCOL_PASS, 2 groups, 4 copied rows, all 4 host slots freed. Triton was imported, not compiled or run on device.

- 2026-11-25T06:01:13.746251+00:00 — M8 Part C final review: worker mirrors now follow actual runtime ownership; hot state generations invalidate tags on free/readmission. Two new CPU regressions cover nonidentity group mappings and same-ID reuse. Final CPU suite: 572 passed / 16 skipped, 3856 deselected, 14 existing warnings (38.79 s). Syntax compilation and diff checks clean.

- 2026-11-25T06:02:22.197862+00:00 — **READY FOR SUPERVISOR REVIEW 8**
  - Parts A/B/C committed separately: `74a0558` audit, `ee1e13c` integration,
    `2e5e8d5` operators/reference twins. Part D contains final documentation.
  - Files: runtime.py, engine_glue.py, backend.py, worker_state.py,
    connector_meta.py, sparse_gather.py; integration runtime_state.py,
    worker_patch.py, engine_patch.py, attention_patch.py, manager_patch.py,
    data_movement.py, verify.py; triton/__init__.py, reference.py, kernels.py;
    audit/integration/runtime/operator tests and explicit opt-in device tests;
    AUDIT_CPU_PROTOCOL.md, GPU_BRINGUP_PLAN.md, HISPARSE_ARCHITECTURE.md,
    hisparse_gpu_validation.md, MIGRATION.md §42, PROGRESS.md.
  - Full required CPU suite: **572 passed / 16 skipped**, 3856 deselected,
    14 existing warnings (38.79 s). 54 added CPU cases; four added device cases
    skipped by explicit opt-in. CPU protocol dry-run passes with two groups,
    byte equality, zero leases and every host slot freed. Python/shell syntax
    and diff checks pass. Device code is marked UNTESTED ON DEVICE.
  - No GPU execution/probe, serve, launcher or model load in M8; wheel/deployed
    sources untouched, flags default off, no deployment/push. Supervisor handoff
    notes remain untracked. The GPU window's earlier artifacts are not M8 evidence.
  - Open device/ABI limits: mandatory DeviceTensorPolicy rejection at integration
    boundaries; explicit unimplemented DMA/stream/event completion with tested CPU
    copy/event fallbacks; no shared host registration/IPC on this wheel; engine
    metadata callback cannot cancel a running step. The ordered one-shot plan
    reports NOT_GPU_READY at these guards and stops rather than bypassing them.
    Triton compilation/execution, kernel ABI, actual model equivalence, 128k,
    memory accounting, TPOT and DeepEP/DP/EP stability remain unverified on device.

- 2026-11-25T06:14:36.164399+00:00 — GPU phase Step 1: opt-in VLLM_HCU_HISPARSE_DEVICE=1 accepts real CUDA tensors; synchronous torch transfer/gather with selected host rows, byte verification and completion ordering. Full CPU suite 573 passed / 17 skipped (35.88 s); explicit GPU test module 2 passed (15.73 s), including device-0 H2D/gather/D2H byte equality. No model result yet. Port 19043 and 14 unmarked VLLM processes pre-exist this task; preserve them, use launcher port override 19044. Initial free GPU memory 81.1–81.4 GiB.

- 2026-11-25T06:42:51.014168+00:00 — GPU fix #3: descriptor-only worker registration; host shadows and HostRowSource payloads materialize only on selected-row requests. Paged/column-strided views, flat width resolution, explicit host ownership and named unsupported-layout errors covered. CPU suite: 581 passed / 18 skipped (37.08 s). GPU-tagged paged CUDA test passed (15.74 s); focused lazy-registration module initially 7 passed. No model result yet.

- 2026-11-25T14:53:29.924162+08:00 — Goal round r01 launched; Only GPU util changed 0.62 -> 0.60 to pass 89.27 GiB admission failure.; PID 45091; log /pod/workspace/kimi31pro/log_dir/20261125/kimi3_iLB_dp2_tp4_nmz16_20261125_145328.log

- 2026-11-25T14:58:08.848638+08:00 — Goal round r01 cleanup: {'remaining_vllms': [], 'parent_alive': False}

- 2026-11-25T15:00:50.309164+08:00 — Goal r01: util 0.60 passed startup/real KV registration (Application startup complete); 4096-token smoke returned HTTP 500, native hybrid block tables hit single-group validation. Root cause: unprojected KDA/MLA/indexer/draft groups. Cleaned to VLLM count zero. Next change: project actual KV specs onto non-draft MLA groups only, including worker layer ownership.

- 2026-11-25T15:01:17.129590+08:00 — Goal round r02 launched; Only code change: derive native MLA group/table projection and worker layer ownership; util remains 0.60.; PID 58196; log /pod/workspace/kimi31pro/log_dir/20261125/kimi3_iLB_dp2_tp4_nmz16_20261125_150116.log

- 2026-11-25T15:06:40.329765+08:00 — Goal round r02 cleanup: {'remaining_vllms': [], 'parent_alive': False}

- 2026-11-25T15:09:00+08:00 — r02 startup passed but 4k failed at group projection: wheel group9 is_eagle_group=True includes target MLA layers3/7/11 as well as draft FullAttention. Fixed per-layer selection in mixed groups; pure draft groups remain excluded. Regression in /tmp/test_hisparse_native_groups.py. Next: r03 same configuration, only mixed-group interpretation changed.

- 2026-11-25T15:07:40.234991+08:00 — Goal round r03 launched; Fix mixed target/draft group projection only; retain util0.60; PID 71040; log /pod/workspace/kimi31pro/log_dir/20261125/kimi3_iLB_dp2_tp4_nmz16_20261125_150739.log

- 2026-11-25T15:11:59.124186+08:00 — Goal round r03 cleanup: {'remaining_vllms': [71715, 72746, 72747, 72748, 72749, 72750, 72751, 72752, 72753], 'parent_alive': False}

- 2026-11-25T15:12:00+08:00 — r03 still lacked a native MLA binding (startup succeeded, 4k rejected at group-count guard). Expanded recognition to the authoritative packed cache_dtype_str=fp8_ds_mla, with diagnostic spec snapshots if no match. r03 CPU:583 passed/18 skipped. No successful request claimed.

- 2026-11-25T15:13:13.409324+08:00 — Goal round r04 launched; Recognize native fp8_ds_mla spec identity and log unbound specs; configuration unchanged; PID 84007; log /pod/workspace/kimi31pro/log_dir/20261125/kimi3_iLB_dp2_tp4_nmz16_20261125_151312.log

- 2026-11-25T15:17:00+08:00 — r04 diagnostic proved scheduler merges UniformType specs to one MLAAttentionSpec, erasing member dtype and setting is_eagle_group for the mixed group. Worker retains original member specs. Binding now uses worker dtype when available and native target .attn registration names for the merged scheduler group, excluding indexer/draft. r04 startup passed; no request success claimed. Next r05 verifies this schema adaptation.

- 2026-11-25T15:17:27.153111+08:00 — Goal round r04 cleanup: {'verified_owned_orphans_killed': [], 'remaining_vllms': [], 'parent_alive': True}

- 2026-11-25T15:17:45.919769+08:00 — Goal round r05 launched; Adapt merged scheduler spec identity only; retain worker per-layer spec projection; PID 96735; log /pod/workspace/kimi31pro/log_dir/20261125/kimi3_iLB_dp2_tp4_nmz16_20261125_151744.log

- 2026-11-25T15:21:54.359164+08:00 — Goal round r05 cleanup: {'verified_owned_orphans_killed': [], 'remaining_vllms': [], 'parent_alive': False}

- 2026-11-25T15:22:00+08:00 — r05 confirmed native group9 maps target MLA layers3/7/11, then 4k failed at eager snapshot shadowing of actual [4096,1,64,656] KV. Implementing one concept for r06: synchronous just-in-time FP8 paged host staging at actual top-k boundary (block*size IDs, stride-safe block/offset selection), explicit late-topk metadata instead of fake blocked pages, eager-only execution, no premature snapshots. Original engine KV allocation remains as write backing; no memory-compression claim. Regression tests in /tmp/test_hisparse_paged_device.py.

- 2026-11-25T15:23:30.970049+08:00 — r06 validation before launch: full CPU suite plus /tmp group/paged regressions 588 passed/19 skipped; GPU paged-byte tests 4 passed (actual CUDA/HIP tensor). Additional late-topk pending-transfer regression passed. Default device policy remains reject without DEVICE=1.

- 2026-11-25T15:23:50.069328+08:00 — Goal round r06 launched; Enable synchronous eager FP8 paged host staging, actual top-k boundary; same serving configuration; PID 110107; log /pod/workspace/kimi31pro/log_dir/20261125/kimi3_iLB_dp2_tp4_nmz16_20261125_152349.log

- 2026-11-25T15:27:24.847732+08:00 — Goal round r06 cleanup: {'verified_owned_orphans_killed': [], 'remaining_vllms': [], 'parent_alive': False}

- 2026-11-25T15:27:43.405081+08:00 — r06 startup warmup failed before attention in causal_conv1d: conv_state_indices.stride(0) must be1 (DSpark speculative multi-token state-index view). Cleanup VLLM0. Next r07 changes ONLY KIMI3_DSPARK_MODEL=off, also removing synthetic acceptance from subsequent greedy validation; same plugin revision a9490e6.

- 2026-11-25T15:28:02.056538+08:00 — Goal round r07 launched; Disable DSpark only: avoid speculative KDA state-index stride and synthetic acceptance; PID 122523; log /pod/workspace/kimi31pro/log_dir/20261125/kimi3_iLB_dp2_tp4_nmz16_20261125_152801.log

- 2026-11-25T15:31:59.456831+08:00 — Goal round r07 cleanup: {'verified_owned_orphans_killed': [], 'remaining_vllms': [], 'parent_alive': False}

- 2026-11-25T15:31:59.510756+08:00 — r07 startup PASSED with real FP8 host-backed decode logged on all8 workers, e.g. shape(4096,64,656), stride(1695744,656,1), selected32 compact64. 4k then failed save callback identity guard: wheel MLA removes the unit head dimension, so registered4D and callback3D are the same strided storage but different Python objects. r08 changes only equivalent-view validation; rejects clones/transposes. DSpark remains off.
