# HiSparse residency layer — plugin-side port (Codex handoff)

You are continuing the **vllm_hcu plugin** HiSparse work. Work only inside this
worktree: `/pod/workspace/wt_codex_hisparse` (branch `codex/hisparse-residency`,
based on `f6a943a`). Do NOT modify the wheel or the deployed tree
`/pod/vllm-plugin-das-2801-fork-31pro`.

## Hard constraints
- **CPU only**: no GPU usage, no `torch.cuda`, no serve/launcher, no model load.
  All work must be pure-CPU Python (torch CPU tensors are fine).
- Wheel (`/usr/local/lib/python3.10/dist-packages/vllm`) must stay untouched:
  everything is implemented in `vllm_hcu/` (plugin side), as monkeypatches where
  engine integration is needed.
- Run tests with: `cd /pod/workspace/wt_codex_hisparse && PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q`
  (baseline: 265+ passed; keep it green).

## Context / where things are
- `vllm_hcu/hisparse/` — our port (read `MIGRATION.md` §1–§34 first):
  - `types.py` SparseKVPageTransfer / SparseKVRowMirror / SparseKVResidencyUpdate
  - `residency.py` page state machine (RESIDENT/HOST/SPILLING/RESTORING), LRU
  - `lease.py` pin/lease layer (a leased page can never be spilled)
  - `runtime.py` host pool (8GiB pinned), `HiSparseHostPool`, `PagedCacheView`,
    `build_hisparse_prefill_staging_plan`, `ResolvedHiSparseConfig`
  - `sparse_gather.py` compacts the sparse-MLA kernel KV argument from top-k
    indices; `HostRowSource` + `install_row_source()` declare host-resident rows
  - `coordinator_state.py` import-reservation state machine (partial coordinator)
  - `managers.py` source/hot/resident policies; `worker_state.py` torch page copy
  - `connector_meta.py` plugin HiSparseConnector (MultiConnector child, no-op worker)
- Upstream reference implementations (read, do not copy blindly):
  `/pod/workspace/nw_night/20261124_k31_anomaly/reference/UPSTREAM_HISPARSE_DESIGN.md`
  and `.../reference/upstream_hisparse_latest/{runtime,coordinator,index_group,conn_worker,conn_connector,layout,binding,types,single_type_kv_cache_manager}.py`
- Goal: move from "native CPU offload (prefix-cache eviction)" to **true per-step
  sparse paging**: GPU holds only the top-k working set, the rest of the pages
  live in host memory; each decode step only the needed pages are pulled H2D and
  evicted pages go D2H. CPU-only milestone now; GPU validation comes later.

## Milestone 1 (deliver in this session, all CPU-tested)
1. `vllm_hcu/hisparse/residency_planner.py`
   - `ResidencyPlanner`: per-request page table with state (reuse residency.py/lease.py)
   - `plan(step_topk_indices, host_pool, resident_capacity)` →
     `SparseKVPageTransfer` list + `SparseKVResidencyUpdate` + spill candidates,
     never evict leased pages, LRU order, deterministic.
   - Pure CPU, no GPU calls.
2. `vllm_hcu/hisparse/coordinator.py` (plugin version)
   - wraps planner per step; tracks request states, host block allocation/free,
     outstanding transfers; produces scheduler-facing updates; integrates
     `coordinator_state.ImportReservationTracker` for imports.
3. `vllm_hcu/hisparse/manager_glue.py`
   - resident slot pool (page → GPU slot mapping, capacity-bounded), host page
     slots, allocate/free; integrates lease so in-flight pages are pinned.
4. Wire `connector_meta.HiSparseConnectorScheduler.build_connector_meta` to use
   the coordinator when `VLLM_HCU_HISPARSE_RESIDENCY=1` (default: current no-op path
   unchanged); the worker side may stay no-op in this milestone but expose
   `apply_transfers()` calling `worker_state.copy_host_pages_to_resident`.
5. Tests (CPU only) in `tests/runtime_patch/`:
   `test_hisparse_residency_planner.py`, `test_hisparse_coordinator_plugin.py`,
   `test_hisparse_manager_glue.py` covering: top-k → needed pages, capacity
   eviction/LRU, leases block spill, host↔resident transfer plan, import
   reservation interaction, transfer apply with CPU tensors.
6. Update `vllm_hcu/hisparse/MIGRATION.md` with `## 35.` (design + test count) and
   write/append `PROGRESS.md` in the worktree with timestamped status entries.
7. `git add -A && git commit` on this branch with a conventional message; do NOT
   push anywhere.

## Milestone 2+ (do not start unless milestone 1 is green and committed)
- Hook planner/coordinator into the real scheduler step (plugin patch on
  `vllm_hcu/v1/attention/backends/mla/flashmla_sparse.py` + connector metadata),
  attention block-table / physical-index rewrite, and greedy-equivalence plan for
  later GPU validation.

## Reporting
Append to `PROGRESS.md` after each milestone, and make the final PROGRESS entry
say `READY FOR SUPERVISOR REVIEW` with: files changed, tests run/results, open
questions. Keep commits small and descriptive.
