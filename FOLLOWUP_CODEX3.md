# Milestone 3 — completion of the CPU-side residency path

Supervisor review of milestone 2: PASSED (commit `4f9148d`, 317 passed / 12 skipped,
no CUDA use; flags default off and the default sparse-MLA path is unchanged).
Continue on this branch. Still CPU-only: no GPU, no serve, no wheel/deployed edits.

Deliverables (all CPU-testable):
1. Batched global-index / block-table conversion
   - `vllm_hcu/hisparse/index_convert.py`: convert per-request logical top-k
     token positions to global KV row ids through the block table, batched over
     请求 (`req_id_per_token` style input), using torch CPU ops; support
     `block_stride_rows` and return `(global_ids, valid_counts)`.
   - Tests against an explicit reference loop; invalid/negative handling; empty.
2. Prefill staging in the plugin protocol
   - Extend coordinator/decode_step (or new `prefill_stage.py`) to build the
     prefill staging plan from `runtime.build_hisparse_prefill_staging_plan` and
     gather host rows for staged prefill (CPU tensors only). Keep decode path
     unchanged. TODO markers for real engine integration.
   - Tests: staged plan shapes/row ids, host-row equality after gather,
     coalescing/miss mask sanity, lease safety.
3. Multi-group paging
   - Generalize planner/coordinator/manager_glue from a single resident group to
     `num_resident_groups > 1` (per-group pages/blocks), preserving lease/LRU
     guarantees and deterministic plans. Keep the single-group fast path.
   - Tests: 2-3 groups, cross-group capacity pressure, eviction determinism,
     lease blocks eviction in every group.
4. Engine submission lifecycle glue
   - `vllm_hcu/hisparse/engine_glue.py`: pure state machine translating scheduler
     inputs (fake metadata in tests) to prepare/finish calls, handling request
     admission/free/preemption and the blocked-step deferral (no threads).
   - Wire behind `VLLM_HCU_HISPARSE_RESIDENCY=1` with default no-op preserved.
   - Tests: admission -> step -> finish; blocked -> defer -> retry; preemption
     releases leases/spills; free cleans host slots.
5. Update `MIGRATION.md` §37 and `PROGRESS.md` (append
   `READY FOR SUPERVISOR REVIEW 3` with tests/files). Commit on this branch; do
   not push. Keep the whole hisparse CPU suite green.

Acceptance: `PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q`
green with the new tests (expect 340+ passed), no `torch.cuda` anywhere in new
code, `git diff --check` clean, flags-off behaviour byte-identical.
