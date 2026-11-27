# Milestone 2 — wire the residency protocol into the decode path (CPU only)

Supervisor review of milestone 1: PASSED (commit `dc3d1c9`, 294 passed / 12 skipped,
no CUDA use, wheel and deployed tree untouched). Continue on this branch.

Answers to your open questions, use these decisions:
1. Submission point: use OUR patched sparse-MLA path. The plugin owns
   `vllm_hcu/v1/attention/backends/mla/flashmla_sparse.py` and the gather hook
   `vllm_hcu/hisparse/sparse_gather.py` (already installed on the kernel entry
   `flash_mla_sparse_fwd`). The scheduler-side step input for milestone 2 can be
   a synthetic/fake metadata object in CPU tests; do not require the real engine.
2. Deferral while `blocked_pages` non-empty: implement a `blocked` predicate on
   the coordinator and return an "cannot schedule this step yet" result to the
   caller (do NOT block threads). Keep it a pure state-machine decision.
3. Groups: implement the single sparse-MLA resident group now; leave a
   `num_resident_groups` parameter and explicit TODO for multi-group.
4. Prefill / written-tail pinning / physical-index rewrite: implement the
   decode-step path only: (a) pin the written tail pages for the step via leases,
   (b) call `sparse_gather.build_compact_cache` with the `HostRowSource` registry
   to fetch host rows, (c) return the remapped indices. Prefill staging can stay
   untouched (TODO).
5. GPU greedy equivalence: out of scope here; produce a CPU equivalence test
   (host-fetched rows == original rows) instead.

Deliverable:
- `vllm_hcu/hisparse/decode_step.py` (or extend coordinator.py) implementing:
  `prepare_decode_step(...)` -> residency plan + host fetch + remapped top-k
  indices + pinned pages; `finish_decode_step(...)` -> release leases, spill/
  restore application, stats. Pure CPU, torch CPU tensors.
- Hook it into `connector_meta.HiSparseConnectorScheduler.build_connector_meta`
  behind `VLLM_HCU_HISPARSE_RESIDENCY=1` (planner-only, worker no-op) and into
  `flashmla_sparse` gather installation behind the same flag; default path stays
  byte-identical no-op.
- CPU tests: `tests/runtime_patch/test_hisparse_decode_step.py` covering:
  host-row fetch equivalence (byte equal), remapped index correctness vs a
  reference gather, lease pinning of written tail, blocked-step deferral,
  finish releases/spills, and flag-off no-op behavior.
- Update `MIGRATION.md` §36 and `PROGRESS.md` (append `READY FOR SUPERVISOR
  REVIEW 2` with test counts). Commit on this branch; do not push.

Constraints unchanged: CPU only (no torch.cuda), no serve/launcher/model load,
no wheel or deployed-tree edits, keep the whole hisparse CPU suite green
(`PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q`).
