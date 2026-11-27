# Milestone 4 — engine wiring + GPU validation playbook (still CPU-only)

Supervisor review of milestone 3: PASSED (commit `25dcf23`, 363 passed / 12 skipped,
46 new tests, no CUDA, deployed tree untouched). Continue on this branch.
Still CPU-only: no GPU, no serve, no wheel/deployed edits.

Deliverables:
1. `vllm_hcu/hisparse/engine_hooks.py` — the engine-facing glue that uses ONLY the
   connector API the engine already calls (no wheel patches):
   - worker: `register_kv_caches` -> initialize host-slot byte views and register
     them as a `HostRowSource` for the sparse gather (CPU tensors in tests);
   - scheduler: request-finished / free / preemption callbacks -> coordinator
     lifecycle (`admit`, `finish`, `free`, `release_preempted`), blocked-step
     deferral result, and per-step prepare/finish wrapper used by
     `HiSparseConnectorScheduler.build_connector_meta` behind
     `VLLM_HCU_HISPARSE_RESIDENCY=1`;
   - a `runtime_stats()` snapshot (resident pages, host pages, transfers, lease
     held, blocked steps) for logging/metrics.
   Default path (flag off) must remain byte-identical no-op.
2. CPU tests: `tests/runtime_patch/test_hisparse_engine_hooks.py`:
   register->source registration, per-step prepare/finish through the connector
   scheduler shim, request-finished frees host slots, preemption releases leases,
   blocked-step deferral, stats correctness, flag-off no-op.
3. `docs/hisparse_gpu_validation.md` in the worktree — exact playbook for the
   later GPU session: env flags, two-run greedy equivalence (off vs on, exact
   token match), TPOT matrix (GPU 4/8/12 GiB x host 12/8/4 GiB, 128k in / 1k out,
   DecodeBench prefill), acceptance thresholds and what to record.
4. `night_hisparse_matrix2.sh` in the worktree — runnable matrix runner for the
   above (parameterized GPU KiB/host GiB, uses the plugin env flags), writing CSV.
5. Update MIGRATION.md §38 + PROGRESS.md (`READY FOR SUPERVISOR REVIEW 4`),
   commit on this branch, no push. Keep the hisparse CPU suite green
   (expect 380+ passed).

Acceptance: suite green, no `torch.cuda` in new code, `git diff --check` clean,
flag-off behaviour unchanged, playbook + runner exist and are syntax-checked.
