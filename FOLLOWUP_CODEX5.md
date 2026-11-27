# Milestone 5 — GPU-readiness adapters (still CPU-only)

Supervisor review of milestone 4: PASSED (commit `15c5fef`, 387 passed / 12 skipped,
24 new tests, no CUDA; playbook and matrix runner present and syntax-checked;
deployed tree/wheel untouched). Continue on this branch, still CPU-only.

Read your own `docs/hisparse_gpu_validation.md` "Readiness gate" section and
implement its items as CPU-testable adapters (fake/CPU tensors only):

1. `vllm_hcu/hisparse/device_adapter.py`
   - derive packed device row layouts from `PagedCacheView` (row width, block
     stride, dtype itemsize, uint8 view) for fp8_ds_mla / fp16 KV caches;
   - host-slot <-> device-row id mapping helpers used by the gather, with
     explicit validation (bounds, alignment, dtype);
   - a `DeviceTensorPolicy` that ACCEPTS CPU tensors in tests and REJECTS CUDA
     tensors with a clear NotImplementedError (so a no-op paging run can never be
     mistaken for GPU validation).
2. `vllm_hcu/hisparse/submission.py`
   - explicit top-k submission API for the engine step: request ids, logical
     top-k positions, block tables, device row ids, valid counts;
   - running-step deferral enforcement: a step cannot be admitted while the same
     request has blocked pages; return a typed `Deferred(reason)` result;
   - completion topology abstraction (per-request/per-group) with a CPU fake
     completer for tests.
3. CPU tests: `tests/runtime_patch/test_hisparse_device_adapter.py` and
   `test_hisparse_submission.py` covering layout derivation vs PagedCacheView,
   id mapping round-trip, bounds/dtype errors, CUDA rejection, submission
   validation, Deferred results, fake completion ordering.
4. Update `MIGRATION.md` §39, `PROGRESS.md` (`READY FOR SUPERVISOR REVIEW 5`), and
   extend the playbook's readiness-gate checklist to mark what is now covered
   vs still requiring hardware.
5. Commit on this branch, no push. Keep the hisparse CPU suite green
   (expect 405+ passed), no `torch.cuda` execution anywhere.

Energy check: this is the last useful CPU-only slice. Do not add speculative
abstractions beyond these files; prefer small, tested, documented adapters.
