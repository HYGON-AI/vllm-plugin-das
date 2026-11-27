# CPU residency protocol adversarial audit (M6)

Scope: plugin CPU state machines at a117db5, compared with the supplied upstream
snapshot (`reference/upstream_hisparse_latest`) and MIGRATION §§35–39 / the GPU
playbook readiness gate. No device execution is evidence for this audit. Line
numbers below refer to the repaired files in the M6 commit. All findings below
are reproducible correctness defects, rather than unimplemented hardware TODOs.

## Findings, ranked by severity

No Critical finding established. The following High and Medium findings are fixed.

### High: physical null rows erased valid logical requirements

`vllm_hcu/hisparse/engine_glue.py:117`: batched submission used physical conversion
success to decide which logical positions to plan. Resident block zero means a
host-only page, so selecting such a page became -1 and could incorrectly return
ready without restoring it. Upstream index_group.py `_convert_once` converts
physical indices independently of coordinator logical-page requirements; null
physical addresses do not remove the required host pages.

Fix: validate logical selections with null filtering disabled, retaining the
original physical result/counts. Regression:
`test_hisparse_audit.py::test_batched_null_block_keeps_logical_topk_and_defers_until_restore`.
The existing engine batch-order test had encoded the bug by asserting readiness
for a selected host page; it now requires deferral and enough capacity for the
actual logical working set.

### High: preemption transfer leases escaped failed submission/finish

`vllm_hcu/hisparse/engine_glue.py:181` and `:229`: a preemption spill was started
before decode/prefill validation, but an exception returned no handle or command
for it. A later copy failure similarly finished the handle while leaving the
preemption commands pinned and unavailable to retry. Upstream coordinator.py
`free` explicitly handles cancellation and keeps ownership until pending work
is resolved; every started transfer needs an acknowledgement or rollback.

Fix: cancel only transfers created by the failed attempt; rollback preemption
copies on failure and skip them for an explicitly failed step. Regressions:
`test_bad_submission_rolls_back_only_new_preemption_pins` (decode and prefill),
`test_preemption_copy_exception_unpins_and_allows_retry`.

### High (found while integrating M7): padding became a real softmax key

`vllm_hcu/hisparse/sparse_gather.py:201`: build_compact_cache intentionally maps
invalid indices to a trailing zero row for reference gathers. Passing those
positive indices to attention made padding a valid key, changing normalization.
The wheel's `v1/attention/ops/xpu_mla_sparse.py:97` explicitly masks negative
indices; ROCm sparse attention likewise counts only nonnegative indices. Equal
selected KV bytes alone therefore did not establish attention equivalence.

Fix in the M7 integration commit: preserve a negative mask in the installed
wrapper and new forward adapter. The low-level reference gather keeps its
zero-row convention. Regression:
`test_hisparse_integration_attention.py::test_negative_padding_never_becomes_a_softmax_key`
checks a zero-query attention mean with padding through both call boundaries;
the old behavior includes extra zero keys and fails. No kernel was executed.

### Medium: sliced raw backing bound to the wrong bytes

`vllm_hcu/hisparse/runtime.py:120`: `as_strided(storage_offset=byte_offset/itemsize)`
ignored the input view's existing storage offset, reading another slice's KV.
Upstream runtime.py PagedCacheView and layout.py distinguish storage offsets,
block strides and element widths. The plugin's attention view already used the
input base; its page view disagreed.

Fix: add the typed input's storage offset. Regression:
`test_paged_view_honors_nonzero_input_storage_offset` for byte and fp16 storage.

### Medium: duplicate worker transfer IDs could copy two different pages

`vllm_hcu/hisparse/engine_hooks.py:193`: duplicate IDs within one batch were both
copied but collapsed into one completion record. Conflicting descriptors then
mutated unrelated resident pages under a single transfer identity. Upstream
coordinator/conn_worker treats each transfer ID as one immutable command.

Fix: reject the entire batch before any copy. Regression:
`test_duplicate_worker_batch_ids_rejected_before_any_copy` also checks unchanged
bytes and absent completion metadata.

### Medium: noninteger geometry and integer address wraparound

`vllm_hcu/hisparse/index_convert.py:26` and `:56`: fractional strides could silently
truncate addresses on assignment to int64; oversized block IDs could wrap into
negative row IDs. Upstream index_group.py uses integer BLOCK_SIZE and
BLOCK_STRIDE_ROWS to address physical records; neither fractional nor wrapping
addresses represents a valid row.

Fix: reject bool/fractional geometry and check address multiplication/addition
before performing it. Regressions: `test_index_geometry_requires_integer_row_stride`
and `test_index_conversion_rejects_int64_address_overflow`.

## Verified-correct invariants

- Host slot zero is usable; resident block zero remains null. Logical page IDs
  never stand in for host slot IDs or physical row addresses in transfer copies.
- Multi-group allocation preflights all groups. Capacity is the minimum usable
  per-group capacity, and ordering is `(last_touched_step, request_id, page)`.
  Zero groups are rejected. One-group tensor input remains supported.
- Every transfer pins both tiers and its logical page until completion. Compute
  leases prevent spills in every group. Double finish is idempotent; free waits
  for pending transfers and leases. Late completed/cancelled transfer IDs are ignored.
- A later-group restore copy failure retains authoritative host bytes and
  releases all destination ownership; a partially modified destination is not
  published RESIDENT (`test_runtime_failure_in_later_group_preserves_authoritative_host_data`).
- Nonidentity group destinations use each group's own block ID, verified by
  `test_nonidentity_group_slots_copy_each_groups_actual_destination`.
- Prefill explicitly encodes host slot+1 for the null-zero staging builder,
  removes that bias before reading host bytes, respects request coalescing
  boundaries, and pins both host sources and resident hits. In-flight sources defer.
- Negative indices/padded blocks become invalid, query order is preserved, and
  physical rows use `block * block_stride_rows + offset`, independently of width
  and dtype size. Empty conversion and per-query valid counts remain covered.
- Flag-off lifecycle/decode/prefill/worker entry points ignore poison inputs,
  preserve pass-through tensor identity and allocate no request slots. Imports
  leave environment, source registry and kernel installation untouched (fresh
  subprocess test). Low-level explicit planners/mapping/copy utilities are not
  feature-flag entry points; direct calls intentionally perform work.

## Test quality and remaining limits

The old batch-order test conflated physical validity with logical selection and
therefore positively asserted a bug; corrected above. Several pool/lease tests
inspect private counters or `_active` dictionaries: those help diagnose ownership
but cannot establish byte preservation or forward suppression. The audit adds
byte/pointer equality, failed-copy retry, full state rollback and poison-input
checks as observable semantics.

No unpatched CPU correctness defect was established by these checks. Gaps remain:
random long mixed-request/import/preemption traces; unexpected copy failure after
part of a D2H batch; aliased host/resident backing supplied by a caller; abrupt
worker loss with no completion. The counted worker protocol assumes one report
per worker; it cannot identify a duplicate rank report. Unique rank/group
completion is tested separately in submission.CompletionTopology. These bounds
must accompany the green suite; it is not proof of arbitrary distributed failure
recovery. Actual wheel caller contracts and their attribute/signature mismatches
are the subject of M7, not assumed to be validated by the old SimpleNamespace tests.

Hardware readiness gaps remain as documented in the playbook; they are not new
findings and this audit does not claim streams/events, kernel or model validation.

## M8 Part A follow-up

- **Medium — unrelated slab tails broke valid views** (`runtime.py:132`). The
  attention view reshaped every remaining slab byte, requiring unrelated trailing
  allocations to be page-sized. Bind only the addressed physical span. Regression:
  `test_view_ignores_unrelated_slab_tail_bytes` (padded fp16 pages, offset and tail).
- **High — failed planner-only preemption retained transfer leases**
  (`engine_glue.py:218`). Cancellation ran only with bound copy tensors, although
  planner-only failure must also roll back owned preemption commands. Run failure
  cleanup independently of storage binding. Regression:
  `test_failed_planner_only_preemption_cancels_its_transfer_leases`, including retry.

Full CPU suite after these repairs: 520 passed, 12 skipped. These are additional
established defects, not hardware TODOs. Device execution is not audit evidence.

M8 integration follow-ups, fixed before final review:

- **High — identity mirrors ignored adopted physical blocks**
  (`integration/worker_patch.py:80`). A computed page in resident block 3 could
  have host slot 0; registration identity mappings saved it into the wrong host
  rows. Rebuild mirrors from RuntimeSnapshot ownership and seed only declared
  resident rows. Regression: `test_worker_mirrors_nonidentity_resident_ids_into_owned_host_slots`
  uses distinct IDs in two groups and verifies saved bytes, not just mappings.
- **High — persistent hot tags needed a state-row generation**
  (`integration/runtime_state.py:184`). Free/readmit of the same request ID and
  recycled host slot could otherwise reuse old hot bytes. Runtime snapshots now
  carry state generations; HotIndexGroup.bind clears changed ownership/generation
  before resolving. Regression: `test_hot_state_generation_invalidates_reused_same_request_id`.
