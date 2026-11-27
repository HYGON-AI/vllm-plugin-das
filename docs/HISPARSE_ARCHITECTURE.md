# HiSparse plugin architecture after M8

[T] means implemented and exercised on CPU. [D] means device-specific code or a
fail-closed device boundary, **UNTESTED ON DEVICE**. No M8 hardware result exists.
All code lives in vllm_hcu; the installed wheel and deployed tree are unchanged.

## Component replacements

| Upstream component | Active plugin replacement | Status / evidence |
|---|---|---|
| coordinator.py, request/publication/import state | coordinator.py, coordinator_state.ImportReservationTracker, residency_planner.py | [T] shared LRU, reservations, transfer ownership, retries/free; planner/coordinator/audit tests |
| source/hot/resident managers, single_type_kv_cache_manager.py | managers.py policies, manager_glue.py slots, integration.manager_patch.HostBlockPool / bind_resident_blocks | [T] bounded pools, actual block IDs, batch-atomic adoption, logical/physical leases |
| runtime.py persistent request tensors | integration.runtime_state.RuntimeState / RuntimeSnapshot | [T] residency [groups,state_rows,pages], host rows, reordered request_state_indices, snapshot/free tests |
| runtime.py hot index-group / shared top-k state | integration.runtime_state.HotIndexGroup | [T] persistent DGI, int16 LRU, group stats and shared leader/follower swap buffers; CPU verification CLI |
| index_group.py and cache handle swap-in | index_convert.py, integration.attention_patch.prepare_layer / prepare_group, HotIndexGroup.resolve / gather | [T] logical/physical conversion, group plans and compact attention inputs; device placement rejected |
| runtime.py prefill staging | runtime staging builders, prefill_stage.py | [T] coalescing, resident hits, host misses and leases; staged gather tests |
| conn_connector.py | connector_meta.HiSparseConnector / HiSparseConnectorScheduler, integration.engine_patch.EngineIntegration | [T] wheel connector callbacks, explicit input submission, begin/finish, admission/free/preempt/resume and Deferred results |
| conn_worker.py | integration.worker_patch.WorkerIntegration, engine_hooks.py, integration.data_movement.CPUTransferApplier | [T] cache/host views, snapshots, layer-group mapping, all-layer rollback, exact copy verification before completion |
| layout.py / binding.py / kv_cache_planning.py | existing pure layout/config/binding helpers, PackedRowLayout, host-slot pools, bind_resident_blocks, worker registration | [T] plugin-owned row/slot layout and wheel block adoption; does not manufacture absent wheel HMA manager types |
| dsa_cache.py writer invalidation | written-tail decode leases, HotIndexGroup.invalidate, invalidate_written_slots operator | [T] CPU invalidation per group/state; live indexer stream ownership is [D] |
| four _C_cache_ops functions | hisparse/triton/reference.py and kernels.py, selected by get_impl / backend.create_cache_ops | [T] CPU twins; [D] Triton implementations and explicit opt-in comparison tests |
| DMA/IPC events and packed device registration | apply_device_transfers / DeviceTensorPolicy, CPUCompletionEvent / WorkerTransferTracker | [D] explicitly rejected device transport; tested CPU copy/event fallback; per-rank pools supported, shared IPC pools unavailable |
| connector metrics | engine_hooks.runtime_stats, stats.py | [T] pages, pending transfers, slots, leases, blocked steps; no implied device completion |

Older runtime/coordinator/worker constructors and wheel-layout assembly factories
remain compatibility sentinels for an upstream engine ABI absent from this wheel.
The plugin protocol uses the replacements above. Those sentinels are not called
by this protocol, and are not a reason to inject fake manager types into the wheel.
All remaining components have explicit plugin replacements; this does **not** mean
the installed engine can execute device paging with its existing callback ABI.

Operator provenance: the supplied runtime/index-group/worker snapshot and upstream
[csrc/hisparse_kernels.cu](https://github.com/vllm-project/vllm/blob/ae525e95b934cc4b3e30f351ded59857bd9f0c8e/csrc/hisparse_kernels.cu).
Read-only operator snapshot SHA-256:
`5cbdf8466de94d35d8ccbdf7fd183f15c637e560de8c2b2778d52a9a5e6a9dc2`.
The Python resolver has the supplied runtime's exact 23-argument call shape.
Invalidation uses an owned tensor stack instead of dereferencing raw addresses.

## Step flow

```mermaid
flowchart LR
    S[Scheduler connector callbacks] --> C[Coordinator and leases]
    I[Explicit indexer and tail input] --> C
    C --> M[Metadata: transfers, blocked pages, runtime snapshot]
    M --> W[Worker: register views, apply and verify all layers]
    W --> A[Worker completion metadata]
    A --> C
    C --> R[Retry ready step]
    R --> G[Logical conversion and host gather]
    G --> F[Sparse attention arguments]
    F --> E[Finish leases and mirror written rows]
    E --> S
```

1. on_new_request records the request; update_state_after_alloc admits only the
   computed/external prefix, never uninitialized lookahead. Caller-initialized
   resident blocks are adopted using their actual wheel IDs, with all groups
   preflighted. Existing resident bindings cannot be moved by rebinding metadata.
2. submit_topk accepts EngineSubmission carrying explicit logical selections and
   written tails. The wheel does not generate this field. Cached block lists are
   append deltas; resumed requests replace them. No scheduler output is mutated.
3. Preparation pins resident selections and written tails, reserves restore
   destinations and chooses deterministic unleased LRU victims. A blocked request
   retains its required pages while transfers drain. The caller receives Deferred
   or a step handle and must honor can_schedule before executing attention.
4. Metadata includes detached RuntimeSnapshot tensors. Persistent state rows are
   independent of batch order. Allocation grows these CPU buffers only as needed;
   rebuilding larger buffers republishes a complete snapshot. Workers validate it
   before copies. Snapshots are transport values, not shared mutable scheduler state.
5. WorkerIntegration uses registered CPU row views and an explicit layer/group
   map (all layers group zero by default). Every layer copies/verifies before a
   single worker completion is published. A later failure restores earlier layer
   bytes and mappings. Replayed completed IDs do not copy again; conflicting IDs fail.
6. The registered gather context is consumed at the already installed sparse
   entry wrapper. prepare_layer/prepare_group handle logical indices; forward_hook
   receives physical indices with the same positional ABI as flash_mla_sparse_fwd.
   Compact KV is [rows,1,width]. Negative kernel indices stay negative: a dummy
   zero key would otherwise change the softmax denominator.
7. finish releases compute leases. Transfer pins live until acknowledgement from
   every configured worker/group. Preemption cancels an active compute handle,
   spills unleased pages, and retains host ownership for resume. Free waits for
   outstanding leases/transfers and clears tensors before reusing a state row.

Runtime snapshots carry monotonically changing state generations. HotIndexGroup.bind
must consume each snapshot before resolving; free/reuse (including the same request
ID) clears stale DGI/LRU tags. Worker mirrors are rebuilt from the actual runtime
resident-block→host-slot ownership, not registration-time identity aliases.

The hot operator path is also executable independently: a leader resolves the
union once, followers reuse the plan, gather_compact fills selected bytes, and
invalidation drops rewritten host-row tags in every group. It is not a second
coordinator or a second allocation pool.

## Identity and geometry invariants

- Logical token → logical page/offset → host slot or resident block → physical
  row. These are separate spaces. Host block zero is usable; resident block zero
  is null. Missing host slots use -1.
- Runtime host_row_ids address the raw plugin host pool. Exporting an upstream
  null-zero source table adds one to host IDs **and** adds a physical null page
  with host_rows_with_null; mixing the biased table with raw backing is invalid.
- Residency is int32 [resident_groups,state_rows,pages]. Zero means HOST, including
  an allocated restore destination whose bytes are not complete. SPILLING bytes
  remain resident/authoritative until completion. request_state_indices is int32,
  batch→persistent row; unassigned batch rows are -1.
- Row width is in elements; dtype itemsize converts to bytes. Physical block row
  stride includes padding; bytes/rows/blocks are never interchangeable. Paged views
  preserve storage offsets and exclude unrelated slab tails.
- A leased page cannot be spilled, freed or rebound. Transfer leases pin both
  endpoints. Destination slots cannot be reused before completion. Multi-group
  ownership changes preflight every group; ready means every required group is ready.
- LRU victims are deterministic. The operator union resolver protects existing
  hits, assigns unique misses in first-reference order, and orders stale slots,
  loaded misses, then prior hits. Duplicate selected rows reuse the same slot.
- Row-byte equality is necessary; mask and attention-normalization correctness
  also require negative padding to remain excluded from softmax.

## Operator selection and device boundaries

get_impl(name, implementation='torch') returns the CPU twin. 'auto' returns a
signature-preserving wrapper: CPU tensors use the twin, device tensors use Triton
when installed. 'triton' requires Triton to be importable. No device availability
probe occurs. All four Triton wrappers are marked UNTESTED ON DEVICE. The device
copy kernel moves bytes; a host pool without a device alias stages only planned
rows through torch first. This synchronous staging code is untested/unmeasured
on hardware and is not an asynchronous H2D performance claim.

DeviceTensorPolicy still rejects device tensors at the integration/attention/
registration boundary, as the M8 contract requires. apply_device_transfers has
an explicit device rejection plus a transactional CPU fallback; it does not
acknowledge a device copy that never happened. CPUCompletionEvent is a local
protocol fake, not IPC. Existing shared-host IPC creation continues to fail
explicitly because this wheel exposes no shared registration ranges; use one
host pool per rank. GPU readiness therefore remains **closed**, even with Triton
source and opt-in device tests present.

There is a separate engine ABI limitation: build_connector_meta returns metadata
after scheduling. It has no return value that cancels a scheduled forward. The
plugin returns an explicit decision and the installed gather context defers its
inner call, but the wheel does not convert a Deferred tensor result into a retry.
CPU fakes exercise the caller branch; a live engine must fail closed unless that
branch exists. This is not something a passing kernel test can establish.

## Flags and known limits

| Control | Meaning |
|---|---|
| VLLM_HCU_HISPARSE_RESIDENCY=1 | Enables new scheduler/worker/runtime/gather protocol; absent/0 preserves default argument identity and KV bytes |
| VLLM_HCU_HISPARSE_GATHER=1 | Legacy explicit gather opt-in; not proof of residency scheduling |
| VLLM_HCU_HISPARSE_KV_CACHE_BYTES | Device KV budget; separate from model/workspace/scratch |
| VLLM_HCU_HISPARSE_HOST_OFFLOAD_GIB | Native prefix-eviction offload; set 0 for true-paging verification |
| connector host_pool_gib | Host budget per worker/rank; multiply by rank count |
| VLLM_HCU_TEST_HISPARSE_GPU=1 | Explicit device-test opt-in; CPU collection otherwise skips without probing |
| VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK | Diagnostic bypass, prohibited as evidence that paging admits a context |

DeepEP dispatch/combine concurrency, buffers and collective completion are not
covered by CPU page leases. Begin with one request/one rank, then test intended
DP/EP topology; do not infer multi-request safety from TP1 results. A 1000k
(1,000,000-token) context remains subject to the wheel's KV-size/max-length checks;
a host allocation alone does not change those checks. Do not label a bypassed
admission as correctness. Pinned memory depends on host registration support and
may fall back to pageable memory; record pin status, RSS and per-rank pool size.
Neither a no-op connector baseline nor DecodeBench synthetic prefill establishes
greedy correctness. Follow the ordered gates in GPU_BRINGUP_PLAN.md.
