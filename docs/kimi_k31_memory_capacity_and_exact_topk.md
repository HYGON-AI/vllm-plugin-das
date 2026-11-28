# Kimi K3.1 KV capacity and tied-score decode TopK

Validation date: 2026-11-28, host `sj`.

## Reproduction and scope

Full target and draft weights on 8 pods, DP8 x TP4 / EP32, DSpark 7,
`max_num_seqs=16`, `max_num_batched_tokens=256`, max model length 1,048,576,
GPU utilization 0.95, target/draft KV `fp8_e4m3`, SP-MoE enabled,
DeepEP low latency and breakable CUDA graphs. DecodeBenchConnector uses
constant synthetic KV (`fill_mean=0.015`, `fill_std=0`). This validates decode
capacity and performance, not end-to-end prefill or model accuracy.

Original launch scripts are unchanged. The adjacent explicit diagnostic variant
is `/pod/workspace/start_dpep_iLB_pod2_kimi31_so_api1_memcheck.sh`.
It uses the same sizing parameters, keeps compilation caches, and loads the
optional capacity audit worker. Its development RPC endpoint must be enabled
explicitly; ordinary launches do not load the extension.

Artifacts: `/pod/workspace/topk_investigation_20261128/`.

## Confirmed baseline constraints

The available KV budget was 35.42 GiB/GPU. The startup figure called
"peak activation" (15.06 GiB) already includes the 4.69 GiB graph estimate;
its transient activation component is approximately 10.37 GiB. Do not add
the estimate a second time. The measured graph pool was 2.97 GiB, leaving
about 1.72 GiB of graph overestimation in this run.
 The shared pool had 21,497 blocks
(21,496 usable); every block cost 1,769,472 bytes. Attention content occupied
1,394,688 bytes/block, so its alignment to a KDA state wasted 374,784 bytes
(21.18% of the physical block). A KDA state contains 1,757,184 bytes before
alignment. There are 69 KDA state groups.

At the previous balanced 128K decode peak, one request held 2,049 attention
blocks plus 69 x 8 KDA state blocks = 2,601 blocks. Eight requests use 96.80%
of the pool, matching the observed usage plateau. Align-mode checkpointing
can additionally reserve a state, and attention grows during generation;
use runtime admission measurements rather than the startup token estimate.
The latter is an equivalent capacity evaluated at max model length, and must
not be interpreted as a pure attention-token capacity.

At 128K + 128 output tokens, the current layout needs approximately 4.29 GiB
per request, or 64.34 GiB for 15. An ideal split without attention-page padding
would need approximately 3.57 GiB/request or 53.51 GiB for 15 (eight-state
example). These are geometry estimates, not a claim that an independent pool
or RecoverSSM implementation is available on this AMD backend.

## Memory changes

1. `KimiK3MixedKDAProjection._merge_qkv_weights` now redirects the original Q,
   K and V Parameters to row views of the fused operands. Parameter identity,
   weight-loader attributes, branch fallback values and reload invalidation
   remain intact. This removes approximately 4.25 GiB/GPU of duplicate storage
   for 69 layers at TP4. It does not reduce weight precision.
2. SP-MoE marks a layer only after successful compatibility checks. Kimi LL
   construction copies that layer's MoE config and reduces the private LL
   bound from 256 to ceil(256/4)=64 rows. The RDMA handle, prepare/finalize and
   expert workspaces all receive the same bound. The runner's scheduling and
   chunking config is unchanged. Unsharded/draft/dense layers retain their
   existing capacity.

The installed native DeepEP size hint reports 6,679,443,584 bytes at cap256
and 1,669,871,744 bytes at cap64: about 4.66 GiB less RDMA storage/GPU, before
workspace and activation effects. Runtime audit must establish whether all
production LL layers actually use this smaller handle.

Do not count the generic W4A8 experts' clone path as another memory saving:
production selects `KimiK3LLExperts`, whose overridden weight processing
already packs in place and retains views of canonical Parameter storage.
The disabled vision tower is likewise skipped by `_mark_tower_model`.

## Decode Top1024 and Top2048

The legacy LightOp decode TopK has a data-dependent tied-score problem.
GPU-event microbenchmarks at a true row length of 131,072 show about
0.07-0.10 ms on random scores but 1.07-1.09 ms on constant/plateau scores.
Changing storage width from 131,072 to 1,048,576 does not explain that gap.
For a plateau plus rare higher scores, selected score multisets also differ
from `torch.topk`; this is not merely a different order among ties.

The installed `topk_transform_ragged_v2` is exact and takes actual device
lengths. It produces matching selected score multisets in random, constant,
plateau, empty and underfilled tests, including graph replay with changed
lengths. Constant/plateau cases take approximately 0.066-0.109 ms. Random
large batches can cost 0.40-0.45 ms versus the legacy core's approximately
0.08-0.10 ms; do not describe this as a universal speedup.

Decode Top1024 and Top2048 now default to this exact core. `VLLM_HCU_INDEXER_DECODE_TOPK=legacy`
retains the previous core for diagnosis or older wheels; a missing exact API
falls back with a warning. Other K values keep their previous implementation.
The custom-op master switch remains authoritative. The single-token metadata
path still aliases the actual lengths and launches no clamp.

Microbenchmarks alone do not establish the production trace's timing
attribution. The explicit audit worker can capture one real row in eager
mode and compare selected scores against a mathematical reference. Existing
captured graphs keep their kernels when switching the environment; use eager
mode for backend A/B, then restore graph dispatch.

## Checks completed before full service validation

- QKV storage/loader identity, reload and GPU W8A8 checks: 14 passed.
- SP compatibility marker, capacity bounds and consistent LL consumers:
  145 passed.
- Native lengths, categorized API, exact TopK mathematical references and
  real grouped sparse scorer graph/replay checks: 55 passed.
- The two mixed-precision constructor tests that failed in an expanded suite
  also fail after substituting the HEAD implementation of `_merge_qkv_weights`;
  the failure is recorded separately and predates the storage change.

Full service measurements are recorded below once available. A successful
HTTP request batch alone does not prove all requests fit concurrently: the
capacity driver records per-DP running/waiting counts, KV usage and preemptions,
and uses explicit DP routing to exclude load-balancing skew.


## Full-service round 1: confirmed 11 resident requests per DP

The fixed full 8-pod service became healthy at 16:16:36 on November 28.
All 32 workers reported 29,072 pool blocks and 47.91 GiB available KV memory,
versus 35.42 GiB before these changes. All 69 QKV layers per worker now have
physical storage equal to the fused operands (4.2475 GiB total, two storages
per layer). All 92 LL expert layers per worker report capacity 64 and 32
senders. No original launch script was modified.

| Offered requests per DP | Global offered | Simultaneously resident per DP | Global running | Capacity waiting per DP at peak | Preemptions |
| --- | --- | --- | --- | --- | --- |
| 8 | 64 | 8 | 64 | 0 | 0 |
| 10 | 80 | 10 | 80 | 0 | 0 |
| 12 | 96 | 11 | 88 | 1 | 0 |
| 15 | 120 | 11 | 88 | 4 | 0 |

All offered requests completed with 128 generated tokens. The separate
11-per-DP boundary test generated 512 tokens: all 88 requests were resident
simultaneously and completed with no preemption. Per-DP peak allocation was
2,603 blocks/request for 128 output tokens and 2,609 for 512, confirming the
attention-page growth above the initial 2,601-block snapshot. Explicit rank
routing excludes LB imbalance as a cause of this capacity limit.

Evidence: `fixed_{8,10,12,15}perdp/`, `fixed_boundary_11perdp/`, and the 32
immutable audit snapshots in `phase1_audits/` under the artifact directory.

### Remaining shared-pool cost at 128K

For 131,072 input tokens, 128 output tokens and speculative lookahead, one
request needs 2,051 attention pages and 552 KDA pages (69 x 8). At the audited
page sizes this is:

| Component | GiB per request |
| --- | --- |
| Attention payload | 2.66405 |
| KDA state payload | 0.90335 |
| Shared-block padding | 0.72221 |
| Total allocated | 4.28961 |

Fifteen requests therefore require about 64.34 GiB with the current layout.
An ideal allocator without padding would require about 53.51 GiB; this is
only an accounting lower bound. The installed scheduler uses one BlockPool
and one `KVCacheConfig.num_blocks`, so changing physical tensor strides alone
would alias live states. Independent pools or supported larger logical pages
need changes to allocation and metadata, not just the page-byte estimate.
SGLang's actual state precision/checkpoint policy has not been audited in this
environment, so this document does not claim a measured SGLang breakdown.

## Profiling allocation correction

The ROCm dummy indexer still allocated packed K+scale and then two contiguous
copies. Actual prefill had already switched to gathering directly into
separate K and scale arrays. At max model length 1,048,576, the dummy's
40 x max_model_len rows cost 10.3125 GiB rather than 5.15625 GiB for the actual
FP8 gather arrays.

Profiling and real prefill now call the same allocator and choose the same
K dtype, including BF16 ROCm fallback and k=None. Profiling also explicitly
reserves the prefill builder's configured logits budget (512 MiB by default),
so the net reduction is 4.65625 GiB, not the entire 5.15625 GiB copy. Each
prefill chunk releases its logits before the following scorer allocates a
new output. Otherwise the previous chunk could remain live on the assignment
RHS and defeat a one-chunk peak budget.

Nine allocation/dtype/lifetime checks pass. The associated prefill, cache
view and API regression suite passed 110 checks before the additional two
lifetime cases were added. The full 8-pod service was restarted at 16:23:40
to establish the real KV budget and admission limit after this correction.
The second service became healthy at 16:41:45. All 32 workers report 32,599
shared-pool blocks and 53.72 GiB available KV memory. All QKV aliases and LL
capacity-64 settings remain correct. Immutable audits are in `phase2_audits/`.
The 12-per-DP test completed all 96 requests with 12 running simultaneously
on every DP and zero preemptions. Offering 13 or 15 per DP still admitted 12;
one or three requests per DP waited for capacity. All 104/120 offered
requests eventually completed, with zero preemptions. Thus the measured
capacity improvement is 8 to 12 resident requests per DP (50%), not 15.
Fifteen requests still need about 64.34 GiB under this allocation geometry,
10.62 GiB beyond the second service's KV budget.


## Production K-value correction and validation status

The target model config explicitly sets `text_config.dsa_config.index_topk=2048`.
The old GPU symbol `topKPerRowDecode<1024,...>` must not be interpreted as
K=1024 at the caller. The initial exact-core gate covered only K=1024, so
K3.1 still used the legacy core even when the environment selected `exact`.
The first real-row capture's one-score mismatch was consequently on the
legacy K=2048 path; it is not evidence that the exact K=2048 core failed.
That capture remains in `exact_service_logits_*` for traceability.

The exact-core gate now covers K=1024 and K=2048. GPU tests parameterize both
values, rather than inferring K from the GPU kernel name. The consolidated
native-length, exact-core, grouped-scorer, graph-replay, API and profile-memory
suite passed 73 checks (`exact_top2048_regression.log`).

The third full service became healthy at 17:10:57 on November 28. All 32
workers captured a real grouped-scorer row at actual length 131,072, calling
Top2048. Every worker selected 2,048 distinct indices and exactly matched the
reference selected-score multiset (`selected_score_mismatches=0`). These are
`exact_service2048_logits_dp*_rank*.json` and the accompanying CPU `.pt` files.
The rank-0 row had only 34 distinct scores and a largest tie of 4,096; its
storage width was 1,048,576 but the exact selector receives the actual device
length, 131,072. Storage width does not require scanning its padded tail.
The 12-per-DP boundary run also completed all 96 requests with 512 output
tokens, 12 simultaneously running on every DP and zero preemptions:
`top2048_boundary_12perdp/summary.json`.

Two captured real-service eager profiles contain no `launch_clamp_scalar`
kernels: `legacy_eager_profile_rank0_summary.json` and
`legacy2048_eager_profile_rank0_summary.json`. The latter still uses the
explicitly selected legacy TopK for the A/B diagnostic and records 96 such
kernels, mean 387.8 us and median 385.5 us. It is not a profile of the final
exact-Top2048 graph path.

Both attempts at the eager-plus-profiler A/B stopped making progress after
exporting short traces. The first sampled all eight DP workers at the GPU
scalar read in `_effective_paged_mqa_logits_width`. The diagnostic worker
then forced grouped scoring and disabled that eager scalar read. The next
attempt still stopped, with a sampled worker at the asynchronous DeepEP
prepare `hook()`. These are observed blocking locations, not a proven root
cause. Normal graph capacity runs succeeded. The final validation therefore
profiles normal graph dispatch only; do not use the incomplete eager A/B to
claim a production speedup or that the scalar-read adjustment fixed the hang.

## Scheduler-bounded prefill profile reservation

The fixed `40 * max_model_len` gather reservation is a legacy workspace cap.
Without prefill or decode context parallelism, a batch has at most
`max_num_seqs` requests; each gathered context is bounded by model length
plus speculative lookahead. The Kimi K3.1 constructor now passes a scalar profile reservation of at most
`max_num_seqs * round_up(max_model_len + num_speculative_tokens, 128)` rows,
capped by the existing workspace limit. Context-parallel configurations keep
the old reservation. Native prefill continues to allocate from the real chunk
metadata and retains its configured logits headroom; this change does not
truncate a runtime gather, change model length, or lower numeric precision.

At max_num_seqs=16, model length 1,048,576 and seven speculative tokens,
reservation changes from 41,943,040 to 16,779,264 rows. At 132 bytes/row this
removes 3.09350 GiB of excess dummy allocation before graph/profile effects.
This is an allocation estimate, not a measured capacity increase. The related
profile-memory and sparse-indexer loading suites passed 103 tests
(`request_bound_compat_tests.log`), including dtype, allocator lifetime,
lookahead, rounding, larger sequence limits and context-parallel fallbacks.

The fourth full service launched on all eight pods at 17:23:00 on November
28 to validate this reservation. `watch_request_bound_ready.py` waits for
health, snapshots all workers, measures 13/14/15 requests per DP, checks
13-per-DP at 512 output tokens, and profiles normal graph dispatch. It
requires a graph trace without clamp or legacy TopK and with the exact
selector present before writing `request_bound_full_validation.exit=0`.
Results remain pending until those artifacts exist.

After that success marker, `watch_tpot_sweep_5.py` runs the user's unprofiled
HTTP benchmark at BS 1, 2, 4, 8, 16, 32, 64, 80, 96 and 128, with random
128K input and 1024 output. It writes new results only to
`/pod/workspace/bench_k31_1128_128k_5`, samples per-DP running/waiting and
preemptions, and compares matching files in the existing directory `4`.
Raw JSON, logs, a CSV and `comparison_4_vs_5.md` are retained. A missing
baseline is reported rather than recreated with changed code. The benchmark
retains the existing synthetic-KV and synthetic-acceptance settings.


### Request-bound startup context correction

The first request-bound service failed during `determine_available_memory` at
17:36:53: this installed worker calls the metadata-free dummy forward without
setting a current VllmConfig context. The first implementation incorrectly
looked up that context in the fake op. Kimi K3.1 now resolves the bound from
its explicit construction config, and the fake op only consumes the scalar
argument. Other model constructors keep their old bound. The expanded suite
had 112 passing checks; the one new assertion was corrected to exclude its
own empty-cache allocation, and both focused context checks pass. The real
installed native function was also called on CPU with `CURRENT_CONFIG=None`
and metadata=None, successfully reserving the bounded gather and returning
the same TopK buffer (`request_bound_real_dummy_context.log`). This catches
the startup failure without loading weights or running a GPU kernel.

Validation order is now capacity checks, a 1024-output KDA-boundary check,
the user's unprofiled sweep, then the final graph trace. This protects the
benchmark from profiler interference or an incomplete diagnostic session.
The original `4` directory is read only throughout.
