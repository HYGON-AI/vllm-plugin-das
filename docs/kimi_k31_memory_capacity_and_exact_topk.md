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
or RecoverSSM implementation is available on this ROCm backend.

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

The initial fourth-service attempt failed in the metadata-free profiling
context; the correction and its regression check are recorded below. The
corrected service at `c6dd294736988bbe0f9dfb784d57b38834e728e2` launched on
all eight pods at 17:42:40 on November 28 and became healthy at 18:00:39.
All 32 workers report 34,475 shared-pool blocks and 56.81-56.82 GiB of KV
budget. QKV storage aliases and capacity-64 LL handles remain correct on
all workers (`request_bound_audits/`).

| Offered per DP | Global offered | Resident per DP | Capacity waiting per DP | Preemptions |
| --- | --- | --- | --- | --- |
| 13 | 104 | 13 | 0 | 0 |
| 14 | 112 | 13 | 1 | 0 |
| 15 | 120 | 13 | 2 | 0 |

All capacity requests eventually completed. The separate 512-output boundary
run completed 104 requests, with all 13 resident on every DP and no
preemptions (`request_bound_boundary_13perdp/summary.json`). Relative to the
original eight requests/DP, the measured residency improvement is 62.5%.
The subsequent 1024-output boundary diagnostic was interrupted to prioritize
the requested TPOT benchmark. It does not establish a successful 1024-token
boundary result; see `boundary1024_interrupted_for_tpot.json`.

The user's unprofiled sweep writes only to
`/pod/workspace/bench_k31_1128_128k_5`. BS64 ran first, followed by
1, 2, 4, 8, 16, 32, 80, 96 and 128. Every case retains the user's random
128K input and 1024-output CLI, the existing synthetic KV connector and
synthetic acceptance length five. These measure complete HTTP decode
serving, not real prefill latency or model accuracy. The existing directory
`4` is read only. Raw results, CLI arguments, sampled per-DP residency,
preemptions and comparisons are retained in directory `5`.

All ten cases completed with zero failed requests or preemptions. Mean TPOT
in directory `5` is 22.26, 22.72, 23.45, 24.13, 27.45, 34.38, 47.32, 56.17,
62.04 and 61.44 ms for BS1/2/4/8/16/32/64/80/96/128 respectively. BS128 had
104 simultaneously resident requests (13/DP) and peak waiting 24, so its
mean TPOT does not represent 16 resident requests/DP. The directory `4`
SHA256 manifest was verified unchanged after the sweep (eight files).

BS64 mean TPOT is 47.31981 ms versus 47.57654 ms in directory `4` (0.54%
lower), despite throughput increasing from 822.28 to 1144.40 output tokens/s.
Throughput improvement is not a 15% TPOT improvement. BS80 mean TPOT is
56.17375 ms versus 45.83038 ms (22.57% slower), with all 10 requests resident
on each DP. Old per-DP residency was not recorded, so that regression cannot
yet be attributed to a specific batching difference. Directory `4` has no
BS96 or BS128 baseline. Full comparisons are in `comparison_4_vs_5.md/csv/json`.

The final normal-graph profile completed at 18:29:04, with no
`launch_clamp_scalar` or `topKPerRowDecode` kernels. The exact selector is
`adaptive_topk_kernel<2048, false>` (624 calls). See
`exact2048_graph_final_rank0_summary.json`. The profile does not support
literal timing attribution: service graphs label ~5.2 ms as MLA combine,
whereas an isolated graph and eager profile show ~4.9 ms for the attention
main kernel and ~0.012-0.018 ms for combine. Likewise, the service scorer's
~9 us label contradicts its isolated ~0.85 ms GPU-event time. Do not treat
those mislabeled durations, or the large Fill label, as proven operation
costs. Raw traces are retained without editing.

The user's first priority is BS64 TPOT below 40 ms, ahead of KDA block-layout
work. Initial idle-only probes motivated group-four scorer reuse; the corrected
production-layout validation and full-service measurements are recorded below.
Independent-row persistent-CTA tuning did not help. MLA schedule changes
and a Triton prototype did not beat the existing FP8 native path.

The draft's BF16 CAT input is converted to e4m3 inside the vendor kernel;
`descale_q` is applied afterward. Predividing Q by q_scale is therefore
incorrect. The new `VLLM_HCU_K3_DSPARK_FP8_QUERY=1` path moves the same cast
ahead of attention and selects the 64-row native FP8 kernel. A small Triton
cast preserves CAT's nonsaturating overflow (>464 -> NaN, 464 -> 448),
which differs from this torch build's saturating Tensor.to conversion.
The default gate covers gfx938 with 24 local heads and a 512+64 query,
matching K3.1 TP4. Other shapes retain CAT. The original CAT path remains
available with the flag set to zero. Eight
real-backend GPU checks passed, covering nonunit Q/K scales, padded physical
pages, overflow and graph replay after changing Q, lengths, tables and
scales. At eight requests and 128K context, the isolated full call including
conversion is ~3.426 ms versus ~4.960 ms for CAT. Full-service validation at `ea049464` completed all 64 requests with 1024
output tokens and acceptance length five. Mean TPOT fell from 47.31981 to
45.32948 ms (4.21%); the below-40-ms target remains unmet. All eight DPs
reached eight resident requests with zero preemptions. The normal graph
trace contains 130 query casts and 130 native FP8 attention kernels, with
zero clamp or legacy TopK kernels. Results are retained under
`bench_k31_1128_128k_5/experiments/draft_fp8_ea049464/`.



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

The completed capacity and 512-output boundary checks preceded the user's
unprofiled sweep. The 1024-output boundary diagnostic was interrupted and
its requests were drained before benchmarking. Idle-only microbenchmarks
and the final normal-graph trace follow the sweep. The original `4`
directory is read only throughout.

The extra CPU MLA ownership/clamp suite reports 38 passed and four failures.
An isolated extraction of the original `c6dd294` sources and the same full
test selection reproduces the identical four failures: two old sparse
backend stub imports, a missing `causal` fixture attribute and the old test
expecting post-capture metadata growth. They are not introduced by the new
query path (`draft_query_baseline_full_compat_fixed.log`).


## Captured SP collectives and uniform scorer reuse

Captured gfx938 TP4 SP calls can reuse the existing AITER IPC communicator
and copy-in pool, without allocating another communicator. BF16/FP16
reduce-scatter and BF16/FP32 all-gather use the native path; aligned packed
INT8 all-gather reinterprets words as FP32 for a byte copy, with no numeric
conversion. Unsupported sizes, eager execution and missing communicators
retain phase-routed collectives. `VLLM_HCU_K3_SP_MOE_AITER_COLLECTIVES=0`
restores the prior capture path. Native reduce-scatter returns None after
writing output, so the helper returns its allocated output explicitly.
GPU graph tests changed inputs after capture and verified exact integer
reductions and arbitrary INT8 payload bits. Fractional BF16/FP16 RS agrees
within the expected reduction-order rounding (RMS relative difference
0.41%/0.04% versus RCCL); inputs and outputs keep their original dtype. At 64 total rows, BF16 RS measured
39.17 -> 19.58 us, BF16 AG 42.28 -> 18.45 us and packed INT8 AG
32.78 -> 16.06 us. These are isolated measurements, not a TPOT prediction.
Read-only worker audits expose per-kind/dtype capture counts.

The sparse scorer uses group four only under a FULL graph descriptor with
uniform_token_count=8, 32 indexer heads and rows divisible by eight. The
manager's replay compatibility check preserves that uniform request shape;
four consecutive queries share the same request block table. Eager, mixed,
PIECEWISE and varlen descriptors keep group one. The descriptor scope wraps
the returned capture callback, including warmup, and always resets.
`VLLM_HCU_INDEXER_GROUPED_REUSE=0` disables reuse. The corrected GPU fixture uses the actual indexer page format: a plane of
64 x 128 FP8 key bytes followed by 64 FP32 scales, with physical page padding.
The earlier token-interleaved fixture did not represent the production indexer
layout and is not used as correctness evidence. The production-helper replay
test changes Q, distinct per-request tables and causal lengths (including
zero). All three phases match independent-row scoring exactly over about
3.35 million valid, nondegenerate logits per phase, with nonunit scales
(`grouped_scorer_production_layout_gpu.json`).

Full 8-pod validation at `e00892a1` completed 64 requests with 128K input,
1024 output and synthetic acceptance length five. Mean TPOT was
40.005169 ms, versus 47.319811 ms in baseline directory 5 (15.46% lower),
47.576543 ms in directory 4 (15.91% lower), and 45.329480 ms after the draft
query change alone (11.75% lower). This is still above the user's 40-ms
target. Every DP reached eight running requests, with zero failures or
preemptions. Results and all 32 immutable worker audits are under
`bench_k31_1128_128k_5/experiments/sp_aiter_group4_e00892a1/`.
All workers reported 34,458 KV blocks. The service captured BF16 RS and BF16
AG; the generic packed INT8 transport was tested separately but was not
engaged by this actual serving path.

The subsequent normal graph trace completed and contains group-four scorer,
AITER RS/AG and draft FP8 query kernels, with zero `launch_clamp_scalar`
or legacy `topKPerRowDecode` kernels. Existing service trace duration/name
association limitations still apply. After this profile and standalone
probes, the next unprofiled repeat stalled. At 19:55 on November 28,
all four DP2 workers were sampled at the fill block-ID device copy; all
other DPs were waiting in CPU DP synchronization. This establishes observed
blocking locations, not a root cause or proof against profiler/collective
interactions. The interrupted repeat has no completed performance result
and retains its logs and an interruption record. A controlled 8-pod restart
at 19:57 preserves the same source/configuration and runs consecutive
unprofiled validation before further profiling.

Other idle-only prototypes were screened without deployment: Triton MMA
scoring and sparse attention were slower than native kernels; KDA gate
BF16 GEMM layout changes made negligible difference. Gathering selected
FP8 KV into a BF16 dense-attention input showed a small isolated gain but
has not passed the required dynamic-length and invalid-index validation,
and is not part of the deployed result.

## User-requested full sweep 6 and final trace

The user identified profiler-then-reuse as an existing service restriction and
requested no further hang investigation. The recovered service retained runtime
revision `e00892a1` and the same configuration. All ten independent user CLI
cases ran first; profiling was deliberately the final GPU operation.

Directory `/pod/workspace/bench_k31_1128_128k_6` contains every raw JSON,
CLI command/log, per-DP metrics, immutable 32-worker audit and 4/5/6 comparison.
All 431 measured requests completed, producing 441,344 output tokens, with
zero failed requests, zero preemptions and acceptance length five in each case.
Baseline 4 and 5 raw JSON SHA256 manifests match before and after the sweep.

| BS | 4 mean TPOT ms | 5 mean TPOT ms | 6 mean TPOT ms | Reduction vs 5 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 23.12 | 22.26 | 19.12 | 14.10% |
| 2 | 23.55 | 22.72 | 19.43 | 14.46% |
| 4 | 24.26 | 23.45 | 20.23 | 13.74% |
| 8 | 24.80 | 24.13 | 20.80 | 13.80% |
| 16 | 28.03 | 27.45 | 23.61 | 14.00% |
| 32 | 34.88 | 34.38 | 29.52 | 14.14% |
| 64 | 47.58 | 47.32 | 40.08 | 15.31% |
| 80 | 45.83 | 56.17 | 47.60 | 15.27% |
| 96 | - | 62.04 | 53.46 | 13.83% |
| 128 | - | 61.44 | 52.22 | 15.01% |

BS64 mean TPOT is **40.076634 ms**, 15.76% below directory 4 and 15.31%
below directory 5, with eight requests resident on every DP. It remains
above 40 ms; the earlier standalone 40.005169-ms result is also above 40.
BS80 improves over 5 but remains 3.85% slower than directory 4. Directory 4
has no BS96/128 baselines. BS96 placement peaked at 11-13 requests per DP,
rather than a strict twelve on each. BS128 reached 104 resident requests
(13/DP), with 24 waiting, so its mean TPOT is not a fully resident BS128 result.

All 32 audits retain 34,458 KV blocks, QKV aliases and capacity-64 LL handles.
The minimum raw free device memory was 3.6738 GiB. Captured SP transport
is BF16 RS/AG; the generic INT8 helper was not engaged by this service.

The final trace uses 64 requests, 128K input and 128 output, explicitly eight
requests per DP. All 64 completed and both worker profiler RPCs succeeded.
All 32 compressed traces are listed in `trace_manifest.json`; rank zero is:

`/pod/workspace/vllm_prof/bench6_final_bs64_dp0_pp0_tp0_dcp0_ep0_rank0.1795869216037529956.pt.trace.json.gz`

Rank zero contains 127,426 kernels across five streams. It has zero clamp
and zero legacy TopK kernels, 624 exact Top2048 calls, 624 group-four scorer
calls, 4,784 AITER RS and 4,784 AITER AG calls, and 130 draft query casts
with the corresponding native FP8 attention calls. Raw traces are unfiltered.
The previously documented graph duration/name association limits still apply.
No benchmark or microprobe was run after this final profiling operation.
