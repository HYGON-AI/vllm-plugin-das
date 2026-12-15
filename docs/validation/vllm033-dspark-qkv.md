# Channel-FP8 draft Q/KV scheduling

The target's FP4 attention already splits the verified native Q RoPE and KV
insertion. Native draft attention still used the horizontally fused kernel;
the v1 serving trace measured three such draft calls at 320.956 us in total.

Reuse that existing Q/KV schedule in the owned Channel-FP8 draft constructor.
Bind only exact native attention instances whose method has not been replaced.
The common native class and all other instances stay unchanged. The runtime
eligibility, installed-provider qualification and original-method fallback are
shared with the target. Unsupported layouts, topology, metadata and token
counts retain the native method. Context-KV precomputation stays native: its
Q-normalizing kernel has a distinct rounding contract.

The shared helper is extracted from the target method without changing its
eligibility or arithmetic. There are no new knobs or assumptions about the
number of draft layers, request length or batch size.

On nmz30/gfx938, 33 device checks passed against the actual native draft method:
M=1/7/17/35/42/64/129/257, pages32/64, full/partial slot maps, masked slots,
all untouched cache bytes, input immutability, profile metadata, idempotence
and foreign-method preservation. Three graph replays per case change Q/KV,
positions, slot maps and sin/cos values. Both Q and complete KV cache bytes
match exactly, including the native fallback beyond the split range.
Six shared-consumer constructor checks also pass after the additional hook.

The first test attempt assigned a read-only native property in its fixture;
the corrected fixture uses the actual property. No numeric tolerance changed.
Whole HumanEval164, actual dispatch traces and paired serving performance are
still required before claiming a model-level benefit.

## TRA-114 review synchronization (2026-12-11)

A lazy `Fp4Query` no longer stores rotated BF16 values across executions that
reuse the same buffers. Each execution materializes its query once locally,
so row chunks share that execution's values while later batches see updated
query/position buffers. Split Q/KV preserves native Inf scale-byte behavior
and requires operator contract version 2 before bypassing qualification.

Source: `b0fa7de02ec6e620525a7e1f55b73a3f86459ad6`. CPU contracts passed
105 cases (one device test skipped), plus 18 draft Q/RoPE cases. The changing
batch regression simulates buffer reuse on CPU; it is not a HIP Graph result.
Earlier device/model/performance results apply to their recorded revisions.

## Deferred-query profiling correction (2026-12-14)

Metadata-None profiling now materializes the full lazy BF16 query while the
reader scratch reservation is live. Core's allocator peak therefore observes
the retained unrotated query, full rotated view and actual rotation
intermediates, instead of budgeting only a bounded scoring-row slice. The
profile releases the rotated view on return; real pure-decode execution stays
lazy and prefill still rotates once locally per execution without cross-batch
caching.

A CPU lifetime regression checks rotation during the scratch lifetime. A real
gfx938 allocator test with 32768 query rows verifies that the profiling peak
covers the full rotation peak and that the transient allocation is released.
This addresses startup KV-budget undercounting; it does not establish complete
model memory/accuracy or vendor-private scratch qualification.

The three existing startup-profile fixtures now supply real lazy `Fp4Query`
views instead of `None`. They exercise the CPU rotation and check that its
output is released without caching, while retaining frozen-capacity,
ratio-specific staging-pool reuse and scratch-lifetime assertions. The 32768-row
allocator and native Inf Q/KV regressions live in
`tests/vllm033/gfx938/test_decode_profile_qkv_hcu.py`, marked `hcu` and selected
only by `device-gfx938`. CPU profile and query-lifetime cases remain portable;
the strict result gate continues to reject skipped tests.

The follow-up validation passes 183 related portable cases without skips and
both moved gfx938 cases, including native Q/KV Inf-scale byte parity. All
four affected portable/device JUnit reports pass the unchanged strict gate.

## Mixed-batch lifetime and CPU zero-start correction (2026-12-14)

The prefill loop kept its full rotated BF16 query alive until `execute()`
returned, overlapping decode staging and logits in a mixed batch. Release
`gathered` and `prefill_bf16` together after the final prefill chunk. The query
slices passed to the provider are inline temporaries, so no local slice pins
the released storage. Rotation still happens once across all prefill chunks
in each execution, and metadata-None profiling still executes the full
rotation while reader scratch is live.

A regression uses two decode rows, three prefill rows in three chunks and
one padding row, including reused and independent KV gathers. At decode entry
it checks weak references to the full rotation and every query slice, plus
the native `StorageWeakRef.expired()` handle for the underlying allocation.
Two executions update the same query and position buffers in place and check
the prefill values, row outputs and padding exclusion. A separate
pure-decode case confirms no BF16 rotation occurs.

`_zero_starts()` now checks `device.type == 'cuda'` before querying capture on
a cache miss or growth. The independent CPU cache miss/hit/growth test observes
the real capture function without replacing any CUDA interface; the full-chain
fixture no longer replaces that function either. The original code reproduced
both failures: a live BF16 tensor at decode entry, and the real HIP Torch
`no ROCm-capable device` exception for a CPU zero-start request. After the fix,
84 related portable cases pass without skips. A gfx938 regression also covers
real capture with a cold cache, a warmed-cache hit and growth beyond capacity,
including changed-output replay and eager growth after capture. These checks
do not measure whole-model memory or TPOT.

Round-four relevant portable checks pass 186 cases without skips. All three gfx938 cases pass, covering cold/hit/growing zero-start capture and replay, the 32768-row profile and native Q/KV byte parity. Mixed-batch release is verified with tensor, view and StorageWeakRef checks; no model-level memory or TPOT measurement is claimed.

## Graph input lifetime and Q/KV preflight

A captured FP4 selector can retain a warm zero-start address after its Python
view is gone. Eager growth keeps earlier allocations alive and at least doubles
capacity. In a serial worker their total storage stays below twice the
largest pool. A cold or growing request during capture still records its own
zero fill without changing the shared pool. Two warmed graphs with no live
Python views retain their original storage after another eager growth and
replay correctly on gfx938.

The Q/KV split declines unresolved negative views before any write. An
out-of-memory error during qualification propagates to the caller without
disabling the device. The native Inf-scale and cache-byte checks still pass.

## Compressor projection policy and boundary checks

Ordinary input projection and the CSA2 compressor chain use the fixed
eight-partition implementation from [Adapter #340](https://github.com/HYGON-AI/adapter-das/pull/340)
by default on eligible gfx938 inputs. Missing or incomplete providers, older
versions without fixed `SPLIT_K = 8`, batch-invariant mode and unsupported
inputs use `torch.mm(..., out_dtype=torch.float32)`. An explicit decline or
empty result also falls back. OOM and launch errors propagate.

No new environment variable is required. The existing master switch
`VLLM_HCU_USE_CUSTOM_OPS=0` disables the projection. To isolate its effect
while keeping Q/KV fusions enabled, use the existing
`HCU_DISABLE_OPS=vllm_compressor_gemm`. The same comma-separated list accepts
`vllm_qkv_rope` and `vllm_qkv_norm_int8` independently. The existing FP4
compile factor includes the projection policy and fingerprints installed
optional provider files. Restart workers and recapture graphs after changing
the policy.

The gfx938 check used the DeepSeek-V4.1-Flash Channel INT4 W4A8 checkpoint.
It compared the same leading rows at M=64/65 for N=1024 (CR2, layers 2, 8
and 14) and M=128/129 for N=512 (CR1, layer 20), always with K=5120.
Inputs were normalized checkpoint embedding rows starting at token IDs
4096, 8192, 16384, 32768, 49152, 65536, 90112 and 110592. They are proxies
for layer activations. Prior CR2 state and the remaining history stayed
fixed. The check ran Core compression and normalization at epsilon 1e-20,
the FP4 index cache writer, LightOp paged logits and Top-512 selection.
Each of the 32 groups used 64 fixed queries over 1024 entries.

| Comparison on shared rows | Max FP32 projection difference | Changed BF16 latent elements | Changed cache bytes | Queries with changed index order or contents | Queries with changed Top-512 membership |
|---|---:|---:|---:|---:|---:|
| Previous Split-K across the boundary | 7.15e-7 | 251 | 3 | 96 | 5 |
| Fixed Split-K across the boundary | 0 | 0 | 0 | 0 | 0 |
| Fixed Split-K vs native on either side | 1.73e-6 | 403 | 11 | 249 | 7 |
| Compressor disabled or master off vs native on either side | 0 | 0 | 0 | 0 | 0 |

Each comparison covers 2048 queries. Seven queries each replaced one index
with fixed Split-K versus native. The counts for either side are reported
separately from the cross-boundary comparison. Each policy ran 64 projections.
All 64 default calls reached the Triton provider. Disabling the compressor
alone or switching off the master made zero calls to it. The check does not measure generation accuracy or TPOT.
