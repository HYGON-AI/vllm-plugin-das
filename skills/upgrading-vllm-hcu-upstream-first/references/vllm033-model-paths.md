# vLLM 0.33 HCU serving profiles

Use the linked server command with the referenced Core, Adapter, Plugin and
DTK packages. After an upgrade, verify the selected backend and actual native
kernel, replay both Graph modes and exercise generation. Record model accuracy,
draft acceptance and latency with the measured hardware and request mix.

## GLM-5.2 Channel INT4 W4A8

Use TP8 with `--attention-backend FLASHMLA_SPARSE --moe-backend aiter
--kv-cache-dtype fp8_ds_mla` and the validated 8192-token model and batch limits,
64 sequences and `--gpu-memory-utilization 0.94`. Adapter owns the CLI-aware
GLM DSA route and sparse packed KV admission. Plugin registers SlimQuant from
the checkpoint and prepares AITER `moe_c` weights while they are still packed,
using the compatible AITER W4A8 provider. The launch uses automatic capability
and checkpoint discovery. [Server command](https://github.com/HYGON-AI/adapter-das/pull/268#server-command) · [Plugin #578](https://github.com/HYGON-AI/vllm-plugin-das/pull/578) · [AITER #35](https://github.com/HYGON-AI/aiter-das/pull/35)

The validated sparse layout is `fp8_ds_mla`. Adapter rejects explicit E5M2 for
this layout before normalization. The gfx936 TP8 validation completed both
Graph captures and scored 64/64 on HumanEval at concurrency 64. The gfx938
coverage is portable configuration and admission using the same server flags.
[Architecture and validation evidence](https://github.com/HYGON-AI/adapter-das/pull/268#validation)

## GLM-4.7 Channel INT8 W8A8, 128K context

On gfx936 TP8 use `--attention-backend FLASH_ATTN --moe-backend aiter
--kv-cache-dtype fp8_e5m2`, prefix caching, MTP3 and `--max-model-len 131072`.
The tested server uses `--safetensors-load-strategy eager` for weight reads and
`FULL_AND_PIECEWISE` inference. [Server command](https://github.com/HYGON-AI/vllm-plugin-das/pull/584#server-command)

DTK FlashAttention 2.8.4 has a 16,384-token total gather workspace during
Graph capture. For captured E5M2 calls with `max_seqlen_q > 1`, compute the
gather capacity as `block_table.numel() * kernel_block_size`, including repeated
prefix pages across requests. The Plugin uses Core paged Triton attention when
this bound exceeds the workspace, with the existing E5M2 K/V and per-tensor
descales. Verify changed-query and changed-length replay and generation near
the configured limit. On gfx936, a TP8-shaped layer replayed a 131,072-token
cache and changed Q with a 65,537-token cache within 0.0005 maximum absolute
error versus FP32. The full model generated 24 tokens from a 131,000-token input
and scored 63/64 on HumanEval at concurrency 64. [Plugin #584](https://github.com/HYGON-AI/vllm-plugin-das/pull/584)

## DeepSeek-R1 W4A8 TP8 + EP8

The gfx936 DP1 profile uses `--tensor-parallel-size 8 --enable-expert-parallel`,
`--distributed-executor-backend mp`, `--all2all-backend allgather_reducescatter`,
and `--attention-backend FLASHMLA --moe-backend aiter --kv-cache-dtype fp8_e5m2`.
Keep `--block-size 64`, prefix caching, MTP3 with `use_local_argmax_reduction`
set to `false`, and `--no-async-scheduling` for the measured run.
[Server command](https://github.com/HYGON-AI/vllm-plugin-das/pull/580#server-command)

Use resident packed expert weights, DP1 and rank-local EP. Plugin tracks
local checkpoint slots, passes global expert IDs to Core's loader, and maps
and masks routes before the AITER INT4 `moe_c` call. Core performs the expert
output reduction. Preserve the plain TP path as a separate admission case.
The evidence covers partitioned operator numerics, changed-route Graph replay
and four successful eight-card chat requests with 204/351 MTP drafts accepted.
[Plugin #580](https://github.com/HYGON-AI/vllm-plugin-das/pull/580) · [Adapter E5M2 #273](https://github.com/HYGON-AI/adapter-das/pull/273)

## HY4 Flash W4A8, text 64K FP8 KV with HiSparse and DFly5

For the DMA/capacity candidate, see
[`docs/validation/hy4-hisparse-dma-capacity.md`](../../../docs/validation/hy4-hisparse-dma-capacity.md).
Keep the physical block stride and distinct resident/hot layer offsets intact;
do not trade a smaller hot union for capacity. Check ROCm's 4096-byte allocation
tail against the actual MLA page width, and refresh DMA address geometry on
native cache rebinding. Instance batching belongs only to HCUHiSparseConnector.
Compare warmed serving results with identical model length, memory policy and
request counts. Inspect preemptions and running concurrency alongside tokens/s;
CPU descriptor gains alone do not qualify end-to-end performance.
The paired source evidence and server/client commands are in
[Plugin #606](https://github.com/HYGON-AI/vllm-plugin-das/pull/606), with the
large-registration native dependency in
[Adapter #295](https://github.com/HYGON-AI/adapter-das/pull/295).
Retain both 64-request repeats; do not compare them with the older 128-request
cohort. A 64K workload can finish without any host reads, so require nonzero
native H2D evidence. The 3GiB forced-host budget is functional coverage rather
than a deployment recommendation. Keep CPU suites outside timed windows;
suspending them can invalidate subprocess-timeout tests.

The paired gfx936 TP4 profile uses `FLASHMLA_SPARSE`, `fp8_ds_mla`, AITER,
DFly5 and `FULL_AND_PIECEWISE`. Use `--attention-config` with a `hisparse_config`
object and `--kv-transfer-config` with `HCUHiSparseConnector`. The reference 64K
command uses `--max-model-len 65792`, 4 sequences, an 8256-token scheduling and
batch budget, and prefix caching disabled. The later combined trial is a
separate 16-sequence profile. [64K server command](https://github.com/HYGON-AI/vllm-plugin-das/pull/549#server-command) · [Combined server and client](https://github.com/HYGON-AI/vllm-plugin-das/pull/554#48887-server-and-client-reproduction)

With the CLI activation change, use the parsed flags as the source of HiSparse
selection. Leave `HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES`, `HCU_VLLM_HY4_HISPARSE`,
`VLLM_USE_V2_MODEL_RUNNER` and `VLLM_WORKER_MULTIPROC_METHOD` unset for automatic
V2 and spawn selection. An explicit `VLLM_USE_V2_MODEL_RUNNER=0` rejects HiSparse.
The combined-profile smoke verified this startup separately from the long-context
and accuracy runs. [Plugin #554](https://github.com/HYGON-AI/vllm-plugin-das/pull/554#48887-server-and-client-reproduction)

Verify the actual resident/hot slot mapping, nonzero host-to-device bytes,
retrieval at several offsets, and DFly draft/acceptance counters. Measure
throughput and latency against a matched device-only baseline. The #549 run
reported 65,536 input tokens, 256 output tokens, 161/164 HumanEval at concurrency
64 after correcting reasoning-parser publication, and lower throughput than
the device-only control under its memory budget. [Qualification results](https://github.com/HYGON-AI/vllm-plugin-das/pull/549#validation-on-02-gfx936-tp4)

### HY4 Flash channel W4A8 with TP4 prefill sharding

For gfx936/80CU TP4 with EP disabled, use the 64K text profile above with
8192 batched and scheduled tokens. With DFly5 and HiSparse enabled, keep
the Engram and fused router settings and add both options to the same
`--additional-config` object for the combined experiment.

```json
{"hyv4_flash_engram_cpu_offload":true,"hyv4_flash_fused_router":true,"hyv4_flash_compact_hisparse":true,"hyv4_flash_share_indexpool":true}
```

The compact layout groups the 30 sliding-window layers into three groups
of ten. Verify that the IndexPool page stride is 503808 bytes and that
the scheduler and all workers use the same configuration. Restart the
service when changing this layout. For the shared selection path, compare
logical indices on every worker with independent scoring at 8192 rows.
Each worker owns interleaved 128-row tiles and gathers 511 indices per row.
Keep the original path outside the supported widths.

With compact HiSparse and FP8 fusions enabled, the host writer can reuse
a completed 12-layer row mirror for a subsequent full-page spill. Check
that all 12 source and destination ranges match, the event covers every
layer and the transfer IDs belong to the same forward step. Check partial
pages, draft layers and restore transfers against the original DMA path.
Retain the normal completion event even when all pages match. For BS4,
repeat the 8192/1024 test and compare per-request draft rounds and time
to the last completion alongside mean TPOT.

The TP4 iHC fast path activates automatically on eligible workers after
a group vote. For 6144 through 8192 rows check the local residual lengths
and full restoration before Engram and the final head. Test an uneven row
count and a subsequent short decode on the same compiled model. Recheck
cache reuse with a worker voting against the optimization.

Benchmark 8192 input and 1024 output tokens with prefix caching disabled,
12 GiB device KV and a 64 GiB host pool. Warm long inputs and the full
batch before each measurement. Record JIT activity, TTFT, TPOT, draft
acceptance and preemptions. Check all 164 HumanEval tasks at concurrency 64
against the same-card baseline. Report host cache misses separately.

### HY4 Flash channel W4A8 with TP4 and EP4

On gfx936/80CU, start with the TP4 HiSparse text profile and add
`--enable-expert-parallel`. Keep DP1, linear placement, the default
`allgather_reducescatter`, `--moe-backend aiter`, BF16 activations,
`fp8_ds_mla`, DFly5 and `FULL_AND_PIECEWISE`. Leave the expert weights
resident. Engram CPU offload is independent. Set `hyv4_flash_fused_router`
to true in `--additional-config` to enable the optional single-group router.
Late TP reduction is bypassed with EP. This profile excludes DP+EP, TP8+EP,
EPLB, expert offload and redundant experts.

Check every routed layer on all four workers. Attention stays TP4. Routed
experts use internal TP1 and EP4, with 128 consecutive experts per rank from
the 512 global experts. Validate the global-to-local map and remote-only
rows. The stock AITER kernel processes four local 384-channel tiles per
expert to retain the TP4 activation quantization boundaries. Core owns the
final routed reduction. No additional AITER tuning file is needed.

Test mixed and remote-only routing, partial and full padding and changed
inputs during Graph replay. Report HumanEval at concurrency 64 and performance
against TP4 separately. With fusions enabled, batches of 6, 12, 24, 48, 96
or 192 token rows can run the four tiles in a single AITER call. Check
the projection counts and the additional scale memory. For the three-axis
IndexPool path, verify interleaved position selection and exact BF16 and
FP8 outputs before comparing speed.

For 4096 through 8192 contiguous rows and a SwiGLU limit of 10, EP can
share sorting and input quantization across all four tiles. Each tile still
uses two AITER W4A8 GEMMs. On each TP4 + EP4 worker, check for four
`_local_act_quant` launches per routed layer per prefill step, one per
tile. The kernel rounds to BF16 before INT8 quantization. Check both
values and scales on local and masked rows. Keep
the default AITER quantizer and disable tuning overrides for this test.
If prequantized Marlin inputs are unavailable, the block sizes differ or
the quantizer is overridden, expect the original per-tile AITER calls.
Compare with the same TP4+EP4 profile and identical graph capture sizes.
[Server and validation](https://github.com/HYGON-AI/vllm-plugin-das/pull/716)

### Checking TP4 activation quantization and iHC on gfx936/80CU

For TP4 without EP, keep all 512 experts on each worker with a local width
of 384. The fused path accepts 96 through 8192 contiguous token rows with
the default AITER quantizer, top-16 routing and a SwiGLU limit of 10.
On each TP4 worker without EP, expect one `_tp4_act_quant` launch per
routed layer per step. For 16 requests and DFly5, check the actual
96-row FULL replay. Capture and replay with different inputs and compare
both INT8 values and FP32 scales. Include
4069 and 4070 rows to exercise the HIP and Triton rounding rules on either
side of the 25 million element switch. Repeat with overridden quantization
settings to check the fallback.

For iHC with four channels of width 3072, compare FP32 partial sums and
BF16 output against Core. On gfx936 with 80 CUs, check for the HIP
wave reduction at 192 through 8192 rows when hipcc and Ninja are available.
At 96 through 191 rows, or without the optional provider, expect the Triton
row kernel. Keep Core's single-row kernel for smaller batches.

For TP4 without EP, check the paired AITER Marlin modes at 96, 144, 168
and 192 rows. Only use the alternative pair if both selected keys, modes
and matching block sizes are present. Check 16-head window prefill on
unpadded batches between 1024 and 8192 rows. Compare the direct BF16
query projection and the RoPE tail with the regular MLA path. Keep the
resident 8-head path separate. Validate the FP32 vocabulary projection
at 16/17, 32/33 and 768/769 rows with the 120832-token head. Compare TP4
to TP4 on the same cards. Record draft acceptance separately for the random
benchmark and HumanEval.

### Measuring 8K input and 1K output on gfx936 TP4

Keep the same four devices, memory budgets and graph buckets across builds.
For the text throughput profile, disable prefix caching, set the model length
to 67584 and both token budgets to 8192. With 128 sequences and DFly5 the
largest uniform verification bucket is 768 tokens. Verify FULL and PIECEWISE
replays in the server metrics. Record actual running and waiting requests,
preemptions and the peak overlap after first token at each concurrency.
Warm each batch size before measuring. Check for new JIT work during the
timed interval. Compare output tokens/s, TTFT, TPOT and queue time separately.

Take deltas of the speculative counters across the same requests. Divide
accepted draft tokens by proposed draft tokens for acceptance. Divide
accepted draft tokens by verification rounds and add one for tokens per
round before truncation. Compare per-position acceptance to the total
number of rounds. Random prompts can yield repeated output that makes
acceptance unusually high. Recheck with the same text dataset, compare the
HumanEval task IDs at concurrency 64, and retain all 164 outcomes.

On gfx936/80CU, check short TP4 decode at 1, 4 and 16 concurrent
requests with DFly5. Count six target rows per fully drafted sequence.
For each routed layer, check that `_pack` still has a device assertion.
Up to 256 rows, the 512-expert Top16 kernel checks all IDs internally.
Replay a changed final ID and verify both bounds. Check `_mask_inactive`
against non-finite padding when the AITER prefill provider is available.

For TP4 FP8 DS MLA, look for `_concat` writing to the query workspace
at up to 96 rows, or up to 768 rows for head-major inputs. Check actual
strides and verify that the next workspace row is untouched. For greedy
drafts of 1–7 rows, compare the local top token against full logits on all
four ranks, including ties. This extension requires a unanimous TP vote
and a vocabulary of 120832. Compare all four timelines before attributing
a long collective to communication. A delayed graph launch on one worker
can stall its peers.

For kernel attribution, use the [OpenDAS profiler](https://developer.sourcefind.cn/codes/OpenDAS/dcu-infer-pilot)
on one rank. Check dispatch coverage before assigning gaps to the host.
Separate routing from the W4A8 expert kernel. In particular, inspect both
group selection and expert selection for a single group. Keep Core's bias,
normalization, padding, index dtype, capture callbacks and routing type.
Compare experts by ID as well as slot order, then check changed-input replay
and full-model accuracy. For any change to TP collectives, require rank
agreement and include the agreed result in the compilation cache identity.

## HY4 Flash W4A8, single-image DFly5

Use the gfx936 TP4 device-resident profile with `--limit-mm-per-prompt
'{"image":1,"video":0}'`, `--enable-prefix-caching`, DFly5 and native V2
`FULL_AND_PIECEWISE`. Enable the vision path by omitting `--language-model-only`.
The profile has HiSparse, video, and encoder Graph disabled. At 64 sequences,
DFly5 verification needs a FULL bucket of 384 tokens, six per request. Preserve
the published capture sizes and test repeat-image hits, a different image with
the same text, and actual FULL and PIECEWISE replay.
[Server command](https://github.com/HYGON-AI/vllm-plugin-das/pull/560#server)

The GPU trial used a broader admission patch with the same execution path.
It scored 7/8 on the MathVista testmini pilot at concurrency 8 and 162/164 on
text HumanEval at concurrency 64. The submitted narrower guard passed Core CLI
and portable checks. Track image accuracy and DFly acceptance with each workload.
[Plugin #560 validation](https://github.com/HYGON-AI/vllm-plugin-das/pull/560#validation)
