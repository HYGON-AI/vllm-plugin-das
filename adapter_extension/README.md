# HCU vLLM DAS optimization plugin

Independent Flash public-registry publication and health contract:
[v0.33 provider ownership](../docs/validation/vllm033-upgrade.md#ownership-and-changes). Its
activation dependencies are independent of the optional RMS provider.

`hcu-vllm-das-plugin` is the optimization-only extension for official vLLM
0.33 and `adapter-das`. The adapter owns the HCU platform and runtime
lifecycle; this wheel contributes optional, independently removable operator
optimizations through the adapter extension API.

Ordinary Qwen Channel FP8/INT8 and BF16 AITER EP4 serving requires no
manual extension selection. Reinstall the wheel to refresh its entry points.
Use the checkpoint's matching `--quantization` and `--moe-backend` options.
Only the [paired strict IPC protocol](../docs/strict-preload-v033.md)
requires a separate opt-in for these models.

Version `0.33.0` targets the `v0.33.0` branch. Migration status and current
evidence are recorded in [v0.33 validation](../docs/validation/vllm033-upgrade.md);
the v0.32 documents below are historical evidence and do not certify v0.33.
Separate extensions provide default-OFF RMSNorm, HCU FlashAttention, SlimQuant
and the AITER INT8 backend below. Core retains CT scheme selection,
weight loading, generic quantization and kernel construction.

It also provides an explicit HCU FlashAttention backend selected by
`--attention-backend FLASH_ATTN`. The backend keeps vLLM's official metadata,
scheduler and allocation. Its public `AttentionImpl` owns the HCU provider call
and dense HND/NHD cache views, routes BF16 and explicit E4M3 writes to the native
vLLM writer, and retains a Plugin E5M2 writer and shared descale adapter. E4M3
prefill uses Core's byte-preserving gather, explicit OCP E4M3 conversion to the
query dtype, and vendor varlen attention; decode without LSE retains vendor
paged attention, while explicit decode-LSE requests use the bounded composition.
See the [E4M3 implementation and validation](../docs/validation/vllm033-flash-e4m3.md).
The kernel page is 64
tokens. It neither copies nor replaces the official Flash forward method and
does not require private HCU hooks in the Core.

## DeepSeek V4.1 prefill defaults

For AgentX on a PCP8 LayerSplit deployment, including a standalone single-node
deployment without PD transfer, set
`VLLM_HCU_DSV41_SLO_SCHEDULING=1` to select the existing PCP8 SLO policy.
It requires the V2 runner, DP1, PP1, chunked FCFS prefill,
`long_prefill_token_threshold=0` and a 32768-token budget. Standalone startup
rejects incompatible SPF/SLO settings even when no batch wait window is set.
Mooncake is required only when the deployment also transfers KV to a
decode worker. The preset is off by default. It enables SPF, prefix probing,
90-second aging, medium slots, slack, fairness, cohorts, SLO, balance
and headroom. Explicit legacy settings take precedence and must satisfy
the existing dependency checks. Medium deadline remains a separate opt-in.

### DSV4.1 W4A8 PCP8 producer tuning

Humming's existing projection selection also admits prefix hits, first chunks
and continuations with 2,048–4,096 local rows and a LayerSplit page plan.
This applies to main and indexer WQ-B, WO-B and shared-expert Gate+Up and
Down on the full-batch layers. Complete cold prompts keep their original
thresholds. The 2,048–4,096 range includes both endpoints and does not change
the separate ranges for the four extra projections.

To run all projections natively while keeping MegaMoE independently selectable,
set `HCU_DSV41_HUMMING=auto` and `HCU_DSV41_HUMMING_PROJECTIONS=native`.
Only `auto` (the default) reads the projection and MegaMoE group switches.
Global `humming` or `native` overrides both groups. `VLLM_HCU_USE_CUSTOM_OPS=0`
takes precedence over all Humming switches and forces native execution.

Two independent CPU options are off by default.

* `VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL=1` enables the existing ByteLevel
  frontend extension. With native tokenizers 0.23.3 and the DSV4.1 tokenizer,
  a text prompt of at least 4,096 IDs with one output token, skipped special
  tokens and no stop strings can prime the initial stream from a 16–32 ID
  suffix. The frontend searches for an ASCII boundary and rejects an incomplete
  ending. Other requests retain the extension's existing behavior. Model inputs,
  prompt accounting and KV keys always use the original request.
* `HCU_DSV41_PREFILL_CPU_MAP` specifies eight CPU lists in device order.
  On an unmasked eight-GPU host with the same device order in the worker
  processes, generate it before launch with the installed plugin.

  ```bash
  HCU_DSV41_PREFILL_CPU_MAP=$(hy-smi --showbus | python3 -m hcu_vllm_das.dsv41.prefill_affinity)
  export HCU_DSV41_PREFILL_CPU_MAP
  ```

  Pass the variable through to the serving container. Leave it unset if the
  device order is unknown or remapped. The helper divides each NUMA node's CPUs
  among its devices. On the first real LayerSplit forward, each runner narrows
  only its calling thread's mask, respecting the inherited cpuset. Explicit
  Core NUMA binding, invalid maps and fewer than four eligible CPUs skip pinning.

The batch window is independent. For the measured FCFS workload we changed
`"hcu_prefill_batch_wait_ms": 8` to `"hcu_prefill_batch_wait_ms": 32` inside
the existing `--additional-config`. This is an upper bound and can increase
latency at low load. The scheduler default is unchanged.

### Experimental asynchronous prefill

On the v0.33 V2 runner with PCP8, DP1, PP1 and LayerSplit, the P worker can combine
`--async-scheduling`, `VLLM_HCU_DSV41_SLO_SCHEDULING=1` and
`"hcu_prefill_batch_wait_ms": 8` in the existing `--additional-config` object.
Standalone V4.1 requires `--enable-layer-split` for either SPF/SLO or a
positive batch wait window. Without it, startup reports the requested
options before scheduler selection. A Mooncake producer is required only
for PD KV handoff.
In both synchronous and asynchronous standalone scheduling, a positive
wait window requires V2 PCP8 LayerSplit, DP1, PP1, chunked FCFS prefill
and `long_prefill_token_threshold=0`, even with SPF/SLO disabled.
Keep ROCm DeepEP HT DBO disabled. A zero or omitted window disables waiting
independently of the SLO preset. Use `--no-async-scheduling` to return to
the synchronous scheduler.

Check the reported KV capacity when sizing a deployment. On W4A8 DSpark
LayerSplit Mooncake producers with TP1, DCP1 and chunked prefill, the
physical sliding-window pools can share the second batch's token budget.
Sharing defaults to enabled for eligible asynchronous producers, independently
of the SLO preset and the batch wait window. To restore the original per-request
reservation while keeping asynchronous scheduling, add
`"hcu_async_swa_shared_pages": false` to the existing `--additional-config`
JSON object and restart the service. Use a JSON boolean. Setting it to
`true` or omitting it keeps the eligibility checks in effect.

At startup, check `Independent DSA async SWA layout` for `shared` or
`native`, the full-context capacity and extra pages above the base layout.
With a tight budget, sharing can fit more maximum-length requests but
leave too few pages to admit a long prompt behind a short one in the same
step. Compare batch utilization and TTFT on the target workload.

The planner budgets for both in-flight batches and the next full prompt
admission. A pending mixed batch can still pin retained context, draft
tokens and page rounding for each request. With one exclusive compressor
ring per request, the number of usable rings bounds these tails, including
requests awaiting Mooncake release. Without such a pool the planner uses
`max_num_seqs`. The floor is capped at the native reservation.
Small pools may fit fewer maximum-length requests than with a budget
that only accounts for two individual long prompts.

After fixing the maximum-length request capacity and compressor slots,
the byte-budget planner spends spare bytes on up to one batch of extra
SWA space. This lets short prompts enter before a long prompt whose full
input must still fit. All workers use the same token allowance, priced
across all SWA pools within the smallest worker budget. A tight budget
or the native page cap can still delay the long prompt. A block count
alone carries no spare-byte information, so direct calls to `materialize`
use the base reservation unless given the planned `swa_headroom_tokens`.
Core keeps its two-batch per-request limit and each pool checks available
pages before allocation. Automatic model length and explicit GPU block
overrides keep the original reservations.

Greedy first tokens can differ across dynamic AgentX batches. Compare
identical schedules as well as normal arrivals before enabling this
experimental path in production.

For a positive asynchronous window the plugin wraps the v0.33
`EngineCore.step_with_batch_queue` entry point in the engine process.
The window begins at the first arrival into an empty waiting queue.
With prefix probing enabled, the asynchronous scheduler estimates batch
work from uncached prompt tokens plus any replayed prefix tokens.
The smaller of the scheduling and batch token limits determines when
the batch is full. Resetting the local prefix cache ends the current
wait so planning can check the prefix again with the original arrival time.
An idle engine may return to its input loop until that deadline, subject
to the engine's polling interval. Full batches, urgent requests, running
work, outstanding batches and pending KV transfers bypass the wait.
The window never delays retirement to collect more requests.

The planner retains all in-flight request slots. It can skip a single-token
producer request awaiting its final result when estimating the next batch's
work. Core still owns KV lifetime, speculative placeholders and execution.
The SLO estimator uses the cadence of completed batches and the first
accepted local token. Use client measurements to evaluate end-to-end TTFT.

The opt-in asynchronous path snapshots continuation page IDs per batch
before Core advances token counts. This lets the LayerSplit runner plan
transport for chunked prefills while the previous batch is in flight.
Stale requests and requests with pending output placeholders bypass this
optimization.

### Memory and operator defaults

The W4A8 PCP8 producer (TP1, DP1, PP1, DCP1) uses 128 MiB for FP4 indexer
logits in both chunk planning and execution. Its single-node DeepEP HT
EP8 shared buffer uses the largest of 512 MiB and DeepEP's dispatch and
combine size hints, subject to the existing safety limit. This applies to
both default and explicit SM counts. If the shape or sizing metadata is
unavailable, the shared buffer retains Core's allocation.
The private DSpark buffer keeps its own sizing. Set
`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` or `VLLM_DEEPEP_BUFFER_SIZE_MB` to
override the corresponding default.

Eligible PCP short extensions try exact Q RoPE after device qualification.
Set `AX_TRA160_EXACT_ROPE=0` to disable it. Only the V4.1 W4A8 PCP8
producer described above defaults to FP4 prefill SLOTS, BF16 query RoPE
and direct wide Top512 writes. Adapter reads Top512 from the process
environment, so workers mixing producer and other FP4 readers leave
automatic direct writes off. Explicit settings still take precedence.
Use `HCU_DSV41_PREFILL_SLOTS=0`, `HCU_DSV41_PREFILL_ROPE=0` or
`HCU_DSV41_PREFILL_TOP512=0` to disable them individually. Set a switch
to `1` to opt in on other configurations. Device, layout and master
switch checks still apply.

## K100_AI: optional operator fallback on vLLM 0.33

Set `export VLLM_HCU_USE_CUSTOM_OPS=0` before launching the driver and all
workers, then run the same `vllm serve` command. Restart every process after
changing the switch. `unset VLLM_HCU_USE_CUSTOM_OPS` restores the original
defaults; `1` is **not** equivalent to unset for explicit opt-in features.
Accepted values are `0/false/no/off` and `1/true/yes/on` (case insensitive).

OFF overrides managed child switches before GLM4 NN packing, Flash prefill
gather, WO-A layout qualification, WQ-B INT8 shortcuts and shared-expert
activation fusion. Existing RMS, GDN and FP8 gates still apply. Install the
matching adapter for its quantization, scaled-MM, MLA, mHC and RoPE gates.
Disabled GLM4 NN, QwQ and Distill-Qwen routes still publish their compile
policies. Requiring a disabled `glm4-bf16-linear-nn`, `qwq-dense-nn-silu`
or `distill-qwen-nn` through `HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES` fails
startup. Omit that requirement to use the ordinary fallback.
V4.1 MXFP4 admission follows the matching Adapter's effective C4 selection.
With the optional C4 provider disabled, a dormant `native` setting does not
block the FP4 reader. Older Adapters without this policy API still require
`HCU_VLLM_SPARSE_INDEXER_IMPL=stock` for FP4 admission.
This is not a blanket ban on custom ops: explicit MoE backends, communication,
required cache layouts and compatibility providers retain their own contracts.
Do not infer K100_AI model support from a CPU policy test.

## DeepSeek-R1-Distill-Qwen-32B

The scoped dense extension retains Core's Qwen2 model, checkpoint/TP loaders
and compiled SwiGLU/RMSNorm. It ports the legacy NN physical weight layout
without modifying the serving command, attention backend or KV
format. Other Qwen2 models keep the official construction path.

For this admitted BF16 checkpoint, `VLLM_USE_NN` defaults on;
`VLLM_USE_NN=0` or `VLLM_HCU_USE_CUSTOM_OPS=0` disables this provider.
Change policy in a new process. The original command does not enable the
legacy HIP SwiGLU override, so no forced vendor activation is carried.
Quantized weights, LoRA and batch-invariant mode are not admitted by this port.
See the [migration and validation boundary](../skills/upgrading-vllm-hcu-upstream-first/references/distill-qwen-v033.md).
Component evidence does not replace complete HumanEval or original-parameter
model qualification.

## Qwen4-35B-A3B

The Adapter loads the Qwen4 MoE compatibility extension at startup. The
released `qwen4_moe` checkpoint uses Core 0.33's Qwen4Exp execution path.
The default tokenizer mode selects Qwen4's native chat encoder for this
checkpoint. Enable the Qwen4 output protocol with `--reasoning-parser qwen4`
and `--enable-auto-tool-choice --tool-call-parser qwen4`.

Validation used the BF16 checkpoint and BF16 KV cache on gfx938 in TP2/EP2
with prefix caching, FULL_AND_PIECEWISE, and MTP3.

## V4.1 indexer cache default

With the paired Adapter's V4.1 default policy, `indexer_kv_dtype=auto` resolves
to `mxfp4` during HCU platform configuration when the deployment meets FP4
admission and the V4.1 Indexer and E2M1 packer extensions are active and
healthy. Deployments outside FP4 admission retain Core's FP8 default. The
effective dtype is set before Core model construction, cache allocation and
configuration hashing. Explicit
`--attention-config '{"indexer_kv_dtype":"fp8"}'` selects FP8, and explicit
`mxfp4` retains the existing FP4 admission. Other model families retain their
Core defaults.

`HCU_VLLM_FP4_INDEXER_IMPL=stock`, disabling the Indexer or packer through the
existing kill switches, a stock packer, or absent paired providers preserves
the existing FP8 resolution of `auto` in a fresh process. Earlier compatible
Adapter versions retain their original auto policy. General-plugin activation
defers an unresolved V4.1 auto configuration until the platform resolves it.
The existing FP4 deployment admission and provider checks still apply.

The LightOp FP4 decode path masks logits beyond each device sequence length
before candidate selection and top-k, including during CUDA Graph replay.

## V4.1 W4A8 masked MoE scheduling hint

The small-batch masked GEMM hint defaults on for eligible DeepEP low-latency
`gfx938` 64-CU W4A8 paths. It uses the local token extent for both masked GEMMs
and clamp/quantization. Workspace capacity and device-side per-expert row
counts retain their roles. Set `HCU_DSV41_W4A8_MOE_EXPECTED_M=0` before startup
to use the capacity hint for all configurations.

## E2M1 packer lowering (default triton, `stock` opts out)

`das_hcu_fp4_packer` rebinds Core's `_fp32x2_to_fp4x2` E2M1 packer at startup.
The audited upstream body emits PTX `cvt.rn.satfinite.e2m1x2.f32` with the
`=r,f,f` constraint, which DTK clang cannot lower (029 `BLOCKED_TOOLCHAIN`).
The replacement is Plugin-owned arithmetic: `min(|x|, 6)` saturation, seven
thresholds, tie-to-even on the magnitude code, and the IEEE sign bit (so `-0`
stays `0x8`). The first argument keeps the low nibble.

Activation requires real HCU `gfx938`, vLLM `0.33.*`, an exact AST match with
the audited definition plus identical aliases in six namespaces, an unhashed
and uncompiled caller set, no foreign compile factor, and no existing runtime
record. The paired Adapter registry defaults `HCU_VLLM_FP4_PACKER_IMPL` to
`triton`, so the candidate is selected unless a deployment opts out. Explicit
`stock` (`HCU_VLLM_FP4_PACKER_IMPL=stock`) or `HCU_DISABLE_OPS=vllm_fp4_packer`
leaves every original object in place; a
policy change needs a fresh process because JIT and Graph caches may already
refer to the published kernel. A failure after publication is commit-fatal and
is never presented as a rollback.

Upstreaming position: the arithmetic body is a workaround for a toolchain gap,
so the intended end state is deleting it once DTK lowers the PTX instruction or
Core ships a lowering it can compile. This module therefore declares no
upstream-format contribution; it carries no cache format, scale recipe or
roofline claim of its own.

Evidence level: **spec-consistent, hardware-unverified**. CPU/mock contracts
only (83 tests): explicit E2M1 code literals, FP32 tie neighbours, saturation
including `2**28`/`FLT_MAX`, NaN/Inf policy, nibble order, the audit gate, and
policy/rollback refusals. The Triton kernel was neither compiled nor executed;
native compilation, kernel hit, Graph replay, accuracy and performance remain
separate gates.

vLLM's native `SiluAndMul` remains the selected implementation. Warmed
compiled A/B measurements on `gfx936` did not justify replacing the upstream
operator, so the plugin neither registers nor ships a `SiluAndMul` override.

No model, topology, FP8-KV, or broad performance support is implied by these
operator-level capabilities.

## HY4 frontend migration

`das_hcu_hy4_frontend` provides bounded native ByteLevel prompt priming with
`VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL=1` (default off). Core keeps its
detokenization and stop handling. Adapter owns admission and process health;
the Plugin does not register a platform/general entry point. Source revisions,
ownership, CPU evidence and the remaining W4A8/PCP/R16 gates are recorded in
[the HY4 migration ledger](../docs/validation/hy4-v033-migration.md).

The separate `das_hcu_hy4_ct_w4a8` capability supplies the distinct
`hcu_hy4_ct_w4a8` configuration through the paired Adapter's CT registration
transaction. It reuses the existing packed W4A8 method and Core loader/runner;
other model types and quantization formats keep their original selection.
Require `HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=hy4-ct-w4a8` for HY4 validation.
This is a source candidate: offline-R16 model binding, native ABI, checkpoint
accuracy and performance remain open in the ledger.

### HY4 EP16 MegaMoE and D576 MLS

The active 0.33 `hcu_vllm_das` path ports the HY4 behavior from
[`99307de`](https://github.com/HYGON-AI/vllm-plugin-das/commit/99307dee875f1572c1aa3f97409d56eaa52fc2ff),
[`d7b61c5`](https://github.com/HYGON-AI/vllm-plugin-das/commit/d7b61c514ddf3be407d6f02fe775b37eea20a745)
and [`646085a`](https://github.com/HYGON-AI/vllm-plugin-das/commit/646085a34c3aadcd81686899bc5c8b0ed3e58ce4).
It uses the existing Adapter registration transaction, Core CT loaders and
owned HY4 constructors. The legacy `vllm_hcu` runtime is not required.

For compressed-tensors W4A8 checkpoints, retain `--quantization hcu_hy4_ct_w4a8`
and select `--moe-backend deep_gemm_mega_moe`. For compressed-tensors channel
FP8 weights with dynamic token FP8 activations, use
`--quantization hcu_hy4_channel_fp8 --moe-backend deep_gemm_mega_moe`.
Both names are published by the paired Adapter's CT config registration seam;
retain the existing `hy4-ct-w4a8` model capability and the VL/DFly capabilities
required by the chosen model. This does not convert checkpoint weight formats.

Admission requires BF16, TP1/PP1/DCP1, EP16, linear placement, separate shared
experts, output routing and SwiGLU clamp 10. Eager PCP16/DP1 HT prefill uses the
existing deployed static R16 map (`hcu_static_eplb`, 272 physical experts), with
Core dynamic EPLB disabled. Channel FP8 also supports PCP1/DP16 LL decode with
256 experts. W4A8 without R16 requires `W4A8_HANG_FIX=1` and 256 experts.
DBO, microbatching, dynamic/elastic EPLB, LoRA and incompatible expert shapes
are rejected before kernel installation.

`W4A8_HANG_FIX=1` requires a DeepGEMM extension exposing
`w4a8_mega_moe_hang_fix` and a symmetric buffer with the matching `begin/launch`
staging protocol. Every rank begins and launches even when it has no tokens.
`HY4_MEGA_FUSE_EPLB=1` optionally combines static R16 mapping and INT8 input
staging for W4A8. Prefill chunk counts are agreed across EP ranks once per
backbone forward; decode launches once without a CPU collective. Buffers are
shared by the EP group and destroyed with it. Packed weights cannot be reloaded
in the same process.

With `VLLM_HCU_USE_CUSTOM_OPS=1`, D576 MLS is enabled by
`VLLM_HCU_HYV4_D576_MLS=1` (default; set `0` to retain the Adapter kernel path).
The owned HY4 attention constructor composes with the Adapter sparse backend
on gfx938. It admits eager, pure long-context prefill with DCP1, TopK2048,
64 padded heads, BF16 resident KV and exact host prefixes of at least 2048
tokens for every real request. The standard VL PCP producer publishes exact
prefixes and actual row occupancy through Core's metadata seam. Missing or
incompatible metadata retains the existing attention path. Padding alone
cannot make a cold request eligible. Native FlashMLA applies the sink once;
the wrapper masks invalid TopK entries and folds the sink into the returned
LSE, including empty rows.

CPU contract tests are `tests/vllm033/test_hy4_megamoe.py` and
`tests/vllm033/test_hy4_d576.py`. Run them with the existing HY4 static-model,
static-runtime, static-scope, prefill-workspace and PCP-producer CPU tests.
Use `HCU_ADAPTER_HOST=none VLLM_PLUGINS=__disabled__ VLLM_TARGET_DEVICE=cpu`
and empty `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`,
with `PYTHONPATH=adapter_extension/src` and the paired Core/Adapter installed.
On 2026-12-03, gfx938 with DeepGEMM `1c322d8` passed eager W4A8 PCP16/R16
startup and two 4096-input/1-output requests (cold and prefix-cache hit).
Logs confirmed hang-fix, fused R16 staging and native D576 MLS execution.
The hang-fix workspace is capped at 2560 rows to preserve KV capacity with
88000 context, a 65536-token scheduler budget and memory utilization 0.70;
larger local batches retain the existing coordinated chunking path.
This is functional smoke coverage. Numerical accuracy, throughput and channel
FP8 GPU coverage remain open. Older DeepGEMM `3413a60` lacks the hang-fix entry.

Standard `hy_v4_vl` checkpoints use the Plugin-owned VL wrapper on unchanged
Core `c440c089`, retaining their original INT4/INT8 recipes. Native checkpoint DFly is selected separately with the
`hy4-dfly` capability and `--speculative-config '{"method":"dfly"}'`.
See [standard HY4 VL and DFly](../docs/hy4_vl_dfly.md) for the DP16 topology and
validation scope.

The owned HY4 CT/static backbone can opt into native iHC launch tuning with
`VLLM_HCU_USE_CUSTOM_OPS=1 HCU_VLLM_HY4_IHC_LAUNCH=1`. It uses the original
Core kernels with stage-1/stage-2 warps 4/4 on gfx938, BF16, hidden size 6144,
HC multiplier 4, MRV2 and compilation mode 0. Other configurations retain the
native launch. MTP is unchanged. This defaults off; unset the child or disable
the master and restart to roll back. Reduction ordering can change slightly;
component tests do not replace checkpoint accuracy or serving measurements.

With the paired Adapter iHC bridge, text-only eager PCP16 can additionally set
`HCU_VLLM_HY4_IHC_VENDOR=1`. Only contiguous BF16 inputs with at least 378 rows
use BoltOps pre/post plus Core RMS; smaller inputs and D retain the Core chain.
Topology is captured on owned backbone instances during construction. Native
decoder bodies, live checkpoint parameters and BF16 rounding boundaries remain.
This option defaults off and requires whole-model accuracy/performance validation.

The owned HY4 Mooncake worker reuses equal block-ID groupings only within one
native builder call. `HCU_DISABLE_OPS=hy4_mooncake_grouping_reuse` restores the
unmodified builder. Transfer regions, byte offsets and descriptor validation
remain native.

#### HY4 VL PCP16 layerwise Mooncake sends

Set `kv_connector_module_path` to `hcu_vllm_das.hy4_pcp_mooncake` for
`MooncakeConnector` on both P and D. Upgrade both plugins before enabling
layerwise writes. On P, use the same settings on the scheduler and all ranks.

```bash
export VLLM_HCU_MOONCAKE_LAYERWISE=1
export VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS=8
export VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER=1  # optional, otherwise PCP0 sends
```

Both switches default off. P's `kv_connector_extra_config` overrides the
layerwise settings via `transfer_mode` (`request` or `layerwise`) and
`layerwise_transfer_interval` (default 8). One PCP rank sends each request.
Start D's pull during prefill to overlap writes. D waits for the full request.
**Generate a fresh transfer ID for every attempt, including retries.**

Use synchronous eager HY4 VL P, TP1/PP1, uniform full-attention blocks,
the built-in bootstrap and no layer split or preemption. D discovers
`hy4-layerwise-grant-v2` automatically. Both peers need matching kernel block
layouts, the same DFly replay setting and individually addressable MLA and
indexer layers. Register backbone layers before shared DFly aliases in Core
order. Independent draft KV is unsupported.

Use the same `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` on both peers. One write
grant covers all chunks and layers of a pull. After cancellation or timeout,
D holds unresolved pages until P confirms writes have stopped. Unconfirmed DMA
fails P's completion poll and can pin D pages indefinitely. Before restarting,
stop traffic and ensure the old transport cannot write to D.

HY4 W4A8 PCP16 prefills can opt into per-token INT8 DeepEP HT transport with
`VLLM_HCU_USE_CUSTOM_OPS=1 HCU_VLLM_HY4_HT_INT8_DISPATCH=1` (default off).
This quantizes source rows before dispatch; Core retains receive metadata,
communication handles and finalize. Inputs below 756 source tokens per rank
keep BF16 transport. Admission requires gfx938, BF16, eager MRV2, synchronous
scheduling, TP1/PP1/DP1/DCP1, HT16, and no DBO, ubatching, LoRA or online EPLB.
The child or master can be disabled before restarting to retain the existing
prepare path. CPU contracts and 16-rank transport/scale equivalence are covered;
whole-model accuracy and serving performance are separate validation gates.

The same HY4 PCP16 HT scope can opt into the legacy LightOp expert output
gather with `HCU_VLLM_HY4_EXPERT_GATHER=1` (default off). Adapter owns the
provider bridge; the owned expert instance retains the native permutation,
GEMMs, activation and finalize. Disabling the child or custom-ops master
restores native gather. No process-wide Core binding is changed.

## Standalone Step5 MTP configuration

`das_hcu_step5_config` declares the `step5-standalone-mtp-config` capability.
Adapter activates it before vLLM constructs model configuration. It registers
only the separate `step5_mtp` model type through Transformers' public
`AutoConfig.register()` API. Ordinary `step5` and `step5_vl` configs, their
validation and the in-checkpoint MTP conversion stay owned by vLLM.

The Plugin class inherits official `Step5Config`, defaults standalone drafts
to one prediction layer and the `Step5MTP` architecture, and preserves explicit
checkpoint values. Both ordinary `hf` and `auto` config formats work with
`trust_remote_code=False`; no custom config-format flag or Core registry patch
is needed. Discovery imports no framework or native provider. A pre-existing
`step5_mtp` owner is refused without overwriting it. Failed publication or
subsequent ownership drift is fatal for that process; health checks do not
repair or silently republish the mapping. Spawned processes register their own
mapping, and a fork must explicitly activate its inherited exact mapping.

To require configuration support at startup, use the Adapter's existing
`HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=step5-standalone-mtp-config` requirement.
This is a **configuration capability**. It does not establish Step5 checkpoint
loading, tokenizer, sparse attention, Graph, drafted/accepted tokens, model
accuracy or performance. See the [configuration validation boundary](
../docs/validation/vllm033-step5-config.md).

## HYV4 Flash configuration metadata

`das_hcu_hyv4_flash_config` provides `hyv4-flash-config`. It registers the two
distinct `hy_v4_flash` and `hy_v4_flash_vl` config types through public
`AutoConfig.register()` during Adapter extension activation. The text config
inherits official Core `HYV4Config`; ordinary HYV4 configs and model registry
entries retain their official owners. Flash-specific IndexPool, SWA, Engram
and vision fields use the existing candidate's validation and serialization.

Both names are checked for foreign ownership before publication. A partial
commit or later ownership drift latches a fatal failure; health checks never
repair the mapping. Discovery imports no framework. Forked children must
activate their inherited mapping, and spawned children discover the installed
entry point. The capability can be required using the existing Adapter
`HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=hyv4-flash-config` setting.

On vLLM 0.33.0, the `das_hcu_hyv4_flash_model` entry point prepares the runtime
when a Flash model configuration is parsed or restored in a worker. It uses
`spawn` when the worker method is unset. To require the capability explicitly
before model selection, set `HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=hyv4-flash-model`.
The model owns the `HYV4FlashForCausalLM`/`HYV4FlashVLForConditionalGeneration` names;
the separate optimized HY4 static-EPLB architecture and its entry points remain
available. Flash quantized/latent parallel admission remains narrower than
that static path and must not be treated as EPLB qualification.

Activation health certifies registry/config/DFly ownership only. Checkpoint,
DFly generation, HiSparse admission, changed-input Graph replay and measured
performance need their own installed-artifact validation. See the
[model integration and runtime gates](../docs/hy4_flash.md). In particular,
HiSparse plus DFly or an unqualified Graph path remains unsupported.

## DSV4.1 HCU decode defaults

On single-node EP8, the W4A8 DSpark target and draft can share a fixed
DeepEP low-latency buffer layout. The 384-expert target and 128-expert draft
keep their own routing and TopK values. EP8 ranks must agree on the token
capacity before either layout can be used. Eager warmup initializes the shared
signaling layout once. Each EP rank confirms that its initial clean was
submitted before either model can skip entry cleans. Older DeepEP builds and
capture without warmup retain the original cleans on unpinned buffers. If
layout selection fails before the initial clean, retry eager setup on all
ranks or rebuild the buffer. A failed initial clean can leave a device barrier
pending on a subset of ranks. Stop the affected workers and rebuild the EP
group and buffer before using them again. Other EP widths are unchanged. No
user setting is required.

Eligible DSpark draft LL receive quantization, INT8 direct GEMM, and Shared
Expert INT8 fusion default on. Set `HCU_DSV41_DRAFT_LL_LIVE_QUANT=0`,
`HCU_DSV41_WQ_B_INT8_DIRECT=0`, or `HCU_DSV41_SHARED_EXPERT_INT8_FUSION=0`
respectively before startup to restore the corresponding fallback. The Adapter
uses LightOp in eligible INT8 and FP8 graph capture by default. Set
`HCU_LIGHTOP_PER_TOKEN_INT8_GRAPH=0` or `HCU_LIGHTOP_PER_TOKEN_FP8_GRAPH=0`
to restore upstream quantization for that capture path.

On the validated gfx938 vLLM 0.33 build (`g7364da`),
`HCU_VLLM_WO_A_TOKEN_MAJOR` defaults to enabled. It applies to eligible
BF16 eager decode batches of 2–32 rows. The owned MXFP4 attention path
also enables `VLLM_HCU_DSV41_INT8_WQ_B` by default, subject to the existing
FULL capture, quantization and tensor layout checks. Set either variable to
`0` before starting the server to disable its optimization.

## DSV4.1 Channel-FP8 configuration routing

The independent `das_hcu_dsv41` Adapter extension advertises only
`dsv41-channel-fp8-routing` and registers the distinct public quantization name
`hcu_dsv41_channel_fp8`. It does not replace the official `fp8`,
`deepseek_v4_fp8`, or `compressed-tensors` entries or their methods, and does
not depend on the RMS/Flash extensions or vendor optimizations for discovery.

Automatic selection requires the HCU platform, a V4.1 model configuration,
`quant_method=fp8` (or `deepseek_v4_fp8`), `is_per_channel=true`, no weight block
size, dynamic activations, and a compatible user quantization choice. Other
models and schemes preserve their official selection. The configuration reuses
the official V4.1 FP8 policy, checks native exclusions before delegating to the
official CT channel-weight/token-activation scheme, and leaves BF16 `wo_a`
unquantized. At normal serialized startup, an existing foreign owner of the
new name is rejected; partial registration failure refuses further activation
in that process. The Core registry has no atomic reservation API: this extension
does not guarantee inter-owner atomicity against concurrent external writes or
roll back arbitrary Core registrations. Its health check detects a later lost
owner without repairing it.

This increment is configuration/routing infrastructure. It does **not** certify
checkpoint or target/draft scale loading, HCU kernel support, model inference,
W4A8, PCP, DSpark, Graph, accuracy or performance. Those are separate migration
gates. Requiring `dsv41-channel-fp8-routing` at startup proves activation only,
not those execution properties. See the [routing contract and evidence](../docs/validation/dsv41-channel-fp8-routing.md).

For the selected Channel-FP8 W8A8 Linear scheme, a Plugin-owned CT LinearMethod
returns correctly shaped empty outputs before local quantization/GEMM. It
retains CT weight creation/finalization and native nonempty execution, registers
through the public weight-loader-v2 API, and leaves the surrounding Linear
forward and collectives intact. Native `QuantizedActivation` is reused.
The pinned v0.33 V41 target already resolves direct/inverse scale spellings;
small CPU source replay verifies ordinary and fused projection loading without
adding parameter aliases or changing that loader. Hardware admission,
quantization and GEMM are doubled in that replay. DSpark draft scale aliases,
actual checkpoint loading, distributed execution and GPU correctness remain
unverified. See [target loading and empty-row validation](../docs/validation/dsv41-channel-fp8-loading.md).

## PCP Channel-FP8 providers

`das_hcu_v41_pcp` remains the sole owner of the V4.1 target model registration;
`das_hcu_dsv41` independently owns Channel-FP8 quantization admission. With the
companion Adapter, eager DeepSeek V4.1 Flash on the V2 runner selects native PCP
by default for PCP4/EP4 and PCP8/EP8 with TP, DP, PP, and DCP all set to 1.
`VLLM_HCU_DSV41_PCP_ATTENTION` and `HCU_VLLM_PCP_IMPL` remain explicit overrides.
The enabled PCP owner also advertises the `dsv41-pcp-megamoe` capability from
#399; requiring that capability does not enable PCP by itself.

PCP attention and FP8 reference scoring stay adapter-owned. Native mHC class
names retain the adapter's public OOT dispatch, including its provider/shape
fallbacks; the PCP model does not install another local mHC implementation.
The additional `dsv41.pcp_attention` and `models.dsv41_pcp` import paths are
compatibility aliases to these same classes, not independent implementations.

For Channel-FP8 TP1/DP1/PCP8/EP8 with DeepEP HT, explicit `deep_gemm` selects
the scoped PCP DeepGEMM method; explicit `deep_gemm_mega_moe` selects MegaMoE.
Vendor target-shape, eager, no-replay and other provider admission checks remain
mandatory. Existing decode HT/LL and DSpark AG-RS methods remain selected for
their original configurations. CT W4A8 uses its independent quantization route.

`VLLM_HCU_DSV41_PCP_PROFILE_WORKER=1` (default) selects rank-local memory
profiling only for that resolved Channel-FP8 PCP8 topology and only when Core's
worker choice was automatic. Engram staging and vendor buffers share the same
local token bound. Disabling automatic selection or using a different explicit
worker retains global capacity. Explicitly naming this PCP worker still applies
its topology/quantization predicate to both profiling and capacity reservation;
configurations outside that predicate retain global capacity. Changing the
policy after PCP publication requires a fresh process. The scheduler's global
budget is not reduced.

CPU contracts cover registration, dispatch, local capacity, empty ranks and
loader preservation. They do not certify multi-rank execution, vendor kernel
availability, model accuracy or performance. PCP8 hardware acceptance remains
required after merging these providers.

## Optional PCP inverse RoPE

Select the HCU provider in an `HCU_CONFIG` file with the PCP model owner enabled.

```yaml
version: 1
ops:
  vllm_pcp: native
  vllm_inverse_rope: hcu
```

Inverse RoPE defaults to `stock`. `HCU_DISABLE_OPS=vllm_inverse_rope` selects
Core inverse RoPE in a fresh process. The choice enters the PCP compile factor.
Source or policy drift after publication requires a process restart.

The provider applies `hcu_vllm_das::deepseek_v4_inv_rope` to the unrotated
64-dimension BF16 output tail on gfx938. PyTorch builds the packaged HIP sources
in its user build cache before model construction. Explicit HCU selection
requires HIP PyTorch, matching hipcc and a C++ build toolchain. A missing selected
provider fails during preparation. Ineligible tensor shapes use Core inverse RoPE.
Prefill retains Core's compressed KV and SWA gather and dequantization.

## DeepSeek V4.1 static EPLB candidate

The owned PCP model accepts `additional_config.hcu_static_eplb` for a fixed
version-2 expert map or offline calibration. The FP4 constructor composes
static placement with the existing PCP attention, Engram and decoder SWA
replay gate. The scoped DeepGEMM/DeepEP HT method admits the configured
physical expert count. Global runtime EPLB remains disabled.
Configuration, migration ownership and validation scope are recorded in
[static EPLB](../docs/validation/v41-static-eplb.md).

### DeepSeek V4.1 W4A8 sender INT8

For eager PCP4/EP4 or PCP8/EP8 with ordinary DeepGEMM and single-node DeepEP
high throughput, add both boolean keys to the existing `--additional-config`
JSON:

```json
{"hcu_dsv41_w4a8_ht_fixed_capacity": true, "hcu_dsv41_w4a8_ht_sender_int8": true}
```

With sender INT8 enabled, fixed-capacity steps quantize on the sender and send
INT8 activations and FP32 per-token scales. Scatter checks the received route IDs
before reading the payload. The sender option defaults to false. Small batches
and the private dSpark draft continue to use their existing dispatch policies.

## Compatibility

- vLLM release line: `>=0.33.0,<0.34.0`; prerelease, postrelease,
  development, patch, and local version suffixes are accepted when the
  required operator APIs and LightOp capabilities are present. FLASH_ATTN uses
  the official public backend registry and AttentionImpl contract.
- Adapter host distribution: `hcu-adapter` (no version bound — the adapter's
  second version digit encodes the release line, so a numeric floor would
  exclude another valid line; the image/Dockerfile pins the exact line
  version first), extension API v1 with process health checks from
  `hcu_adapter.extensions`.
- Runtime: a prepared HCU PyTorch/DTK/LightOp/AITER stack. LightOp and AITER
  are intentionally not fetched by pip because production deployments must
  use ABI-matched local builds.
- The plugin does not own `vllm.platform_plugins` or `vllm.general_plugins`.

The repository-root legacy build is disabled on this branch. Build only
this directory for vLLM 0.33:

```bash
python3 -m pip wheel --no-deps --wheel-dir ./dist ./adapter_extension
```

## Production installation

Start with a fresh virtual environment or image containing the matching HCU
PyTorch, DTK, LightOp, and AITER builds. Install audited local wheels without
dependency resolution, in this order:

```bash
python3 -m pip install --no-deps /wheels/vllm-0.33.0+*.whl
python3 -m pip install --no-deps /wheels/sgl_kernel-*.whl /wheels/hcu_adapter-*.whl
python3 -m pip install --no-deps /wheels/hcu_vllm_das_plugin-*.whl
```

Current Adapter releases split the pure `sgl-kernel` package from the
`hcu-adapter` startup/bridge package. Install both audited wheels; the Adapter
metadata owns their kernel version pairing. When migrating an existing legacy
combined `sgl-kernel` installation, uninstall that old wheel before installing
the pair, as required by Adapter upstream, or use a fresh environment. Do not
install the host over a legacy combined RECORD: both can claim `hcu_adapter/`
and a later uninstall can remove the other distribution's files. The verifier
also accepts an existing genuine legacy combined owner for ABI-compatible
manual validation, but rejects duplicate host owners and pure-kernel-only
installs. No framework or model implementation is moved into this plugin.

If the shell exports `PYTHONPATH`, clear it or invoke Python with `-E` during
verification so an older system vLLM cannot precede the environment's wheel:

```bash
VLLM_PLUGINS=hcu_adapter python3 -E adapter_extension/tools/verify_installed.py
```

The verifier fails closed unless all three distributions have non-empty wheel
records, their imported modules are owned by those records, the adapter is the
sole expected vLLM entry-point owner, the RMS extension is active, and
vLLM's public OOT registry selects `hcu_vllm_das.rms_norm.HcuRMSNorm`.
Schema4 additionally verifies that the seven official INT8 oracle symbols
remain identical across activation, the module is owned by the Core wheel,
and explicit Triton selection resolves to an official expert.

## Shared channel-FP8 AITER MoE interface

`hcu_vllm_das.moe.aiter_fp8` exposes `Problem`, `get_config`,
`prepare_weights`, and `run`. Callers supply actual expert/input/output shapes,
top-k, compute dtype and activation parameters. `get_config` calls the installed
public `aiter.moe.get_aiter_moe_config` first, including the `use_shuffle` preference and the
requested solution type. It records `vendor_query` or `qualified_profile` rather
than treating a missing tuning row as a hit. An optional `QualifiedProfile`
must match the exact static problem, dtype, architecture, layout and token bound
and identify its independent native evidence. The common interface contains no
HY4 shapes, router scaling or expert-count constants.

```python
from hcu_vllm_das.moe import aiter_fp8

problem = aiter_fp8.Problem(M, E, N1, N2, K, topk, x.dtype,
    activation="silu", gated=True, gemm1_limit=limit,
    architecture=actual_architecture)
selected = aiter_fp8.get_config(problem, use_shuffle=True,
    profiles=consumer_qualified_profiles, solution_type="asm")
# Once, after loading and before capture. Keep only the prepared parameters.
prepared = aiter_fp8.prepare_weights(w1, w2, s1, s2, selected)
y = aiter_fp8.run(x, topk_weights, topk_ids, prepared, selected,
    routed_scaling_factor=1.0)
```

Returned `need_shuffle` / `need_shuffle_scale` flags determine preparation. Packing uses public `aiter_moe_shfl_weight` and, only if required by the returned
config, its scale counterpart. Prepared weights retain a layout signature and
own no duplicate canonical buffers. Later token-count configs must be layout
compatible; different packed stage IDs refuse instead of repacking during
capture. Config mutation and replaced/modified prepared buffers refuse. Treat
inference weights as immutable: they may have no Torch version counter. A reload
needs canonical buffers, a new prepared owner and recaptured graphs. This API
does not qualify every model, geometry, dtype or activation supported by AITER;
each consumer retains native and full-model gates.

HYV4 Flash opts in through `--moe-backend aiter` for serialized channel-FP8
routed experts. Dense/DFly and auto/triton retain their official Core owners.
`--hf-overrides '{"flash_aiter_moe_use_shuffle": false}'` selects the raw control;
the explicit AITER route otherwise prepares shuffled weights. The layout policy
is frozen at construction; the resolved HF flag participates in Core ModelConfig hash factors. Current admitted
expert geometries are genuine gfx938 ordinary TP4/TP8, E512/K1536/N384 or192,
BF16 input, top16 and clamp10. The qualified ASM11007+21000/BM32 profile is used
only after a vendor lookup miss; no global architecture or FP8 oracle is changed.
Core keeps CT loading, routing, prepare/finalize and TP reduction. Its router
already applies3.998, so the vendor receives factor1.0. Startup logs distinguish
the selected backend, config provenance and raw/shuffled layout. Component
qualification is not full-model accuracy or performance acceptance.

## AITER INT8 backend

MiniMax M2.5 Channel-INT8 on gfx936 with linear EP8 can retain the v0.28
complete BoltOps fallback on a vendor configuration miss. This scoped candidate
keeps Core loading/routing and does not change the public AITER or
attention backend, KV precision, prefix caching or Graph configuration. Other
models/topologies keep the existing Core fallback. See the
[migration scope and validation boundaries](../skills/upgrading-vllm-hcu-upstream-first/references/minimax-m25-boltops.md).
With `VLLM_HCU_USE_CUSTOM_OPS=0`, registration skips BoltOps discovery even
if `minimax_int8_boltops_fallback` is true. Explicit AITER and ASM hits are
unchanged; misses use Core Triton. The FP32 reduction option is independent.
Otherwise on gfx936, register INT8 before importing BoltOps or any of its submodules.
Previously imported code can differ from the files used for the compile key.
If BoltOps is already imported, unreadable or unstable at registration, the
shared AITER INT8 backend stays available. Selecting the unavailable fallback
then fails during expert construction. Check the package and import order,
then restart the workers in fresh processes, or use
`--hf-overrides '{"minimax_int8_boltops_fallback":false}'`.
When available and allowed, the shared compile key includes the frozen BoltOps digest. Only workers using
the fallback revalidate its files at first use and during compile checks.
Install BoltOps with Python sources. A standalone executable `.pyc` without
its source makes the optional fallback unavailable. At first use and during
compile checks the worker verifies the interpreter's cache against the
sources, including package initializers and helpers. A matching cache keeps
the same key. While a fallback is live, an import guard loads deferred
`boltops.*` Python modules directly from the verified source bytes. There
is no package scan per token. If stale bytecode is reported, rebuild the
BoltOps cache from the installed sources and restart the workers.
A later BoltOps file error leaves the shared AITER health state intact.
Decorated BoltOps dispatchers must have exactly one default overload. The
fallback checks its actual Torch schema and refuses a changed dispatcher
or additional overloads before calling the vendor wrapper.

The historical complete candidate scores 150/164 HumanEval versus the fresh v0.28 baseline's
152/164; accuracy parity is not accepted. A post-generation exact prefix-repeat
comparison also fails. Keep this candidate unqualified for release.
MiniMax uses the original BF16 TP reductions by default. For cold/warm prefix
consistency, select `--moe-backend aiter` and opt in with
`--hf-overrides '{"minimax_int8_fp32_reduce":true}'`. This promotes only qualified
attention/MoE reductions to FP32, independently of the BoltOps fallback, retaining
BF16 outputs. Switching to `auto` or `triton` restores Core's BF16 reductions even
if the override is still set. On gfx936, if another extension
owns either `RowParallelLinear` or `MoERunner`, both MiniMax overrides are skipped
and AITER INT8 remains available. Requesting FP32 on a qualified MiniMax AITER
deployment then fails at expert construction and names the conflicting layer.
gfx938 keeps Core's original row and MoE classes so V4.1 shared-expert and
WO-B fusion remain eligible. It does not disable prefix caching,
Graph or E5M2 KV. With FP32 enabled, the December 14 run passed the prefix,
concurrency and context checks but scored 148/164 (90.2439%) on HumanEval,
below the previous 150/164 and baseline 152/164. This is not release acceptance;
see the migration record for separate historical and post-repair evidence.

MiniMax M2.5 Channel INT8 TP8 historical (identity-unbound) HumanEval observation and Triton
fallback boundaries: [validation record](../docs/validation/vllm033-minimax-m25-int8-tp8.md).

Select `--moe-backend aiter`. On compatible gfx936 and gfx938 hosts the
independent extension registers automatically; neither
`HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES` nor
`HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS` is required to enable it.
The existing `hcu-aiter-int8-moe` capability can still be required as an optional
deployment assertion that registration succeeds before model construction.
Registration requires the associated Core public
`register_int8_moe_backend` API; stock v0.33 without that API refuses activation.
The retired `int8_oracle.install()` remains unavailable and no oracle functions,
already-imported aliases, CT classes or builtin enum members are replaced.
Builtin auto/triton behavior stays unchanged.
An unavailable optional provider is reported before registration without
blocking unrelated backends; failed preparation cannot be retried in that
process. An explicit deployment requirement remains strict. Any failure once
public registration is attempted is still process-fatal, without rollback.

The architecture candidate admits exact gfx936 and gfx938 identities, with
raw symmetric per-channel INT8 expert weights,
dynamic per-token INT8 activations, BF16/FP16 inputs, gated SiLU and ordinary TP.
The gfx938 component/model gates are separate from the existing gfx936 results.
Static TP-only EP2 is admitted on homogeneous gfx936 or gfx938 worker groups,
with BF16 inputs, global256/local128 experts, hidden2048/intermediate512/top8.
Architecture-specific validation remains separate; the gfx936 records below
do not certify gfx938.
On gfx936, the public factory/CT loader/runner component has passed a controlled two-rank
fixture, including shared output, reload and changed-input Graph replay. The real
Qwen3.5 INT8 checkpoint also completes original HumanEval32 with both AITER and
official Triton scoring raw30/normalized32 under default Graph. See the
[component record](../docs/validation/vllm033-int8-ep2-component.md) and
[full-checkpoint evidence and limits](../docs/validation/vllm033-int8-ep2-he32.md).
DP/PCP/sequence parallelism, EPLB, elastic topology, unsupported EP geometries,
bias, LoRA, padded layouts, router-weight-on-input and non-neutral activation
parameters refuse explicitly. `passthrough` refuses because this expert delegates
cross-rank reduction to the official runner; it does not reduce internally.

Canonical expert maps retain actual local-index permutations. An actual local
vendor profile takes priority. After a local E128 lookup miss, the EP candidate
can reuse only the stage-qualified raw E256 profiles for M1/2/3/4/8/16/17/32/64/
128/256/512/1024, with the exact first-stage ID, second-stage ID and sorting
block size checked together. Compatibility selection is recorded explicitly.
Unknown profiles/token counts
use complete official Triton fallback before native launch. This is not an E128
CSV tuning or a broad native/performance claim.
The additional shapes are a new isolated candidate: their public two-rank
runner/reload, model and performance gates remain pending. The component and
model records below belong to the earlier M1/17/128 policy at runtime7e088e9b.
See the [native profile evidence and remaining gates](../docs/validation/vllm033-int8-ep2-native-batches.md).
Core retains CT scheme selection, parameter metadata, weight loading, generic
quant config, prepare/finalize and reductions. Preprocessed weights retain the
official method's default refusal.

Plugin composes native ASM GEMMs with Core quantization/activation semantics.
A shape/config miss outside the scoped MiniMax BoltOps route uses the official
whole-call Triton fallback, including its
own quantization and scratch allocation. Native launch failures propagate.
The extension publishes a content fingerprint for normal/AOT compile factors,
binding its source, loaded native modules, ASM objects and channel config before
model construction; later file drift refuses cache reuse. The vendor's resolved
plan architecture must match the detected HCU before native acquisition. The
published architecture, provider getter and module identity remain bound to
process health and the compile factor; later provider drift refuses selection.
Activation must precede
any vendor ASM configuration consumer in the process; an already imported vendor
ASM module (including one inherited by fork) refuses and requires a fresh spawned
process. This avoids binding stale vendor plan caches to new config bytes.
Activation occurs exclusively at Adapter startup before model consumers. No exact wheel string
is required for compatible builds.

Public-path validation on gfx936 covers ten installed CT factory/expert/full
forward cases and thirty changed-input Graph replays against official Triton.
Single-card Qwen3.5-35B-A3B-Channel-INT8-w8a8, TP1/MTP0, BF16 activations and
TRITON_ATTN passes original HumanEval tasks0–31: AITER raw32/32, Triton raw31/32;
both normalize to32/32 (Triton task24 contains a code fence). The actual forty
CT INT8 experts and default FULL_AND_PIECEWISE Graph dispatch were verified.
ASM config selections and native code-object loads corroborate execution;
these are not an all-kernel trace. Both arms release the GPU but retain a worker
grace-period SIGTERM warning, so clean lifecycle remains unaccepted.

The EP2 model pair retains internal worker-grace SIGTERM and EngineCore forced
termination logs despite API exit0 and released resources. Clean lifecycle,
warmed EP2 performance, full-model checkpoint reload and remote device CI remain
pending. Earlier TP1 warmed-serving evidence belongs to its older frozen Core
combination. Core public registry: [MR83](https://developer.sourcefind.cn/codes/OpenDAS/vllm/-/merge_requests/83).
Historical private integration results do not certify this public path. The
general RMS installation verifier checks official INT8 symbol ownership but
does not validate this capability.

## Experimental SlimQuant checkpoint format

The extension registers the distinct `slimquant_w4a8` format through the
public quantization registry at HCU runtime startup. Core selects it from the
checkpoint's quantization metadata without a required-capabilities variable.
Explicit MiniMax and Kimi SlimQuant extensions retain ownership when selected.
Only a declared, selected quantized n-gram table requires Core's public
per-row PLE method. Format detection does not change the MoE execution backend.

Packed expert bytes decode high nibble first to signed INT4 values. The decoded
INT8 weights and expert scales converted from the serialized high-nibble units
(times16) enter the official CT expert loader,
backend selection and kernels. Dense INT8 layers also use official CT methods.
Declared n-gram tables use the public per-row INT8 PLE method with FP32 scales.
This consumes more weight memory than a packed native W4A8 kernel. It neither
registers AITER as an official INT8 backend nor replaces `compressed-tensors`.
When `mixed_precision` is absent, the parser preserves the historical format:
applicable Linear layers use per-channel INT8, routed experts use packed INT4,
and `ignore` patterns remain authoritative. Ordinary embedding/lm-head and
model-owned router construction keep their official unquantized behavior.
An explicit `mixed_precision` map requires the packed-expert declaration.
Dense INT8 and n-gram INT8 groups are optional; omitting either retains its
unquantized weights. Every present group needs a complete module list and
matching format. A malformed declaration never falls back to historical
defaults. The legacy format does not infer quantized PLE tables. Verify loader
numerics, changed-input Graph and model accuracy
for the selected Core/provider/checkpoint combination before deployment.

## Qwen4Exp sparse attention with FP8 KV

For Qwen4Exp QSA, the HCU provider accepts explicit `fp8_e4m3` on
gfx938 and `fp8_e5m2` on gfx936. The E4M3 path uses the native vLLM cache
writer and the installed FlashAttention paged FP8 reader with E4M3
descaling. The selector and the side caches retain BF16. The E4M3 route
requires the same vendor sparse reader and selector ABI as the E5M2 route.

## HCU FlashAttention varlen backend

The supported path is BF16/FP16 dense MHA/GQA with head size 64, 128, 192, or
256, LBHNC (HND) or LBNHC (NHD) cache layout, and 64-token pages. The public
vendor ABI is
`flash_attn.flash_attn_varlen_func`; no classic, custom, or alternate public
attention entry point is registered.

Run with Graph enabled (the vLLM default):

```bash
vllm serve /model/Qwen2-0.5B-Instruct \
  --attention-backend FLASH_ATTN \
  --block-size 64
```

The Plugin keeps LBHNC first in its preference list to preserve the existing
default. Select either layout through vLLM's native setting when a deployment
needs an explicit layout:

```bash
# LBHNC storage, vendor layout="bhsd"
VLLM_KV_CACHE_LAYOUT=HND vllm serve /model/Qwen2-0.5B-Instruct \
  --attention-backend FLASH_ATTN --block-size 64

# LBNHC storage, vendor layout="bshd"
VLLM_KV_CACHE_LAYOUT=NHD vllm serve /model/Qwen2-0.5B-Instruct \
  --attention-backend FLASH_ATTN --block-size 64
```

The Plugin reads vLLM's resolved cache layout rather than inferring it from
tensor geometry. It reinterprets each allocated page as dense
`[K/V, H, N, D]` or `[K/V, N, H, D]` storage. This is required because the
vendor kernel does not consume vLLM's non-dense views produced by splitting
`[..., 2D]`. The official stride-aware HIP cache writer always receives its
NHD contract through a zero-copy alias. The Plugin does not copy the full KV
cache on decode. The vendor's regular prefill path may gather paged KV
internally; rectangular short prefill uses that path by passing a conservative
`max_seqlen_q` upper bound, avoiding the vendor wrapper's incompatible MTP tile
selection.

Single-token decode also accommodates vendor PA implementations that require
all tensors to be contiguous. For interleaved dense K/V pages, read-only views
include the intervening half-pages and the Plugin multiplies the device block
indices by the page-stride ratio. K/V addresses, native writer views and Core
page ownership stay intact; the allocated cache is never copied. Query, output
and small metadata buffers are made contiguous as needed, preserving the
caller's output alias. Subpage padding that cannot be expressed by integer
page indices uses the bounded native gather/ordinary-varlen composition over
active contexts instead. That exceptional path has context-sized scratch and
copy costs; it is not a native paged-decode performance claim. D256/KV4 E4M3
also uses this bounded composition because the tested native PA exceeds the
existing non-unit-scale numerical gate; D256/KV1 retains native PA.

Set `VLLM_HCU_FLASH_ATTN_SPLIT_PD=1` to split mixed D256 decoder batches
into a leading single-token decode call and a paged prefill call. Both use
the same KV cache, including shared layers. This opt-in requires BF16/FP16
queries and matching KV, 64-token kernel pages, and no speculative decoding,
ALiBi or soft cap. It keeps mixed batches out of full graph replay and
leaves uniform decode eligible for the original graph path. The default is
off. Set it to `0` and restart to roll back. The effective policy respects
`VLLM_HCU_USE_CUSTOM_OPS=0` and participates in normal and AOT cache keys.

An additional prefill composition is available as an explicit candidate:
`VLLM_HCU_FLASH_PREFILL_GATHER=1`. It reuses vLLM's existing C++
`cp_gather_cache` per head, then the public contiguous vendor varlen call.
It applies to BF16/FP16 paged queries with more than one query token and
static batch-times-maximum-context capacity at most 262144 tokens. It retains
device cumulative lengths, actual HND/NHD strides and caller output ownership.
Single-token decode, FP8 KV and larger capacities use their existing paths.
No new gather kernel or Core/Adapter source change is introduced.

The default is OFF; unset the variable or set it to `0` and restart to roll
back. This Flash-specific switch is independent of the RMSNorm switches.
Its effective boolean is registered through vLLM's official environment
compile factors before backend publication, covering ordinary and AOT caches.
Conflicting factor ownership is rejected. Scoped component, installed-device
and full Qwen3.5-4B quality/performance results are recorded in
[the bounded-prefill validation](../docs/validation/vllm033-bounded-prefill.md).
Other model, topology and architecture gates remain separate.

FA4-only `dynamic_causal`, `mask_mod`, and `aux_tensors` are accepted only
when inactive (`None`). An active feature fails closed instead of silently
changing its mask. The bounded-prefill path does not implement FP8 KV or DCP;
FP8 retains the existing path. Hybrid-cache validation is limited to the
recorded models and recipes. Layouts other than LBHNC and LBNHC are not claimed.

## RMSNorm eligibility

Provider admission checks the actual four-positional-argument call ABI before
compile-factor or operator publication. It accepts normal Python signatures and,
only for uninspectable native builtins, a compatible concrete declaration from
generated binding documentation, including overloads and optional additions.
Declarations are parsed without evaluating annotations or defaults. Missing or
incompatible documentation, uninspectable Python callables, and asynchronous or
generator providers are rejected. Explicit RMS opt-in, a required `das-hcu` extension, or a required
`lightop-rms-norm` capability performs these checks before registration.
With RMS disabled and no explicit requirement, registration retains the official
fallback and compile factor without importing LightOp. If later enabled, the
first eligible eager custom-op call resolves and validates the provider once
per process; ABI/import failures are latched rather than silently falling back.
The read-only extension health checker reports prior provider failures without
loading or repairing a provider. Direct custom-op calls also require admission.
See [optional-provider loading](../docs/validation/vllm033-rms-lazy-provider.md).
Admission neither invokes a provider nor proves kernel, Graph or model correctness.

Compiled calls delegate to Core's complete RMSNorm IR, including its compiler
precision policy and fusion across consecutive residual additions. The optional
LightOp provider is retained for eligible eager execution; this capability does
not promise a vendor normalization kernel in compiled serving. Direct ordinary
and mutating-fused custom-op ABIs remain available and independently tested.

The eager LightOp RMSNorm path is selected only when all of the following hold:

- the master and RMSNorm-specific switches are enabled;
- vLLM batch-invariant mode is disabled;
- the operation uses a real weight and no variance-size override;
- the input dtype is BF16 or FP16;
- input width equals the layer hidden size and is at least 64;
- input, weight, and optional residual are contiguous;
- input, weight, and optional residual use the same dtype; and
- an optional residual has the same shape as the input.

All other cases use vLLM's native RMSNorm implementation. `GemmaRMSNorm`,
`RMSNormGated`, quantized fusion, model patches, and performance claims are out
of scope for this release.

The optional eager ordinary and fused RMSNorm paths retain eager native IR's rounding
order: normalize in FP32, cast to the input/weight dtype, then multiply by the
weight. LightOp computes the unweighted normalization and PyTorch applies the
weight after that cast. The residual still stores the rounded FP32 sum. This
uses an extra dtype-preserving multiply; measure its serving cost independently
of accuracy. A final-cast-only FP32 formula is insufficient as a regression
oracle, especially before INT8 activation quantization.
See the scoped [rounding validation](../docs/validation/vllm033-rms-rounding.md)
for the regression, model results, and component cost.

## Opt in and rollback

The optimized path defaults to OFF. Enable it explicitly; the master switch
remains the highest-priority rollback and returns RMSNorm to vLLM's complete
implementation without uninstalling the plugin:

```bash
# Explicitly enable the retained RMSNorm candidate.
export VLLM_HCU_USE_CUSTOM_OPS=1
export VLLM_HCU_USE_CUSTOM_RMS_NORM=1

# Roll back the optional RMSNorm custom operators.
export VLLM_HCU_USE_CUSTOM_OPS=0

# Or roll back only the LightOp RMSNorm path.
export VLLM_HCU_USE_CUSTOM_RMS_NORM=0

# Roll back FlashAttention without changing the Plugin installation.
vllm serve /model/Qwen2-0.5B-Instruct --attention-backend TRITON_ATTN
```

Device acceptance for v0.33 is tracked separately in the
[current validation record](../docs/validation/vllm033-upgrade.md).
Historical gfx936 results do not certify this release or another architecture.
Keep RMSNorm disabled until the intended stack has a live-device validation
record:

```bash
export VLLM_HCU_USE_CUSTOM_RMS_NORM=0
```

For complete removal, uninstall `hcu-vllm-das-plugin`; the adapter and vLLM
remain installed and retain platform ownership.

## Optional HY4 LL tuning

```bash
export VLLM_HCU_USE_CUSTOM_OPS=1
export HCU_VLLM_HY4_LL_TUNING=1
```

This defaults to off and requires Adapter's
`hcu_adapter.features.ct_w4a8.masked_activation` provider. It is restricted to
text HY4 W4A8 on gfx938: BF16, DP16/EP16, TP/PP/PCP/DCP1, DeepEP LL,
H6144/I2048, 256 experts with top-k8, a 32-token per-rank capacity, positive
SwiGLU clamp, and FULL Graph with compilation mode 0. Other configurations
retain the original experts and providers.

The two masked GEMMs reuse Core's CPU DP estimate with a 128-token scheduling
floor; missing DP metadata retains the full-capacity hint. Device counts and
capacity remain unchanged. The Adapter uses 64 persistent slots per expert and
the v0.25 FP32 SwiGLU/INT8 quantization math. This differs from the current
LightOp vendor path's rounding and requires model accuracy validation.
Component timings do not establish serving throughput or TTFT improvements.

Restart with `HCU_VLLM_HY4_LL_TUNING=0` to disable this policy, or
`VLLM_HCU_USE_CUSTOM_OPS=0` for the master rollback. P-side HT/static EPLB is
unaffected.

## Optional HY4 fused routing

```bash
export VLLM_HCU_USE_CUSTOM_OPS=1
export HCU_VLLM_HY4_FUSED_ROUTING=1
```

This defaults to off. The owned HY4 backbone and MTP routers reuse Core's
`fused_topk_bias` for sigmoid routing with one expert group, renormalization,
256 experts and top-k8. The original `GroupedTopKRouter` class, routing method,
parameters, callbacks and `select_experts` remain unchanged.

Admission requires text HY4 BF16 H6144 on gfx938, MRV2, compilation mode 0,
DP16/EP16 with TP/PP/PCP/DCP1 and DeepEP LL. LoRA, online EPLB, elastic EP,
DBO, multiple ubatches, batch-invariant mode and AITER MoE retain native routing.
Unsupported tensor metadata also retains native routing. P-side HT/static EPLB
is unaffected.

Core consumes the device padding mask: padded expert IDs become -1 while
their normalized/scaled weights remain unchanged. Single-device operator and
changing-input Graph checks passed; actual 16-rank LL dispatch, experts,
combine and whole-model validation remain outstanding. Component speedups
are not serving throughput or TTFT measurements.

Restart with `HCU_VLLM_HY4_FUSED_ROUTING=0` to disable this policy, or
`VLLM_HCU_USE_CUSTOM_OPS=0` for the master rollback. Changing a captured policy
requires restarting the service.

## HY4 FP8 CP gather

`VLLM_HCU_ENABLE_TRITON_CP_GATHER=1`, together with
`VLLM_HCU_USE_CUSTOM_OPS=1`, enables the opt-in gfx938 Triton gather for HY4
non-deduplicated `fp8_ds_mla` prefill. It gathers packed FP8 rows, dequantizes
NoPE, and copies RoPE bits into Core's existing BF16 workspace using the v0.33
five-argument gather ABI. The persistent KV cache remains FP8.

The default is disabled. Unsupported layouts, devices, or metadata types retain
the native operator. Coalesced PCP workspace plans, decode kernels, BF16 KV and
NVFP4 gathers retain their existing paths. No Core operator global is replaced.
This switch is independent of `VLLM_HCU_HYV4_D576_MLS`.

Single-GPU accuracy tests live in
`tests/vllm033/gfx938/test_hy4_cp_gather_hcu.py` and are selected by the gfx938 CI
tier. The explicit two-GPU device/stream regressions live in
`tests/vllm033/multigpu/test_hy4_cp_gather_multigpu.py`; run them on at least two gfx938
devices.

## Adapter directory layouts

Adapter's root-module and `infra`/`features` layouts use the same Plugin entry
points. Plugin imports resolve the actual Adapter owner through `adapter_api`;
module identity and shared state remain owned by Adapter. A missing `infra`
namespace selects the legacy layout. Missing owners or dependencies in the new
layout are errors and never retry legacy providers. See the
[layout compatibility validation](../docs/validation/vllm033-adapter-layout.md).

## Historical v0.32 evidence

The [`SiluAndMul`](../docs/validation/v032-adapter-extension-silu.md) and
[`RMSNorm`](../docs/validation/v032-adapter-extension-rmsnorm.md) records are
historical candidate evidence. The v0.32 three-way identities, upstream
takeover decision, and base final-wheel gates were recorded in the
[`vLLM 0.32 upstream-first validation`](../docs/validation/vllm032-upstream-first-operator-ab.md).
The explicit AITER W8A8 route, public vendor-kernel evidence, Graph replay,
model smoke, and isolated HumanEval64 result are recorded in the
[`vLLM 0.32 AITER INT8 MoE validation`](../docs/validation/vllm032-aiter-int8-moe.md).

## Qwen3.5/3.6 GDN & Norm switches

- `VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM` (default `1`): route eligible BF16/FP16 `GemmaRMSNorm` through LightOp.
- `VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D` (default `1`): route eligible GDN prefill `causal_conv1d_fn` through HCU vendor kernel.
- `VLLM_HCU_GDN_PREFILL_BACKEND` (default `hcu-aiter`, fallback `hcu-boltops` -> `triton`): HCU GDN prefill FLA backend selection.
- `VLLM_HCU_GDN_DECODE_BACKEND` (default `hcu-aiter`, fallback `hcu-boltops` -> `triton`): HCU GDN decode kernel backend selection.
- `VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED` (default `1`): route verified Qwen3.5/3.6 BF16 gated RMSNorm shapes through LightOp.

Plain RMSNorm, GemmaRMSNorm and gated RMSNorm admit their LightOp APIs
independently on first eligible use. Default-enabled model optimizations do not
require unused LightOp exports during extension activation. Explicit requests
for the advertised RMS capability still receive startup preflight, and a failed
admission remains visible to aggregate health checks even after disabling a switch.

Gated RMSNorm normalizes the last dimension of Core's
`[tokens, local_value_heads, head_dim]` inputs. Leading dimensions are flattened
for the two-dimensional native ABI, strided inputs/gates are made contiguous,
and the original output shape is restored. The verified row limit applies to
the product of leading dimensions. Both vendor and fallback outputs are
contiguous, matching the custom op's fake output metadata.
Explicit Core `-rms_norm_gated` and `-gemma_rms_norm` directives take precedence
over the Plugin defaults; Core still validates conflicting directives.
Gated RMSNorm stores Core's dispatch choice at construction. Ineligible calls
(including FP16, `swish` and batch-invariant execution) retain that native or
device implementation even when the LightOp switch is enabled. During graph
capture the FLA route checks the row whitelist inside the runtime op, without
specializing the token dimension. Compiled native routes stay native.

HCU decode registers Core's Qwen attention OOT implementation to prevent the
independent fused MTP frontend from bypassing the selected HCU decode leaves.
Explicit HCU Triton selection or master OFF retains Core's original fused-MTP
eligibility. `VLLM_HCU_DAS_GDN_MODEL_ROUTING` is an internal normal/AOT compile
factor that invalidates graphs using the previous model routes or fake layout.

Activation checks conv1d, prefill and decode before publishing any GDN binding.
Publication failures restore the previous bindings and OOT slots. A failed
rollback or failure after irreversible operator registration is fatal to Adapter
startup rather than leaving an optional, unhealthy extension running.

GDN prefill and decode preflight only the effective fallback chain for each
stage. Core's per-model `additional_config.gdn_prefill_backend=triton` skips
both prefill vendors, without changing decode. If no model config exists at
activation, prefill admission waits for model selection or first use. Dispatch,
input-specific fallback and compile-cache fingerprints share resolved exports.
Ordinary AITER prefill accepts the original 16-parameter recurrence or the
20-parameter checkpoint ABI; only the latter supports AITER checkpoint export.
With `VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1`, `hcu-boltops` prefill defaults to
Triton checkpoint export. `VLLM_HCU_GDN_CHECKPOINT_BACKEND` independently
overrides that choice with `auto`, `aiter`/`hcu-aiter`, or `triton`.

Packed vendor decode validates the Core batch, head, device and stride contracts
before either vendor can write state or output. Indices must be `[B]`, output
must be contiguous `[B, 1, HV, V]`, and each state slot must have dense
`[HV, V, K]` dimensions. Padding between slots is allowed.

The causal conv1d wrapper validates the Core ABI before publication, without
importing the optional vendor. The first eligible GDN call resolves and validates
the vendor once. A missing or incompatible vendor fails that call and remains
visible to aggregate health checks; it never silently selects Core's fallback.
Disabled or ineligible calls keep Core's fallback without resolving the vendor.
MTP block-table column views are accepted: NULL-to-PAD mapping and contiguous
index materialization happen on device without modifying the caller's table.
CUDA Graph capture uses total token capacity as a safe sequence-length upper
bound, avoiding a device-to-host metadata copy; direct `torch.compile` tracing
of this native path remains rejected.
