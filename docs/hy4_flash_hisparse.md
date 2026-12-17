# HY4 Flash HiSparse on HCU: experimental integration

## Optional IndexPool packing on the v0.33 HCU graph path

The HCU plugin has a separate TP4 graph path for HY4 Flash. It uses
`HCUHiSparseConnector` from
`hcu_vllm_das.models.hy_v4_flash.hisparse_planner_compat`, explicit
`hisparse_config`, `fp8_ds_mla`, DFly5, `FULL_AND_PIECEWISE` and disabled
prefix caching. On gfx938 (64 CU), use an adapter with the HIP HiSparse
residency provider and AITER MOE_C W4A8 configurations for this device and
model geometry. The provider checks both target and draft workspace limits.

To try packing, set this in the launch environment of all processes before
starting the service. Restart with the variable unset or set to `1` to restore
the original layout.

```bash
export HY4_HISPARSE_INDEX_PAGES=8
```

The planner accepts `1` (default) and `8`. The eight-page option requires
12 matching FP8 indexed layers with four tokens per compressed state and
a kernel page of 64 states (8,448 bytes). Each layer uses eight adjacent
kernel pages in the same physical block. The kernel page, tail ring and
host KV pool are unchanged. Check the startup log for
`HY4_INDEX_PACK pages=8` and `manager_tokens=2048`.

| IndexPool per request | Default | Eight pages |
| --- | ---: | ---: |
| Input tokens per manager block | 256 | 2,048 |
| Indexer payload per block across 12 layers (bytes) | 101,376 | 811,008 |
| Manager blocks for 143,360 input tokens | 560 | 70 |

These counts exclude generation and other cache groups. Short sequences can
leave part of the final block unused. Measure end-to-end concurrency and
latency separately for the intended workload.

The design follows the [vLLM v0.35 HiSparse layout](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/hisparse/layout.py#L235-L266)
with a fixed page count for this v0.33 geometry. The integration notes below
describe the earlier direct-connector work.

### Check the Indexer scorer before comparing performance

Packing can change the paged MQA kernel in both prefill and decode. Setting
the same AITER MoE backend for both runs does not pin the Indexer scorer.
The following limits apply to the [adapter-das AITER dispatcher at cb4b463e](https://github.com/HYGON-AI/adapter-das/blob/cb4b463e618b1c602543d8f75974f63367393a74/hcu_adapter/kernels/vllm_paged_mqa_aiter.py#L38-L79).

For `B` GPU manager blocks (`gpu_blocks` in the final plan), the single-page
uint8 view has `B * 8448` elements with a page stride of 1,385,472. Core
maps the packed view with a page stride of 8,448. It spans other layers'
pages between blocks, so `cache.numel()` becomes
`((B - 1) * 164 + 8) * 8448`. The block table skips those gaps. The view
shares the existing storage and creates no additional KV allocation.

- **gfx938, 64 CU, TP4.** The strided single-page view requires AITER's
  `supports_page_stride=True`. With eight pages, the view grows from
  2,146,163,712 elements at 1,550 blocks to 2,147,549,184 at 1,551. The
  latter exceeds `INT32_MAX`, so the adapter routes normal paged MQA calls
  to its Triton fallback even with stride support. Smaller views still
  have to pass all other device, shape and alignment checks.
- **gfx936, 80 CU, TP4.** The [LightOp long-prefill gate](../adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/long_prefill_mqa_lightop.py)
  requires non-graph execution, the original stride of 1,385,472 and
  matching query/table geometry. Eight pages fail the stride check. The
  regular paged MQA provider then makes its own dispatch decision.

For a diagnostic run, set the adapter log level **before** starting the
server. Save both stdout and stderr, warm up, then run long prompts through
prefill and decode. The following command filters the worker and engine logs.

```bash
export HCU_ADAPTER_LOG=2
# Start the server with the selected page count and save its logs to server.log.
grep -E 'HY4_INDEX_PACK|HCU paged MQA provider=|HYV4 long prefill uses LightOp' server.log
```

| Log text | Interpretation |
| --- | --- |
| `HY4_INDEX_PACK` | For the eight-page plan, `kernel_view_numel` and `exceeds_int32` show the size check. `page_stride` counts pages between manager blocks. `kernel_page_stride` is the uint8 view stride. |
| `aiter.paged_mqa_logits` | The adapter selected the AITER scorer. |
| `triton (AITER lacks page-stride support)` | AITER cannot consume the non-contiguous view on this path. |
| `triton (unsupported AITER layout/device)` | Check the final view size, dtype, alignment, shape and device. Several guards share this message. |
| `HYV4 long prefill uses LightOp` | A qualifying long-prefill call selected LightOp. |

Provider messages are deduplicated per process and may include small profiling
allocations before the final pool is created. A missing message or a single
warmup line cannot identify the backend for every request. Use a kernel trace
to resolve ambiguous calls, including possible further fallbacks. For a
controlled comparison, keep the same cards, NUMA placement, software versions,
KV budget, host pool, requests and concurrency. Record the scorer, TTFT,
decode TPOT, output tokens/s and peak device memory after warmup.

## Historical integration notes

**Status: Draft; plugin model/installation/Graph not qualified.** This is a separate
HiSparse workstream, stacked on the Flash and Channel W4A8 support changes.
Existing DFly inference without HiSparse remains unchanged.

**Current delivery status (2026-11-24):** the active wheel now includes the
opt-in Flash model package through the Adapter lifecycle, with distinct model
registry owners. The HiSparse native provider and owner-contract work remain
component evidence rather than end-to-end acceptance. The active model rejects
unqualified HiSparse configurations at startup, including orphan host-cache,
Graph and DFly combinations. Ordinary DFly with HiSparse disabled is qualified
separately. Dated source-candidate evidence below keeps its historical scope.
See `docs/hy4_flash.md` for installation and runtime qualification limits.

## Scope and upstream evidence

HiSparse is host-resident sparse-MLA KV plus a GPU hot cache. Selecting
`FLASHMLA_SPARSE` alone does not enable it. The explicit entry point is
`HiSparseConnector` with Core-resolved `attention.hisparse_config`.

Upstream vLLM PR #69026 (`0f92ded` head, merged 2026-11-21) excludes sliding
window attention from HiSparse cache ownership and admits HiSparseConnector.
This plugin implements the same ownership rule with a **model-scoped window
index-group builder**, instead of rewriting Core or globally patching its
builder. Indexed layers continue to use Core's normal HiSparse registration;
window layers continue to use the window manager.

Upstream #69057 (`2f459ea` head inspected, still Draft on 2026-11-21) additionally
packs valid attention indices and changes DFly slot mappings and shared-hot
cache ownership/stride. It is **not** a configuration-only change. The pinned
v0.33 runtime lacks that owner-binding ABI. This first integration deliberately
rejects HiSparse with speculative decoding, including DFly, rather than
aliasing host tensors with independent/stale GPU residency metadata. Its
shared-hot-cache backport and real DFly5 acceptance remain follow-up gates.

## Admission and companion adapter

- Ordinary inference does not import/load the HiSparse adapter extension.
- Only direct `HiSparseConnector` is admitted. NIXL, Mooncake, MultiConnector,
  and other P/D connectors are not enabled by this change.
- Core must resolve HiSparseConfig; an orphan config/connector fails early.
- Initial lane is target-only and `enforce_eager`; Graph is not qualified.
- HCU explicitly calls `hcu_adapter.kernels.hisparse.ensure_hisparse_ops()` from
  the companion adapter [Draft #159](https://github.com/HYGON-AI/adapter-das/pull/159).
  Older adapters fail with a dependency error.
- All four `_C_cache_ops` names **and CUDA/HIP dispatch kernels** must exist;
  schema-only registration and CPU fallback are not accepted as support.
- CUDA uses its Core-native operators and does not load the HCU extension.
- Existing Flash TP/EP, parallelism, BF16-compute, LoRA, quantization and KV
  dtype checks remain in force. This change does not certify every combination.

The current test container's installed vLLM 0.33 ROCm extension had none of the
four native HiSparse operators when probed on 2026-11-21. This is why simply
relaxing the Flash runtime guards would not make HiSparse run.

## Compressed IndexPool block units

The pinned Core resolves HiSparse before generic cache-group planning. Its
sparse and indexer MLA specifications must already have the same scheduler
block size at that point. Flash's pool page holds 64 **compressed states**;
with compression ratio 4 this is 256 original tokens, whereas ordinary sparse
MLA defaults to 64 tokens. The model-scoped `FlashMLAAttention` specification
uses `lcm(requested_block_size, ratio * 64)` only for HiSparse indexed layers,
matching IndexPool's specification before Core resolution. It does not mutate
the shared CacheConfig or change SWA/non-HiSparse specs. Core then selects the
common kernel size; IndexPool still binds exactly 64-state physical pages.
This source-contract correction is not installed-runtime qualification.

## Validation and release gates

```sh
python -m pytest --noconftest tests/models/hy_v4/test_flash_hisparse.py
```

The tests execute production admission/window-registration code. Native
extension/dispatch checks use explicit doubles. Optional installed-Core AST
checks execute its real registration/dataclass code with real Torch CPU
tensors; streams/events are inert. These are not GPU/native operator tests.

### Recorded source and isolated native evidence (2026-11-22)

- Immutable Linux plugin source snapshot at tree
  `91c10ceeb75d6f2bf191383130e4fb944ae2dc12`: **282 passed /
  15 accelerator-only skipped**, with14 Torch deprecation warnings. This is
  source/CPU coverage, not installed plugin support.
- Windows source/package/runtime/HiSparse lane: **106 passed /2 optional
  Torch+installed-Core skipped**. A separate45-case probe imported the actual
  pinned-Core specification methods/dataclasses and common-block selector with
  lightweight heavyweight-constructor shells; it does not allocate or bind KV.
- Companion adapter #159: fresh isolated gfx938 HIP build from exact source
  `371360626b16`,922 tracked source files verified; fresh binary SHA256
  `db27ecdb0b1dac6713590299b2aaa99191081b710625d85d234832b66002f48f`.
  **44 real HCU eager native tests passed /0 failed /0 skipped** (21.04s).
  Covers resolve/LRU/state/stats, invalidation/recopy, holes, multi-request,
  resident/mixed/padding, pinned interior offsets, physical pitch/guards,
  block64/128/256 and plan/compact copies. Eight added cases verify BF16 and
  opaque FP8-DS byte-copy layout only, not attention/quantization numerics.
- Separate strengthened IndexPool/provider source lane: **37 passed /0 failed /
  0 skipped** (3 CPU,34 HCU cases;14 Torch deprecation warnings). The long
  ratio4/8192-equivalent compressed pool test explicitly selects both emu and
  Triton, calls the real Core paged-MQA launcher through a pass-through trace,
  and requires exactly one native launch for Triton. FWHT/FP8 quantization,
  group expansion, changed-input Graph and pool writer/reader parity are
  covered. The adapter config import uses its current `infra` owner. This is
  explicit operator selection, not installed model/platform dispatch proof.
- These native results do not establish this plugin's active model delivery,
  cache-to-attention replay, clean installation, full-model accuracy, Graph,
  DFly or performance. No running service was hot-patched or package installed.

Before Ready/merge: paired clean Core/plugin/adapter installation and model
registration/profile/serve; full cache-to-attention backend replay including
sinks, state ownership and stream/host lifetime; independent FP8 and Channel
W4A8 model accuracy. DFly requires its owner/stride and hole-packing backport
first, then `num_speculative_tokens=5`, `FLASHMLA_SPARSE` and complete
HumanEval164 with `max_model_len=8192` (prompt + thinking + final). Graph needs
changing-input replay qualification separately. Measure host DMA volume, GPU
memory, TTFT and TPOT before advertising a performance benefit at length8192.
The normal non-HiSparse DFly main lane is a separate acceptance target.

Do not replace an active evaluation's source or installed packages. CPU/source
checks and isolated builds may run concurrently; device tests must wait until
the existing accuracy job exits naturally.
