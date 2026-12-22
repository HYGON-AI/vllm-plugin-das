# MiniMax31 deployment configuration and environment review

MiniMax follows `adapter-das/docs/env-vars.md`: new features use configuration,
not private environment switches. All 20 new `HCU_MINIMAX_*` variables have been
removed from runtime source. `VLLM_PLUGINS` and cache settings owned by vLLM are
existing upstream interfaces, not new Plugin knobs.

| Removed inputs | Replacement and default |
|---|---|
| `HCU_MINIMAX_CAPTURE_CONFIG`, `HCU_MINIMAX_LOG_ALL_PCP_LAYOUT`, `HCU_MINIMAX_STATIC_ROUTE_CONTROL`, `HCU_MINIMAX_ROUTE_COUNTS_ANNOTATION` | Removed capture hooks, per-batch layout logs, route diagnostic module and annotations. No replacement debug switch. |
| `HCU_MINIMAX_DEEPEP_FIXEDCOUNTS`, `HCU_MINIMAX_SHARED_OVERLAP`, `HCU_MINIMAX_HIPC_PACK_TILED`, `HCU_MINIMAX_ALIGNED_MOE` | Fixed-count DeepEP and guarded shared overlap are defaults for the admitted PCP8/EP8 runner. HIPC uses the aligned executor and tiled movement by default. Short shared batches retain the stock lifecycle. |
| `HCU_MINIMAX_FP8_PCP`, `HCU_MINIMAX_FP8_INDEX` | Follow public `--kv-cache-dtype fp8` and `--attention-config '{"indexer_kv_dtype":"fp8_e4m3"}'`. No second boolean gate. BF16 deployments are not silently converted to FP8. |
| `HCU_MINIMAX_NATIVE_MSA`, `HCU_MINIMAX_MSA_EXTENSION_DIR` | For FP8 index, select either `msa_backend: "flash_mla_paged"` or a verified `msa_extension_dir` under `additional_config.minimax31`. |
| `HCU_MINIMAX_STATIC_EPLB` | A validated `quantization_config.hcu_minimax_static_placement` automatically activates static136. No map means the 128-expert layout; no fabricated map or online EPLB. |
| `HCU_MINIMAX_ROUTED_BACKEND`, `HCU_MINIMAX_W8A8_BACKEND` | Versioned quantization configuration selects backends. Defaults: `deepgemm_hipc_v1` and `hipblaslt_v1`; explicit `bolt` / `triton` comparison configurations remain supported. Fallback defaults to `error`. |
| `HCU_MINIMAX_STATIC_DATASET_MANIFEST`, `HCU_MINIMAX_STATIC_RECEIPTS`, `HCU_MINIMAX_STATIC_READY_MANIFEST`, `HCU_MINIMAX_STATIC_CONSUMER_RECEIPTS` | Artifact paths in public `--additional-config`; required identity/evidence inputs, not switches. |
| `HCU_MINIMAX_STATIC_GENERATION` | Preload supervisor creates one fresh UUID generation for all eight spawn workers. Consumers verify the READY generation; no user environment override. |

## Artifact configuration and Prefill options

Pass the following options under `minimax31` in vLLM `--additional-config`.
Unknown keys in this object are rejected. Other plugins' top-level options
are left untouched. Supply paths as nonempty strings.

### Native MSA and expert alignment

Native MSA is off by default. It requires `--kv-cache-dtype fp8` and the
non-AITER PCP cache. To use an FP8 index, also pass
`--attention-config '{"indexer_kv_dtype":"fp8_e4m3"}'` and select one of
the two native providers below.

For the installed FlashMLA wheel, use the following configuration to match
the benchmark's 128-row expert alignment.

```json
{
  "minimax31": {
    "msa_backend": "flash_mla_paged",
    "prefill_expert_alignment": 128
  }
}
```

`flash_mla_paged` is the only accepted value of `msa_backend`. The worker
checks for `flash_mla.cuda.msa128_paged_prefill` at startup. Paged Prefill
requires at least 2,048 query rows and an enabled `vllm_minimax_prefill`
policy. Omit both `msa_extension_dir` and `msa_stage2_receipt` with this backend.

`prefill_expert_alignment` accepts the JSON integers `128` and `256` (default).
The DeepEP runner reads it once at startup to align token rows per expert
for both the 128-expert and static 136-slot HIPC layouts.

### External MSA and loading artifacts

For the external provider, omit `msa_backend` and set `msa_extension_dir` to
the ABI- and hash-verified build directory. The optional `msa_stage2_receipt`
requires that directory. The example below includes the separate paths for
static loading and IPC and uses the default expert alignment.

```json
{
  "minimax31": {
    "msa_extension_dir": "/artifacts/msa/build_lib",
    "dataset_manifest": "/artifacts/static-dataset.json",
    "loading_receipts": "/outputs/run/loading-receipts",
    "ready_manifest": "/outputs/run/producer-ready.json",
    "consumer_receipts": "/outputs/run/consumer-receipts"
  }
}
```

Fresh static loading requires `dataset_manifest` and `loading_receipts`. IPC consumers
additionally need a matching `ready_manifest` and their own `consumer_receipts`.
Receipts are part of the loading/publication contract, not debug logging.
Normal safetensors loading does not require a producer, READY file or IPC.

Defaults remain scoped to the admitted MiniMax model, audited wheel, eager
TP1/PP1/DP1/PCP8/EP8/DCP1 and validated weight/cache contracts. They do not waive
architecture, layout, numeric, thread/stream or IPC identity checks. Changed
implementation/configuration requires a new honest identity and, for IPC, a
fresh producer; do not edit old hashes. Candidate status and incomplete full
checkpoint quality evidence remain unchanged.

### MiniMax performance defaults

The existing Prefill policy selects the C4 shared-down overlap at 6,144
local rows on gfx938/64 CU, in eager execution, for the HIPC/hipBLASLt TP1 shared
MLP and its available auxiliary stream. Set `ops.vllm_minimax_prefill: stock`
or use `HCU_DISABLE_OPS=vllm_minimax_prefill` before starting a fresh worker
for a stock comparison.

The explicitly selected DP8/EP8 Decode extension accepts the following keys
under `--additional-config` `minimax31_decode`. Worker construction freezes
the decision, and the executor startup log reports the startup options.

| Key | Default and scope |
|---|---|
| `shared_expert_schedule` | `auto` selects dispatch/combine overlap on gfx938/64 CU for the stock shared MLP at 64, 80, 96, 128 or 144 local rows. Other inputs use the stock lifecycle. Use `stock` to compare, or `dual_window` / `combine` / `aux` for a controlled replay. |
| `hipc_verify_tuned` | `true` with the existing gfx938/64 CU, M128, geometry and provider-config guards. |
| `shared_w8a8_fused` | `false`. On gfx938 this option fuses shared activation and quantization. The default W8A8 backend uses native BLAS. At 128 VERIFY rows the fused path uses transposed hipBLASLt for Gate/Up and LightOp Smooth for Down. |
| `lightop_moe_tuned` | `false`. Candidate masked activation grid. |

Decode supports frozen expert placement. The IPC loader rejects
`model_loader_extra_config.decode_dynamic_eplb=true` before loading weights until
all EP ranks can advance EPLB together at the real VERIFY boundary.
The frozen second replay remains controlled by its saved placement.

Replay launchers can translate legacy switches for historical A/B runs.
At 128 VERIFY rows, both BS128 and expanded replays prefer the model-bound
INT8 solution for the fused attention O projection. If the model has no
binding, both use the `8192` entry from `M31_CROSS_VERIFY_LT` captured at
runtime binding, or the default projection when that entry is absent.
Other row counts ignore this legacy map.
Markov fusion, Verify8 QK/quantization and MSA implementations, HiSparse
layout and tuning, and artifact receipts remain explicit replay inputs.
The isolated Prefill experiments pass provider-specific MSA settings via the
native provider's existing environment interface and restore them after use.

## Review verification

CPU contracts cover real EngineArgs CLI transport, artifact validation,
per-runner configuration binding, FP8 cache guards, shared scheduling boundaries,
backend defaults, READY generations and cached MSA artifact drift. A source gate
rejects private MiniMax environment reads and capture hooks. Real EP8 default
path evidence is recorded in the MR; it is component numerical/lifecycle
validation, not a complete checkpoint accuracy result.

Long shared prefill overlap is attempted only for the audited HIPC/hipBLASLt MLP with an enabled safe stream. Retained Bolt/Triton configurations, disabled streams and other unsupported overlap conditions use the stock shared lifecycle; an occupied output slot remains an error. Failed static forwards release the host frame but require a new engine, rather than reusing uncertain GPU state.

## Paired Adapter prerequisite and worker startup

Merge/install [Adapter #128](https://github.com/HYGON-AI/adapter-das/pull/128)
before [Plugin #427](https://github.com/HYGON-AI/vllm-plugin-das/pull/427).
The minimum Adapter feature baseline is the `vllm_minimax_prefill` catalog and
startup-veto registration introduced by Adapter commit `1f643926a890749cd80008e94cc56b5ec6a0b265`;
a merged/released build must contain that functionality. An older Adapter fails
at model construction with the paired-catalog diagnostic, rather than silently
ignoring a requested backend. A container tag alone does not establish this floor.

Use the existing vLLM worker-startup interface:

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

This is an upstream worker setting, not a new Plugin variable. The policy and
scratch ownership guards reject active state inherited by fork. Configuration
changes are rejected at the next planner/profile boundary and require restart.
The memory probe reserves maximum local K/V/index pack scratch before KV capacity
is computed; inference is restricted to that profiled stream and row budget.
