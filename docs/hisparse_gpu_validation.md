# HiSparse GPU validation playbook

This is the contract for a later GPU session. Milestones 1–5 were developed and
checked on CPU only. No hardware results are claimed here.

## Readiness gate

The connector callbacks now exercise admission, step ownership, CPU page copies,
host-source registration, finish/free, preemption and statistics. The worker
binding deliberately accepts **contiguous CPU row views** and rejects device
tensors. Before using the commands below on hardware, implement/validate the
device adapter and the following integration points without changing the wheel:

1. Derive typed sparse-MLA row views from each packed registered layer, including
   its actual block stride/FP8 record width. CPU registration uses flat physical
   rows and initial identity mirrors; it is not a verified device layout.
2. Initialize host slot bytes only from valid computed KV, and preserve the
   request/page/host-slot mapping when physical resident slots are reused.
   Cache registration alone is not proof that request KV has been initialized.
3. Submit actual indexer top-k and written tails through the plugin decode
   boundary. Existing scheduler outputs do not contain indexer top-k by default.
   The synthetic fields used by CPU tests are an integration seam, not an engine
   feature supplied by the wheel.
4. Observe `can_schedule=False` before executing a deferred step. The existing
   `get_num_new_matched_tokens` callback can defer admission with `(None, False)`;
   it does not gate every already-running decode step. Metadata alone does not
   make the unmodified engine honor per-step deferral. Verify the plugin-side
   caller and worker completion ordering before treating paging as active.
5. Replace the CPU copy boundary with correct device stream/event ownership;
   acknowledge only after all resident groups and ranks complete. Prove no
   leased page is spilled and no destination is reused early.

Milestone 5 adds the following CPU-tested adapters. These check contracts and
ordering; they do not enable device execution or mark the hardware gate passed.

| Gate item | CPU coverage now present | Still needs hardware/integration evidence |
|---|---|---|
| 1. Packed row layout | `device_adapter.PackedRowLayout.from_paged_view` derives row width, dtype itemsize, byte views and physical block strides; tests cover packed `fp8_ds_mla` byte records and fp16, row padding and pointer alignment | Construct the real registered packed layer views and verify the kernel's ABI, including FP8 scale/RoPE fields and backend alignment |
| 2. Host ownership | `HostDeviceRowMap` validates one-to-one host slots/resident blocks, round-trip row IDs, bounds and padding; its `HostRowSource` feeds the existing gather with byte-exact CPU results | Initialize only valid computed KV and maintain the mapping across actual request admission, writes, reuse and preemption on every rank |
| 3. Top-k input | `submission.TopKSubmission.build` snapshots explicit request IDs, logical positions, per-group block tables/strides, device row IDs and valid counts; validation recomputes the conversion | Connect the real indexer output and written-tail production at the intended decode boundary; no scheduler or model wiring was added by milestone 5 |
| 4. Running-step gate | `TopKSubmitter.submit` returns typed `Deferred(reason)` for blocked/in-flight/running requests or stale tables; only `Admitted` owns compute leases, and the adapter prevents bypass by selecting other resident pages | Make the actual engine caller check this result before executing attention; a tested API does not automatically gate the unmodified engine |
| 5. Completion ordering | `CompletionTopology` tracks request/group/worker ownership and duplicates; `CPUFakeCompleter` keeps transfers pinned until all configured completions arrive, including out-of-order CPU test events | Replace fake acknowledgements with real copy-stream/event completion, and validate all group/rank data before releasing slots |

`DeviceTensorPolicy` accepts real CPU tensors and rejects CUDA placement with a
clear `NotImplementedError`, before any tensor operation. Rejection tests use
placement test doubles, not allocated device tensors. Other non-CPU placements
are rejected as unsupported. The existing worker hook is deliberately unchanged.

The adapter API is explicit: construct a `PackedRowLayout` from a `PagedCacheView`,
use its `block_stride_rows` for the corresponding submission block table, and
supply fresh tables after restores. A submitter prepares page transfers on a
blocked attempt but releases partial compute leases before returning `Deferred`;
transfer pins remain until completion. Requests with no pending transfer can
retry the original requirement to make capacity-reclamation progress. A disabled
submitter returns `Deferred('residency_disabled')`, never an apparent paging pass.
The fake completer is bookkeeping only: it copies no KV bytes and cannot establish
device correctness. Completion topology and state changes are covered by CPU
tests; they are not GPU validation evidence.

The current revision will fail this gate for device cache registration. Record
that failure as **not GPU-ready**, not as a TPOT/greedy result. The runner exists
for use after this gate passes. It will report startup/admission failures in CSV
and return nonzero; it does not bypass memory admission or quietly fall back to
native CPU offloading.

Milestone 7 adds explicit CPU integration helpers in `hisparse/integration/`:
wheel-shaped scheduler translation, a matching sparse-MLA forward boundary,
allocator-backed host tables/leases, and verified CPU copies before completion.
See [the one-day bring-up plan](GPU_BRINGUP_PLAN.md) for their contracts and the
remaining device/caller work. These helpers do not install a live attention hook
or make the unmodified scheduler consume Deferred; the hardware gate remains
closed. Negative padding is preserved at the kernel boundary, including the
existing opt-in gather wrapper; byte equality alone did not test softmax masking.

Milestone 8 completes the CPU runtime tensors and connector/worker ownership path,
and writes all four Triton operators with CPU twins. The standalone command
`VLLM_HCU_HISPARSE_RESIDENCY=1 python3 -m vllm_hcu.hisparse.integration.verify`
checks two-group copies, gather equality and cleanup without a device. Triton
wrappers remain **UNTESTED ON DEVICE**; explicit device transport/policy guards
remain closed. Use [the one-shot gate sequence](GPU_BRINGUP_PLAN.md) and
[the component/limit inventory](HISPARSE_ARCHITECTURE.md), rather than assuming
that source code or CPU results establish live scheduling/device readiness.

## Fixed experiment controls

Use this worktree and its plugin entry points; keep wheel and deployed sources
unchanged. Record the commit, dirty diff, model/tokenizer revision/checksums,
torch/vLLM/plugin/driver versions, device model and IDs, TP/DP topology, dtype,
quantization, attention backend, graph/eager setting and block size. Pin the
same devices, tokenizer, model and sampling settings in both runs. Pass identical
model-specific options with repeated `--server-arg` arguments; for a checkpoint
that requires remote model/tokenizer code, add
`--server-arg=--trust-remote-code` and `--bench-arg=--trust-remote-code`. Record other
GPU tenants and available host RAM. All capacities below are **KV budgets per
worker/rank**, excluding weights/workspace. TP=4 means a 12-GiB host pool consumes
48 GiB across ranks.

The runner uses these existing plugin flags:

| Control | Off baseline | On candidate |
|---|---|---|
| `VLLM_HCU_HISPARSE` | `1` (same connector config) | `1` |
| `VLLM_HCU_HISPARSE_RESIDENCY` | `0` | `1` |
| `VLLM_HCU_HISPARSE_GATHER` | `0` | `0` (residency enables gather) |
| `VLLM_HCU_HISPARSE_KV_CACHE_BYTES` | `GPU_KiB * 1024` | same |
| `VLLM_HCU_HISPARSE_HOST_OFFLOAD_GIB` | `0` | `0` |
| `VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK` | `0` | `0` |
| `VLLM_PLUGINS` | `hcu,hcu_model,hcu_ops` | same |
| host pool | connector `host_pool_gib` | same |

Inherited GPU-block overrides are removed. Do not enable the max-length check
bypass to manufacture a successful point: the scheduler must actually admit and
page the target context. An off baseline that cannot hold the context is a
failed/N/A point, never a zero-latency baseline. Compare performance against a
valid paired baseline; if none fits, first establish a separate full-context
baseline and label that comparison explicitly.

## Two-run real-prefill greedy equivalence

**Do not use DecodeBench here:** it fills synthetic KV and cannot validate model
outputs. Both runs must compute real prefill for exactly the same token-ID
prompts. Use at least four cases: repeated text, a long retrieval/needle prompt,
a page-boundary tail, and a fixed-seed token stress case. Freeze them in a JSON
array of token-ID arrays, each exactly 131072 tokens long. Use the tokenizer from
the fixed model revision, exclude unintended special tokens, and record the file
SHA-256. A later-session example to construct deterministic stress fixtures:

```bash
export MODEL=/absolute/path/to/the/fixed-model
python3 - <<'PY'
import json, os, random
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(os.environ['MODEL'], trust_remote_code=True)
base = tokenizer.encode('Remember the identifier 73519. Explain the mechanism. ', add_special_tokens=False)
prompts = [(base * (131072 // len(base) + 1))[:131072]]
for seed in (0, 17, 42):
    rng = random.Random(seed)
    allowed = sorted(set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids))
    prompts.append([rng.choice(allowed) for _ in range(131072)])
with open('hisparse-greedy-prompts.json', 'w') as f:
    json.dump(prompts, f)
PY
sha256sum hisparse-greedy-prompts.json
```

Add the retrieval and boundary fixtures to this file using the same tokenizer.
Choose a GPU budget that fits the full-context off baseline. Start with 12 GiB
and increase it if required; an OOM/admission failure is not equivalence evidence.
The following command starts two separate processes, off then on, with fresh KV
state and identical capacities:

```bash
cd /pod/workspace/wt_codex_hisparse
./night_hisparse_matrix2.sh \
  --phase greedy --model "$MODEL" --tp 4 \
  --gpu-kib 12582912 --host-gib 4 --repeats 1 \
  --prompts-file hisparse-greedy-prompts.json \
  --input-len 131072 --output-len 1024 \
  --server-arg=--enforce-eager \
  --output-dir artifacts/hisparse-greedy
```

Sampling is temperature=0, top_p=1, seed=0, n=1, ignore_eos=true. The completion
API is asked for `return_token_ids=true`; the runner requires exactly 1024 output
tokens and verifies the server's prompt token count. It compares ordered token
ID arrays **and prompt hashes**, not text or rounded logits, and saves every raw
response. Missing token IDs, early termination, differing lengths or any token
mismatch fail. Repeat later with the intended graph settings after eager passes.

## TPOT matrix with DecodeBench prefill

Run the Cartesian product (nine cells), with off/on pairs and three fresh-process
repeats per cell. The default workload is 16 requests, concurrency 1, exact
131072-token inputs and 1024-token outputs. Concurrency is fixed so the matrix
measures decode latency without changing request pressure across budgets. A
separate concurrency sweep may follow; do not mix its numbers into this matrix.

| GPU KV | GPU KiB | Host pool GiB values |
|---|---:|---|
| 4 GiB | 4194304 | 12, 8, 4 |
| 8 GiB | 8388608 | 12, 8, 4 |
| 12 GiB | 12582912 | 12, 8, 4 |

The runner configures `MultiConnector[DecodeBenchConnector, HiSparseConnector]`
in that order, with `fill_mean=0.015`, `fill_std=0`. It sets random length ratio
0.0 and checks actual input/output token totals, avoiding an accidental length
sweep. Native OffloadingConnector is excluded. DecodeBench output tokens have no
accuracy meaning; the real-prefill run above supplies the correctness gate.

```bash
./night_hisparse_matrix2.sh --model "$MODEL" --tp 4 \
  --gpu-kib 4194304,8388608,12582912 --host-gib 12,8,4 \
  --input-len 131072 --output-len 1024 --num-prompts 16 \
  --concurrency 1 --repeats 3 --max-tpot-ratio 1.10 \
  --server-arg=--enforce-eager \
  --output-dir artifacts/hisparse-matrix2
```

The runner records commands and plugin flags before starting each case, waits
for health, runs the installed `vllm bench serve`, writes results, and terminates
only its own process group. It refuses a busy port. Startup/benchmark failures
are retained in `matrix.csv` and server/client logs; later cells still run.
Interrupted cases still terminate their owned server. Use a new output directory
per invocation; existing artifacts are never overwritten.

CPU-only syntax/command checks (safe in this milestone):

```bash
bash -n night_hisparse_matrix2.sh
./night_hisparse_matrix2.sh --help
./night_hisparse_matrix2.sh --model /unused-model --dry-run --repeats 1 \
  --vllm-bin /never-run-this --output-dir artifacts/hisparse-dry-run
```

Dry run records 18 planned cases and CSV rows without importing vLLM, loading a
model, allocating device memory or launching a server. The embedded Python is
also syntax-checked with `ast.parse` in CPU verification.

## Acceptance and artifacts

These are proposed validation thresholds, not measured achievements:

- Correctness: 100% exact greedy output token IDs across every real-prefill
  fixture and 1024 positions; no missing/failed request.
- Active paging: on runs must show both spill and restore completions under
  capacity pressure. Record source fetches and copied bytes per group/rank;
  merely allocating a host pool or registering a source is insufficient.
- Residency/leases: allocated resident slots never exceed group capacity;
  no spill of leased pages; transfer and lease counts drain to zero after request
  completion; free returns host slot ownership. Any stale read, invalid index,
  early reuse, non-finite output or leaked lease fails regardless of TPOT.
- Performance: every valid paired repeat has candidate median TPOT / baseline
  median TPOT <= 1.10 (runner enforced). Report median of the three repeats and
  p99 TPOT. Investigate p99 regressions >25% and GPU-4 versus GPU-12 median TPOT
  degradation >25%; do not hide failed/N/A cells in averages.
- Memory: log actual allocated KV bytes, resident-slot high-water marks, host pool
  bytes/pinning state and peak host RSS/GPU usage per rank. Reconcile actual KV
  budgets within one physical page per group and report non-KV overhead separately.

Save `manifest.json`, `matrix.csv`, per-case `commands.json`, `server.log`,
`benchmark.log` and `benchmark.json`, or raw greedy responses and `tokens.json`.
Also retain request IDs, top-k/unique-host-row counts, `runtime_stats()` snapshots
(resident/host/spilling/restoring pages, outstanding/planned transfers,
leases_held, blocked_steps), block sizes/strides, device/host copy bytes and times,
free/preemption transitions and the first differing token position if any.
Current stats are Python snapshots/debug logs, not new Prometheus metrics.
Use `VLLM_LOGGING_LEVEL=DEBUG` for an initial evidence run to capture callback
snapshots, then hold the logging level fixed for every timed off/on pair. The
runner records that level with each command.
Summarize each cell as passed/failed/N/A with its explicit reason and link to its
artifacts. No result passes the full readiness gate merely because CSV status is
`ok`; row equality, real paging, scheduling and memory evidence are required too.
