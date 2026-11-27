# HiSparse one-shot verification session

Frozen M8 code; CPU-tested, **UNTESTED ON DEVICE**. Run these gates in order in one
separately authorized GPU session. No code editing/debugging during that window.
Stop on the first failure, preserve artifacts, and roll back. Commands are a plan;
none of the hardware/model/server commands were executed for M8.

## 0. Capture the revision and import gate

Set MODEL and PROMPTS to fixed local model and token-ID fixture paths reviewed
before the window. PROMPTS contains deterministic short/page-boundary and 131072
input-token prompts. Record SHA-256 hashes, model/tokenizer revision, wheel/torch/
plugin versions, device inventory, driver, TP/DP/EP, dtype, speculation and graph
settings, free GPU/host memory, and other GPU tenants. Use a unique ARTIFACTS path.

```bash
set -o pipefail
cd /pod/workspace/wt_codex_hisparse
export PYTHONPATH="$PWD"
export ARTIFACTS="$PWD/artifacts/hisparse-one-shot"
mkdir -p "$ARTIFACTS"
git rev-parse HEAD > "$ARTIFACTS/revision.txt"
git status --short > "$ARTIFACTS/status.txt"
python3 -c 'from vllm_hcu.hisparse.triton import get_impl; print([get_impl(n).__name__ for n in ("resolve_residency","invalidate_written_slots","gather_plan","gather_compact")])'
python3 -m pytest tests/runtime_patch -k hisparse -q | tee "$ARTIFACTS/cpu-tests.txt"
git diff --check
bash -n night_hisparse_matrix2.sh
```

Acceptance: imports do not create a device context/install a runner; CPU suite
passes, default flags off preserve input/output bytes and argument identity.
Untracked supervisor handoff notes are not plugin code changes.

## 1. Protocol dry-run, then isolated device operators

```bash
VLLM_HCU_HISPARSE_RESIDENCY=1 python3 -m vllm_hcu.hisparse.integration.verify \
  | tee "$ARTIFACTS/cpu-protocol.txt"
VLLM_HCU_TEST_HISPARSE_GPU=1 python3 -m pytest \
  tests/runtime_patch/test_hisparse_triton_device.py -q \
  | tee "$ARTIFACTS/device-ops.txt"
```

Run with shell `set -o pipefail` so tee cannot hide a failed test. The CPU JSON
must report CPU_PROTOCOL_PASS, device_validation=false, two groups, exact bytes,
zero leases and all host slots freed. Device operator tests must execute (not
skip), compile and pass exact equality against the CPU twins for all four ops.
Record compile/runtime errors and the first failing operator. The comparisons
include LRU, indirection, counts and the valid prefixes of swap plans; unused
swap-tail bytes are unspecified upstream and not compared.

**Transport/caller readiness is a separate gate.** DeviceTensorPolicy deliberately
rejects device cache/attention inputs, and apply_device_transfers explicitly rejects
unimplemented DMA/event ownership. That guard must remain intact in this revision.
If still reached, report NOT_GPU_READY and stop before serving. Also require a
real caller that branches on Deferred before forwarding: the wheel's metadata
callback alone cannot cancel a running step. Kernel success and the CPU dry-run
cannot waive either condition. A one-shot failure here is useful evidence, not
permission to remove guards or claim a paging result.

## 2. Two-run greedy equivalence with real prefill

Proceed only if the readiness gate is satisfied by reviewed code in the frozen
revision. Disable synthetic speculative acceptance. Pass identical required
model arguments to off/on runs; do not add DecodeBench to correctness runs.
First use short/page-boundary fixtures with --input-len matching their exact
length. Then use the 128k fixture command below. Budgets must fit the off baseline.

```bash
export VLLM_PLUGINS=hcu,hcu_model,hcu_ops
export VLLM_HCU_HISPARSE=1
export VLLM_HCU_HISPARSE_GATHER=0
export VLLM_HCU_HISPARSE_HOST_OFFLOAD_GIB=0
export VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK=0
unset VLLM_HCU_HISPARSE_GPU_BLOCKS VLLM_HCU_HISPARSE_MAX_MODEL_LEN
./night_hisparse_matrix2.sh --phase greedy --model "$MODEL" --tp 1 \
  --gpu-kib 12582912 --host-gib 4 --repeats 1 \
  --prompts-file "$PROMPTS" --input-len 131072 --output-len 1024 \
  --server-arg=--enforce-eager --output-dir "$ARTIFACTS/greedy-128k"
```

The runner launches separate off/on processes with RESIDENCY=0/1. Require exact
ordered output token IDs, identical prompt hashes/token counts, temperature=0,
seed=0, top_p=1, ignore_eos=true and exactly 1024 output tokens. No failed request,
missing ID, early termination or token mismatch is acceptable. Text equality is
insufficient. Failed baseline admission is N/A, not equivalence evidence.

## 3. 128k correctness under capacity pressure

Repeat the real-prefill greedy command at 8 GiB and 4 GiB GPU KV budgets if the
baseline fits, using separate output directories and --gpu-kib 8388608 / 4194304.
Otherwise preserve a valid larger baseline and label the comparison explicitly.
Hold prompt/output tokens fixed and prove the context exceeds the actual resident
working set, transfers occur, and exact greedy equality survives slot reuse,
partial tails, free, preemption/resume and blocked retries. No native offload or
max-length-check bypass. A synthetic DecodeBench output cannot pass this gate.

## 4. Memory accounting and lifecycle

Record per-rank weights/workspace, resident KV, compact scratch, null blocks,
row padding, host-pool RSS/pinned status, allocated/free slots, transfer bytes,
outstanding transfers/leases, and blocked-step retries. Quote initialization log
lines. Sum host allocations across ranks; distinguish allocated from reserved
memory. Repeated request cleanup must return all logical slots and leases to
baseline, with no unbounded memory growth or retries lacking a completion/capacity
change. Every byte must fit the declared budgets; unexplained excess fails.

## 5. TPOT matrix (DecodeBench prefill)

```bash
./night_hisparse_matrix2.sh --model "$MODEL" --tp 4 \
  --gpu-kib 4194304,8388608,12582912 --host-gib 12,8,4 \
  --input-len 131072 --output-len 1024 --num-prompts 16 \
  --concurrency 1 --repeats 3 --max-tpot-ratio 1.10 \
  --server-arg=--enforce-eager --output-dir "$ARTIFACTS/tpot"
```

Require explicit status for all nine cells and three fresh off/on pairs where
baseline fits. Record completed/failed, TTFT, mean/median/p99 TPOT, total/output
throughput, duration, exact token counts, config, logs and rank copy bytes.
On/off median TPOT must be ≤1.10; investigate p99 regressions >25%. Failed/N/A
baselines are not zero latency. DecodeBench is performance-only.

## 6. DP/EP and graph stability, last

Repeat a valid real-prefill greedy cell and a representative performance cell in
the intended topology. For the reviewed single-node eight-device DP2/TP4 case:

```bash
./night_hisparse_matrix2.sh --phase greedy --model "$MODEL" --tp 4 \
  --gpu-kib 12582912 --host-gib 4 --repeats 1 \
  --prompts-file "$PROMPTS" --input-len 131072 --output-len 1024 \
  --server-arg=--data-parallel-size --server-arg=2 \
  --server-arg=--data-parallel-size-local --server-arg=2 \
  --server-arg=--enable-expert-parallel \
  --server-arg=--all2all-backend --server-arg=deepep_low_latency \
  --server-arg=--enforce-eager --output-dir "$ARTIFACTS/greedy-dp2tp4ep"
```

Then repeat with intended graph settings, preserving independent labels.
Collectives must finish without hangs or errors; every group/rank must complete
before releasing leases. Verify exact tokens again. Increase concurrency only
in a separately labelled sweep; CPU leases do not establish DeepEP buffer safety.

## Rollback / report

On the first failed gate, stop only the recorded serve process tree owned by this
experiment, preserve JSON/CSV/logs, unset RESIDENCY/GATHER and verify process/GPU
memory release. Never broadly kill other workers. Do not edit the wheel/deployed
tree or patch code during the window. Report the frozen revision, exact failed
command, first error, completed gates and missing evidence. No push/deployment
is implied. A guarded device path is NOT_GPU_READY, never a successful no-op run.
