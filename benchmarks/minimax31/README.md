# MiniMax M3.1 Flash on gfx938

See the [qualification results](QUALIFICATION.md) for paired performance,
cache timing, [AIME26 accuracy](QUALIFICATION.md#aime26-accuracy-with-native-blas),
per-task HumanEval changes and unmeasured cases.

The two workloads share an eight-device node. Run one workload at a time.
Use read-only Channel W4A8 target weights and an INT8 DSpark draft. Write
configuration overlays, receipts and compiled artifacts under a new work
directory. The model directories must carry matching producer and consumer
identities. Recreate the identity from the installed wheels, effective config,
weight layout and IPC ABI after changing a dependency. Keep the audited
placement manifest, tokenizer, prompts and frozen client in the local fixture
bundle. Do not commit weights or generated code.

## Build and verify

The qualification environment uses Python 3.12, Ubuntu 22.04 and DTK 26.10.
The reference image build is `20261215-2203`, manifest
`sha256:3ede489814bf2df90e05628e210471fba88cc0e71ab79c2e57d9afe64283d7ef`.

| Component | Source or package in the reference image |
| --- | --- |
| PyTorch | 2.13.0, 2d9a3f, HIP 7.2.26365, C++11 ABI |
| vLLM | 0.33.0, 3e7a4f |
| HCU Adapter | 0.0.1, e8c7ec |
| Plugin | 0.33.0, 6ffcbe before this change |
| FlashMLA | 1.2.0, cabeee before the companion change |
| CUTLASS submodule | 33e45645599f371c2382e67920085498f5905955 |
| DeepEP | 1.1.1, 29cb93 |
| DeepGEMM | 2.1.0, 90a62b |
| LightOp | 0.6.0, dd87c2 |
| Triton | 3.7.0, 16adea |
| Transformers and tokenizers | 5.20.2 and 0.23.3 |
| HumanEval judge | EvalScope 1.9.1 in a separate CPU environment |

Run the following in a fresh copy of the image with the matching
FlashMLA sources. Start at the Plugin repository root. Use clean source
trees to avoid reusing native objects from other builds.

```bash
set -euo pipefail
export BENCH="$PWD/benchmarks/minimax31"
: "${WORK:?absolute path to a new writable run directory}"
: "${FLASH_SRC:?companion FlashMLA checkout}"
mkdir -p "$WORK/dist"
git -C "$FLASH_SRC" submodule update --init --recursive
export MAX_JOBS=4 PYTORCH_NVCC=aicc PYTORCH_ROCM_ARCH=gfx938 FLASH_MLA_OPT=0
export HCU_ADAPTER_HOST=none HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
(cd "$FLASH_SRC" && python setup.py bdist_wheel --dist-dir "$WORK/dist")
python -m pip wheel --no-index --no-deps --no-build-isolation ./adapter_extension -w "$WORK/dist"
sha256sum "$WORK"/dist/*.whl >"$WORK/wheels.sha256"
export PLUGIN_WHEEL="$WORK/builds/plugin/p7/installed"
export FLASH_WHEEL="$WORK/builds/f3/installed"
python -m pip install --no-deps --no-index --target "$PLUGIN_WHEEL" "$WORK"/dist/hcu_vllm_das_plugin-*.whl
python -m pip install --no-deps --no-index --target "$FLASH_WHEEL" "$WORK"/dist/flash_mla-*.whl
export PYTHONPATH="$PLUGIN_WHEEL:$FLASH_WHEEL${PYTHONPATH:+:$PYTHONPATH}"
(cd "$WORK" && python - <<'PY'
import os
from pathlib import Path
import torch, vllm, deepgemm, lightop, hcu_vllm_das, flash_mla.cuda
for m in (torch, vllm, deepgemm, lightop, hcu_vllm_das, flash_mla.cuda):
    print(m.__name__, m.__file__)
for m, key in ((flash_mla.cuda, "FLASH_WHEEL"), (hcu_vllm_das, "PLUGIN_WHEEL")):
    assert Path(m.__file__).resolve().is_relative_to(Path(os.environ[key]).resolve())
for name in ("msa128_paged_prefill", "Verify8PageSelector", "msa128_verify8_spans_int8"):
    assert hasattr(flash_mla.cuda, name)
PY
)
bash "$BENCH/build_decode_ops.sh" "$WORK/builds/package1"
python -m pytest -q --import-mode=importlib tests/vllm033/test_minimax31_{deployment_config,verify_batch,benchmark}_cpu.py
HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 python -m pytest -q --import-mode=importlib \
    "$FLASH_SRC"/tests/msa_test/test_msa128_{paged_prefill,verify}.py
```

The native arena and six HiSparse modules are used only by the offline
driver. The packaged selector, logical-page prefill and mixed-span attention
come from FlashMLA. Qualify the transposed QKV plan on the intended stream
and reselect after changing the driver or BLAS libraries. The gated grouped
GEMMs use the installed DeepGEMM API. Keep native fallbacks when no faster
qualified solution is available.

## Model and benchmark fixtures

Use the approved workload bundle. Its `models/` directory has one trusted
template per role, including the placement, weight contract, tokenizer,
shard index and links to the read-only weights. The template and all its
links must resolve inside the container. Keep the original placement and
review the dependencies before creating new producer identities. The script
refuses to reuse a directory or a changed native decode IPC implementation.

```bash
: "${FIXTURE:?benchmark input root with cases.json and dataset_manifest.json}"
: "${SUITE:?paired replay and judging scripts}"
: "${REFERENCE:?paired measurement and scoring receipts}"
: "${CLIENT:?fixed prefix client and driver sources}"
: "${CLIENT_PYTHON:?CPU benchmark client interpreter}"
: "${INPUT_ROWS:?gzipped prompt arrays for the latency probe}"
for role in prefill decode-target decode-draft; do
    python "$BENCH/prepare_models.py" "$role" "$FIXTURE/models/$role" "$WORK/models"
done
```

## Online prefill

Use a dedicated container with private IPC, 16 GiB shared memory,
unlimited locked memory and access to the local GPU and RDMA devices.
The benchmark enables prefix cache reset on a loopback endpoint. Do not
expose this endpoint on a shared network. Each producer must stay alive
until its consumers exit. Use a fresh socket path in the same namespace.

```bash
export MODEL="$WORK/models/prefill"
# Opt in to the packaged frontend for the clean-wheel run. Unset for the initial sweep.
export VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL=1
export RUN="$WORK/prefill" SOCKET_DIR="$(mktemp -d /tmp/pf.XXXXXXXX)"
export DATASET_MANIFEST="$FIXTURE/dataset_manifest.json"
mkdir "$RUN"
bash "$BENCH/serve.sh" prefill target >"$RUN/producer.log" 2>&1 &
owner=$!
until test -s "$RUN/ready.json"; do kill -0 "$owner"; sleep 2; done
bash "$BENCH/serve.sh" prefill serve >"$RUN/serve.log" 2>&1 &
api=$!
until curl -fsS http://127.0.0.1:18196/health; do kill -0 "$api"; sleep 2; done
python "$BENCH/cache_latency.py" "$INPUT_ROWS" "$RUN" \
    --prefix 131072 --prefix-budget 65536 --suffix-budget 49152 >"$RUN/cache-latency.jsonl"
```

[serve.sh](serve.sh) specifies all CLI arguments and runs the vLLM CLI
after loading the Adapter. PCP8 and EP8 use logical MSA pages, FP8 KV,
`MSA_STAGE1_FP8_KERNEL=v9` and expert alignment 128. The DeepEP runner reads
`additional_config.minimax31.prefill_expert_alignment` once at startup for
both the ordinary 128-expert and static 136-slot HIPC layouts. The default
is 256 rows. The probe uses
gzipped JSON containing a `rows` array of prompt ID arrays. It alternates
the order of cold and cache-hit requests and times the first completion
event for each. Keep these measurements separate from the load sweep.

Use the frozen benchmark client's 53 workloads and 1,347 requests. Keep its
original request order, rates, seed, cache reset and timing implementation.
Each request has 147,456 input tokens and one output token. Serve the
131,072-token prefix in two 65,536-token chunks. Switch the suffix budget
to 49,152 with the supplied budget driver. Confirm the scheduler receipts
and the client checksums before comparing throughput and mean and P95 TTFT.

```bash
export MINIMAX_PREFILL_BUDGET_FILE="$RUN/prefill_admission_budget.txt"
export MINIMAX_PREFILL_SCHEDULER_AUDIT_FILE="$RUN/audit.jsonl"
export MINIMAX_PREFILL_SUFFIX_BUDGET=49152
# The budget driver preserves this file's permissions when changing phases.
(set -C; printf '65536\n' >"$MINIMAX_PREFILL_BUDGET_FILE")
# Stage run_reference_repeated.py with the original fixed-prefix helpers.
python "$CLIENT/prepare_fixed_prefix_client.py" bench "$CLIENT/run_reference_repeated.py" "$RUN/bench.py"
cp "$CLIENT/prefill_prefix_control.py" "$RUN/"
python "$CLIENT/run_prefill_budget_driver.py" "$MINIMAX_PREFILL_BUDGET_FILE" 49152 \
    "$CLIENT_PYTHON" "$RUN/bench.py" --root "$FIXTURE" --output "$RUN/measurement" --port 18196
python "$BENCH/compare.py" prefill "$REFERENCE/official_53/measurement" "$RUN/measurement" --strict
```

Keep `audit.jsonl` alongside each `measurement/` directory, including the
reference. The audit scheduler records the active token budget and request
spans on every nonempty step. The comparator joins these records to
`measurement.json` by the unique cache salt and checks the warmup ID and
steps against `scheduler_budget.json`. Both the reference and candidate must report JSON
`success: true` for each matching request. Every timed request must cover the
16,384-token suffix starting at 131,072 without gaps or overlaps. Each
suffix step must have a 49,152-token budget and stay within it, even when
the scheduler splits a request across steps.

Collect both sides with the same audit scheduler on an isolated server.
Historical prefix-only receipts cannot establish the timed budget. Rerun
such workloads before using them for acceptance.

The client interpreter must have the matching native SGLang benchmark
dependencies and access to the same files. The acceptance setup runs it
in an isolated CPU-only environment.

## Online decode

After releasing prefill, set `ROCSHMEM_ALLOWED_IBV_DEVICES` to the actual
rank-ordered list for the host. Preserve the target and draft manifests
for the duration of the run. The short-request check covers API readiness,
IPC and the served speculative configuration.

```bash
export MODEL="$WORK/models/decode-target" DRAFT="$WORK/models/decode-draft"
export RUN="$WORK/decode" SOCKET_DIR=/tmp/m31m
# The paired replay fixture uses this socket path inside a fresh container.
test ! -e "$SOCKET_DIR"
export CHAT_TEMPLATE="$TARGET_WEIGHTS/chat_template.jinja"
test -s "$CHAT_TEMPLATE"
mkdir "$RUN"
bash "$BENCH/serve.sh" decode target >"$RUN/target.log" 2>&1 &
owner=$!
until test -s "$RUN/target_ready_v1.json"; do kill -0 "$owner"; sleep 2; done
bash "$BENCH/serve.sh" decode draft >"$RUN/draft.log" 2>&1 &
draft=$!
until test -s "$RUN/dual_ready_v2.json"; do kill -0 "$draft"; sleep 2; done
bash "$BENCH/serve.sh" decode serve >"$RUN/serve.log" 2>&1 &
api=$!
until curl -fsS http://127.0.0.1:18921/health; do kill -0 "$api"; sleep 2; done
HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 vllm bench serve \
    --backend openai --base-url http://127.0.0.1:18921 --endpoint /v1/completions \
    --model minimax31-decode --tokenizer "$MODEL" --trust-remote-code --dataset-name random \
    --random-input-len 1024 --random-output-len 128 --random-range-ratio 0.0 \
    --num-prompts 32 --max-concurrency 16 --request-rate inf \
    --save-result --result-dir "$RUN"
```

## Frozen decode and HumanEval

Use the paired Fake PD replay fixtures supplied with the acceptance run.
The driver needs the same NUMA and RDMA mapping as the local rank bootstrap.
Release the HTTP consumer first and keep the verified IPC owners alive.
Measure two rounds with 147,456 input tokens per request, 1,024 generated
tokens and fixed acceptance schedules. Round one learns the expert layout.
Round two resets request state while keeping the layout frozen. BS128 uses
its own original placement receipt. Check both rounds for all eight ranks.
Use `full_batch_output_tps` and mean TPOT for the comparison. The total
duration includes the partially occupied tail and is reported separately.
Keep independent USERPTR histories and the capacity guard. Do not change
the host driver settings.

The expanded replay also supports DP8 global batches 8, 16, 32, 40, and
48 with the FlashMLA Verify8 page selector and the direct-span INT8
attention kernel. These use 1, 2, 4, 5, and 6 real requests per rank,
respectively, with no padding requests. The replay fixture must provide
those cases and size the independent host and device KV pools for each
case. Select `msa_selector="flash_mla"`, `M31_VERIFY8_ATTN_IMPL=direct_spans`,
and `M31_FUSE_ATTN_OUTPUT_QUANT=1` for these sizes.

```bash
# Use a fresh fixture mounted at /m31-run with the prepared protocol under runs/package1.
# The protocol directory contains only Python, the BS128 recipe and qualified plans.
test "$WORK" = /m31-run
test "$SUITE" = "$WORK"
export DECODE_OUTPUT="$SUITE/runs/package1"
test -s "$DECODE_OUTPUT/run_matrix_library.py"
sha256sum -c "$WORK/builds/package1/ops/artifacts.sha256"
for bs in 64 80 96 128 144; do
    bash "$SUITE/scripts/run-packaged.sh" "$bs"
done
python "$BENCH/compare.py" decode "$REFERENCE/decode.json" "$DECODE_OUTPUT" --strict
```

Each decode reference row must include `schedule_sha256` in rank order.
Hash each rank's fixed acceptance list with
`hashlib.sha256(json.dumps(accepted_per_step).encode()).hexdigest()`.
Keep both `repeat1` (dynamic) and `repeat2` (frozen), each with a
`summary.json` and eight rank receipts. Both passes must complete the same
batch, use strict target and draft IPC, match the reference lengths and
replay the reference schedule on every rank. The first pass must record
rebalancing. All ranks must agree on the resulting global layout, which
must remain frozen throughout the second pass. Only the second pass
contributes performance metrics. Report-only mode also validates both passes.

The comparator reconstructs the expected rebalance steps from the window,
interval and longest rank schedule. Every rank must report the same sequence
of steps, placement hashes, generations and movement counts. A changed map
advances the generation by one. A no-op keeps its generation. The last map
and generation must match the frozen pass. The summary reports the maximum
rebalance time across ranks for each step.

The offline driver, frozen request data and CPU judge are external fixtures.
Use their pinned versions. The suite runs in the isolated acceptance workspace.
On its host, set `CONTAINER` to the service container. Run the prefill commands
while its server is up. Run the two decode jobs sequentially with the IPC
owners after the throughput measurements. Preserve each result directory.
Use a fresh workspace for another run.

```bash
# On the host use paths to the corresponding bind sources, including BENCH and REFERENCE.
cd "$SUITE"
mkdir results/prefill-quality
python scripts/humaneval32.py results/prefill-quality reference/tasks.json
bash scripts/score.sh results/prefill-quality 32
python "$BENCH/compare.py" quality "$REFERENCE/score32.json" results/prefill-quality/score --strict || exit 1
for bs in 80 128; do
    bash scripts/quality-packaged.sh "$CONTAINER" "$bs" "quality-bs$bs"
    python "$BENCH/compare.py" quality "$REFERENCE/score$bs.json" "results/quality-bs$bs/score" --batch-size "$bs" --strict || exit 1
done
```

Prefill uses greedy non-thinking chat completions with seed 42, two
concurrent requests and a 4,096-token limit. Require 32 of 32. Decode
uses the thinking prompt fixture, real generated completions and a
16,384-token limit. Require at least 156 of 164 for each batch size.

For both suites, preserve `rendered.json` beside `score/`. The comparator
checks the EvalScope 1.9.1 extractor digest and reproduces its extraction
from each final answer. The scored completion must match the first complete
fenced code block or, if none is found, the entire answer. Whitespace and
trailing newlines must match exactly. Empty or whitespace-only completions
can only be recorded as failures. The comparator never executes completions.

For Decode, pass the expected reference batch with `--batch-size` when
using an exported score without a `batch_size` field. An archived
`score/summary.json` can also supply it through the adjacent run's
`matrix_second.json`. Conflicting labels fail validation. Preserve
`matrix_second.json`, `generated.json`, `rendered.json` and all eight ranks'
`rank<R>.wave<W>.partial.json` files beside the candidate's `score/`
directory. The comparator checks task assignment and generated outputs
for every wave, including empty final ranks. BS80 must yield 80, 80 and 4
tasks. BS128 must yield 128 and 36. The report includes `batch_size` and
`waves`. The 32-task non-thinking run does not use Decode batches.

Execute generated Python only in the disposable CPU judge with networking
disabled, read-only inputs and resource limits. Compare verdicts by task
ID and retain newly failing, recovered and persistently failing IDs. A
performance result passes only if throughput is at least 95% of the
paired reference and each applicable latency is at most 105%.

With `--strict`, a valid comparison prints JSON with `required` and
`qualified` and exits 1 if any workload or the quality gate fails.
Strict quality checks require the full suite for the selected thinking mode.
Omit `--strict` for report-only comparisons. Invalid receipts fail in both modes.

## Native W8A8 projections on gfx938

For the MiniMax M3.1 Flash target, the default `hipblaslt_v1` backend
uses the installed BLAS kernels for each of the following bias-free, TP1
projections. This applies to **every positive local row count** within
the backend's dimension, storage and native plan limits.
M counts rows at the projection boundary, which may differ from the number
of requests. Attention scheduling, supported replay fixtures and graph
capture sizes have their own constraints.

| Projection | K | N |
|---|---:|---:|
| Attention O | 8192 | 6144 |
| Dense Down | 12288 | 6144 |
| Shared Gate/Up | 6144 | 6144 |
| Shared Down | 3072 | 6144 |

At 128 local VERIFY rows the default uses transposed channelwise
hipBLASLt. With shared activation fusion enabled, shared Down calls
LightOp Smooth first and uses transposed hipBLASLt if Smooth declines.
Automatic selection uses tile preferences for M up to 96 only. For
M above 96, including PCP prefill, the plugin queries hipBLASLt for its
default zero-workspace solution and checks the ID against LightOp's
supported plans. Plan enumeration order does not determine the default.
Both automatic paths use LightOp `minimax31_decode_lt.project`, which
checks the native `run_plan` submission status. The heuristic query uses
the hipBLASLt 0.10.0 ABI from DTK 26.10. Missing query or cleanup symbols
and an unrecognized ABI count as plan misses for M above 96. Smaller
shapes use only the basic LightOp plan interface.
Explicit M128 VERIFY bindings retain priority.
If automatic selection finds no plan or no qualified zero-workspace
tile, it warns and uses the MiniMax Triton INT8 kernel with the same scale
order as native BLAS. This kernel takes M as a runtime argument to reuse
the compiled variant across row counts for a given K and N. A failed launch
or invalid explicit plan still raises.
Warm each shape and stream before graph capture. The IPC weight layout,
W4 routed experts and draft recipe are unchanged.

The plugin leaves the installed code objects and library path unchanged.
When upgrading from the experimental patched build, remove any launcher
override pointing `HIPBLASLT_TENSILE_LIBPATH` at the old private copy
and restart the workers. Use the same wheel for preload and consumption.
Rebuild the IPC manifest after changing the loader. The default VERIFY
plan map is empty (`M31_CROSS_VERIFY_LT='{}'`).

The full decode CLI enables `--verify-transpose-int8` in VERIFY mode by
default. For a target projection comparison use
`--no-verify-transpose-int8`, an empty plan map and
`M31_FUSE_ATTN_OUTPUT_QUANT=0`. For the checkpoint loader, select
`hcu_minimax_w8a8_backend=triton` explicitly in the quantization
configuration to compare with the vLLM reference. The shared activation
fusion switch does not choose the GEMM backend.

Some legacy external replays replace every target N6144 kernel after
loading with a local `DirectTriton` class for batches other than 64 and
128. Omit that target `bind_int8_fallback` override when benchmarking
the plugin defaults. Keep the draft recipe unchanged. Check actual
projection calls during capture, since a startup log precedes any such
replacement.

## Optional BS128 VERIFY projections

Use a fresh work directory for each trial. The test uses the same request
trace, maximum output length, rank placement, two passes and judge as the
unconfigured BS128 run. Measure solutions for the current LightOp build and
device before pinning the independent histories. The screen compares with
the deployed native transposed GEMM and includes a rounding-sensitive input.

Only verified plans with a lower median replay time than the deployed kernel
are written to the plan map. Ties and slower alternatives keep the deployed
path for that width and appear as `selected: null` in `screen.json`.

```bash
export PLANS="$WORK/qualified-verify"
HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 python "$BENCH/qualify_projections.py" \
    "$PLANS" --rows 128 --width 6144 --k 8192 6144 --trials 3 --seed 112183
export M31_CROSS_VERIFY_LT="$(cat "$PLANS/verify-lt-m128.json")"
```

In the fresh BS128 driver, pass the selected plans to the model after the
consumer has selected VERIFY kernels and prepared its shared stream. Do this
on each rank before graph capture. Replace the legacy replay hook with this
call and keep all other solver and attention options unchanged.

```python
import json
import os
import torch
from hcu_vllm_das.parallel.minimax31_verify_int8 import bind_verify_plans

plans = {int(k): v for k, v in json.loads(os.environ["M31_CROSS_VERIFY_LT"]).items()}
bound = bind_verify_plans(target, plans, torch.device("cuda", rank),
                          shared_stream=shared_aux_stream)
print("M31_VERIFY_BOUND", rank, bound, flush=True)
```

The stock fixture loader reads `verify-lt-m128.json` from the selected replay
directory. For a fresh replay copy the newly selected file into that directory
and put the comma-separated widths in the recipe's `M31_LT_ROW_MAJOR`. Keep
the rank log and check the module paths on all eight ranks. The historical lt2 and
lt3 recipes use `HCU_MINIMAX31_DECODE_W8A8_FUSED` to control shared
activation fusion. The current launcher keeps the GEMM selection independent. A bound M128 plan for
O or Gate/Up takes priority for that shape. Binding Gate/Up bypasses
the shared activation shortcut so that the selected plan runs. An empty
plan map retains automatic dispatch. The legacy `M31_CROSS_VERIFY_LT`
O projection entry applies only to unbound M128 layers. Other row counts
ignore the map during warmup and execution.

For explicit warmup, keep one projector per replay. Its solution map and
library directory are captured together at bind time. Pass the layer so
warmup can skip plans already prepared by `bind_verify_plans`.

```python
from hcu_vllm_das.parallel.minimax31_decode_ops.verify_output import bind_projector

project = bind_projector()
project.warmup(rows, device, proj=layer.o_proj)
out = project(layer.o_proj, q, scales)
```

The standalone `verify_output.warmup(rows, device, proj=layer.o_proj)`
also returns a callable projector. Use that returned object for execution.
Calling `bind_projector()` again starts a new snapshot.

```bash
# In a new fixture with the driver call above and a fresh output tree.
: "${DECODE_OUTPUT:?prepared replay directory}"
install -m 0644 "$PLANS/verify-lt-m128.json" "$DECODE_OUTPUT/verify-lt-m128.json"
python - "$DECODE_OUTPUT/verify-lt-m128.json" <<'PY'
import json, sys
print(",".join(sorted(json.load(open(sys.argv[1])), key=int, reverse=True)))
PY
# Use the listed widths in the BS128 recipe before launching.
bash "$SUITE/scripts/run-packaged.sh" 128
```

Use the same fresh fixture for `quality-packaged.sh` as in the previous
section. Retain task verdicts and the score summary for each variant.
