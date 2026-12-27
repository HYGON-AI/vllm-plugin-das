# Hy4.1 Flash DFly7 on HCU

Use the HCU vLLM 0.36.0 wheel for ordinary target inference. The Flash
checkpoints with `dfly_mtp_fusion=fuse012` and logit correction need the
[upstream DFly change](https://github.com/vllm-project/vllm/pull/77374).
The original 0.36.0 draft implementation only supports slot0. Installing
the plugin alone cannot add the missing draft algorithm.

## Prepare an isolated copy

These commands are for a fresh virtual environment containing the HCU
0.36.0 wheel, the matching Adapter and this Plugin. Keep the original
installation intact. Download the upstream diff on a connected machine
using GitHub CLI. The recorded upstream merge is
`a8a0566cc6225723bf522cc023754ee02259dda3`. Only runtime files are
included. One unchanged line of context is absent in 0.36.0. The checksum
guards against a changed or incomplete download.

```bash
gh api 'repos/vllm-project/vllm/pulls/77374/files?per_page=100' > upstream-77374.json
python - <<'PY'
import hashlib
import json
from pathlib import Path

chunks = []
for item in json.loads(Path("upstream-77374.json").read_text()):
    name = item["filename"]
    if name.startswith("vllm/"):
        chunks.append(f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n{item['patch']}\n")
data = "".join(chunks).replace(
    "@@ -201,11 +318,12 @@ class HYV4DFlySpeculatorConfig(DFlySpeculatorConfig):\n"
    "     supports_adaptive_verification = True\n",
    "@@ -202,10 +319,11 @@\n",
).encode()
if hashlib.sha256(data).hexdigest() != "7ce28fdfd018141e71c5b4ec423e8602cc5becdcc13a3d2ad3dc7866eefd82a9":
    raise SystemExit("unexpected upstream diff")
Path("hy41-dfly-77374.patch").write_bytes(data)
PY
```

Transfer the patch to the isolated HCU environment. Run outside a source
checkout. The checks below require a private installation in a virtual
environment. Do not patch a shared installation or apply twice.

```bash
patch_file="$(realpath hy41-dfly-77374.patch)"
site_dir="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
test -n "$VIRTUAL_ENV" && test "$(realpath "$site_dir/vllm")" = "$(realpath "$VIRTUAL_ENV")/lib/$(python -c 'import sys; print("python%d.%d" % sys.version_info[:2])')/site-packages/vllm" || exit 1
cd "$site_dir" || exit 1
echo "7ce28fdfd018141e71c5b4ec423e8602cc5becdcc13a3d2ad3dc7866eefd82a9  $patch_file" | sha256sum -c - || exit 1
git apply --check "$patch_file" && git apply "$patch_file"
```

## Verify the default graph policy on eight gfx938 cards

Run one service at a time in the isolated environment. Use a fresh log
for each combination of W4A8 or W8A8 and Python or Rust. Start from the
matching Adapter checkout so Rust can import the graph observer. Set
`model` and `alias` for one checkpoint in the same terminal as the service.

```bash
model=/llm-models-qua/Hy4.1-flash/Hy4.1-flash-Channel-INT4-w4a8
alias=hy41-w4
```

For W8A8 use these values.

```bash
model=/llm-models-qua/Hy4.1-flash/Hy4.1-flash-Channel-INT8-w8a8
alias=hy41-w8
```

Python frontend

```bash
VLLM_USE_RUST_FRONTEND=0 vllm serve "$model" --served-model-name "$alias" \
  --host 127.0.0.1 --port 24825 -tp 8 --enable-expert-parallel --language-model-only \
  --reasoning-parser hy_v4 --enable-auto-tool-choice --tool-call-parser hy_v4 \
  --max-model-len 32768 --max-num-seqs 32 --max-num-batched-tokens 2048 \
  --cudagraph-metrics --attention-backend FLASHMLA_SPARSE \
  --speculative-config '{"method":"dfly","num_speculative_tokens":7}' \
  >"$alias-python.log" 2>&1
```

Rust frontend

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" VLLM_USE_RUST_FRONTEND=1 \
  vllm serve "$model" --served-model-name "$alias" \
  --host 127.0.0.1 --port 24820 -tp 8 --enable-expert-parallel --language-model-only \
  --reasoning-parser hy_v4 --tool-call-parser hy_v4 \
  --max-model-len 32768 --max-num-seqs 32 --max-num-batched-tokens 2048 \
  --cudagraph-metrics --attention-backend FLASHMLA_SPARSE \
  --speculative-config '{"method":"dfly","num_speculative_tokens":7}' \
  --worker-extension-cls tools.vllm_graph_worker.GraphDispatchWorker \
  >"$alias-rust.log" 2>&1
```

The frontend setting pins each test arm. Leave it unset for normal
automatic selection. Confirm BF16 compute, `fusion=fuse012` and logit
correction on all ranks. Keep the default capture sizes. Complete the
arithmetic and automatic tool probes first, then wait for idle engines.
Save the server log and metrics immediately before and after the isolated
EvalScope HumanEval 0–31 run. Use the matching Adapter's
`tools.vllm_evalscope` with `--expected-frontend python` or
`--expected-frontend rust`, `--verify-chat-window` and
`--expected-graph-mode FULL_AND_PIECEWISE`. Require real dispatches of
both modes in that window and record NONE separately. TP8+EP uses one
decode engine. Check the metrics with `--expected-decode-engines 1`,
`--require-active-decode-engines`, `--draft-width 7` and
`--require-all-draft-positions`. Keep four independent reports.

## Optional four-card capture-size experiment

This run overrides the capture buckets. Keep it separate from the
eight-card default graph qualification above.

Use a new log per run. Select one checkpoint. W8A8 can use the official
`--engram-config '{"cpu_offload":false}' --kv-cache-memory-bytes 2147483648`
when two groups share a host and pinned memory is constrained. Recheck
memory after changing any budget.

```bash
model=/llm-models-qua/Hy4.1-flash/Hy4.1-flash-Channel-INT4-w4a8
vllm serve "$model" -tp 4 --enable-expert-parallel --language-model-only \
  --attention-backend FLASHMLA_SPARSE --reasoning-parser hy_v4 \
  --enable-auto-tool-choice --tool-call-parser hy_v4 \
  --speculative-config '{"method":"dfly","num_speculative_tokens":7}' \
  --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 2048 \
  --kv-cache-memory-bytes 4294967296 --cudagraph-metrics \
  --compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,4,8,64,256,512]}'
```

Verify all ranks report `fusion=fuse012`, `logit_correction=True` and
seven draft positions. Snapshot `/metrics` before and after the same
requests. Require nonzero proposed and accepted deltas. Check FULL and
PIECEWISE dispatches separately. The arithmetic and tool probes must
finish before the isolated 32-request EvalScope window starts. Do not
count probes in the score or use the target-only score as DFly evidence.
