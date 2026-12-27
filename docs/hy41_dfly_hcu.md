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

## Run one service per four allocated gfx938 cards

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
