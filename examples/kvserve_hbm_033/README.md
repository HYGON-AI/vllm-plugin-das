# KVServe INT4 pages in HBM (experimental, vLLM 0.33)

This example measures capacity and decode cost separately on one gfx936 device.
It does not install an attention override in the plugin wheel. The server runs
from a private copy built by prepare.sh. No CPU/SSD KV, Mooncake or P/D split.
Use a dedicated loopback server: the client resets the prefix cache between batches.

## Layout and limits

Use the supplied Qwen3-32B W8A8 profile only: TP1, 64 serialized layers, LBHNC,
8 KV heads, head size 128, block size 64, E5M2 FLASH_ATTN, one worker/device.
There is one shared staging workspace. Do not use concurrent model execution,
other page layouts or multiple models per worker. Start a new process to change formats.

* fp8: unmodified plugin, 18 GiB of KV (2,304 pages, 147,456 tokens).
* g128: KVServe paged symmetric INT4 with FP32 scale per 128 elements.
* mix: KVServe P0 signed Hadamard + MixHQ and P1 bit packing. Each group
  uses two BF16 metadata values. Its codes are not interchangeable with g128.

The compressed arena has 3,584 pages (229,376 tokens). Each layer stores
65,536 packed bytes and 4,096 metadata bytes per page. The arena alone is
14.875 GiB; including the explicit workspace it is 16.42 GiB for g128 or
17.75 GiB for mix. The 18 GiB limit excludes weights, Graphs and general
framework memory. The smaller compressed --kv-cache-memory-bytes reserves
space for staging outside the Core arena.

On write, reuse the E5M2 cache writer and gather only the updated slots.
On read, deduplicate shared physical pages, restore the history into a single
layer of dense E5M2 and call the existing attention implementation. The dense
restore still runs on every layer at every decode step. For mix the unpack
work is sized for the captured table, even if some slots are inactive.

## Reproduce

Use the normal vLLM 0.33 HCU environment with the Adapter and Plugin installed,
DTK hipcc, PyTorch HIP, Triton and aiohttp. From the root of this branch:

~~~bash
export EX="$PWD/examples/kvserve_hbm_033"
export RUN=$(mktemp -d /tmp/kvserve-hbm.XXXXXXXX)
cd "$RUN"
git clone https://github.com/HYGON-AI/KVServe-das.git kv
git -C kv checkout --detach 268776dd0abd82682400d205b8829df0b1b3fdf2
export KVSERVE_SRC="$RUN/kv"
export HIP_VISIBLE_DEVICES=7 CUDA_VISIBLE_DEVICES=7 PYTORCH_ROCM_ARCH=gfx936
bash "$EX/prepare.sh"
for fmt in g128 mix; do
  PYTHONPATH="$RUN/plugin" KVSERVE_HCU_NATIVE_DIR="$RUN/native" python "$EX/check.py" "$fmt"
done
~~~

Use an idle device and port. In that directory run each arm sequentially, stopping
the previous server first. The full vllm serve command is in [serve.sh](serve.sh).

~~~bash
set -eu
run_arm() (
  arm=$1
  bash "$EX/serve.sh" "$arm" 7 49586 >"$arm.log" 2>&1 &
  server=$!
  trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
  python -u "$EX/bench.py" "$arm" 49586
)
run_arm fp8
run_arm g128
# Optional slower P0/P1 codec:
run_arm mix
~~~

The client warms BS1 and BS4, then sends 12 independent cold prompts of
16,384 tokens each, forcing 1,024 output tokens. It checks usage, local
compute and zero external transfers. The JSONL records completion, interval
overlap, wall time, output tokens/s, median TTFT, P95 TTFT and median TPOT
(latencies in ms). Peak running and waiting are independent maxima.

Each complete request needs 272 pages; BS12 requires 3,264. FP8 can finish
all 12 by queuing. Count that wait in wall time. A positive overlap_s means
all 12 requests produced tokens during overlapping intervals. Neither this
benchmark nor the page replay check measures model accuracy.
