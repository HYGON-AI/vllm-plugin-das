# Mooncake proxy cancellation experiment

This opt-in patch targets vLLM commit `5f1df80d3663a236c4b30d0948dca6f83619f227` and the Python 3.12 serving environment. It follows the paired request lifetime idea in the HY4 inference cookbook at `9a80d7831700d82e3963c46855182a6adb357e04`.

A disconnected producer can raise a read error while the decoder waits for KV. The original proxy started a detached producer task. This variant starts both requests together, observes a failed producer while reading the first decoder bytes, and closes outstanding work when the consumer exits. After the producer succeeds, the remaining chunks are forwarded directly. The error log includes the request ID and exception class. The proxy preserves the original timeout settings and sends no retries.

The patch aims to terminate a broken stream promptly. The client can still receive a failed request. Once the response headers have gone out, an exception can truncate the response. The patch cannot guarantee that server-side work is cancelled, prevent transport errors, or demonstrate throughput gains on its own.

## Reproduce the CPU checks

From the plugin repository, point `VLLM_TREE` at a separate checkout of the pinned vLLM revision. Use the same HTTPX, FastAPI, Starlette and AnyIO versions as the service. These tests use mock transports.

```bash
source_file=examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py
patch_file="$PWD/experiments/hy4_pd_proxy/owned_stream.patch"
test "$(git -C "$VLLM_TREE" rev-parse HEAD)" = 5f1df80d3663a236c4b30d0948dca6f83619f227 || exit 1
git -C "$VLLM_TREE" apply --check "$patch_file" && git -C "$VLLM_TREE" apply "$patch_file" || exit 1
export HY4_PD_PROXY_PATH="$VLLM_TREE/$source_file"
python3 -m pytest -q experiments/hy4_pd_proxy/test_owned_stream.py tests/vllm033/test_hy4_standard_pd_proxy.py
```

Before serving customer traffic, evaluate the candidate on a separate proxy. Validate native transfers, disconnects and error reporting, then compare the unmodified and patched arms with identical requests and full-length outputs. Preserve the original proxy for rollback.
