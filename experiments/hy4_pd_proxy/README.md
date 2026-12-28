# Mooncake proxy cancellation experiment

The wrapper `serve_pd_fresh_20261218.py` verifies the SHA256 of `phase4_proxy_fresh_20261218_v1/mooncake_connector_proxy.py` before startup. The current digest is `eeb6a29c9c9b8b92a71eb886b35ea98793f74025d3f33c8613863f929fc8ae50`. Use the usual `--host`, `--port`, repeated `--prefill URL BOOTSTRAP_PORT`, and `--decode URL` arguments.

Long token prompts are validated and forwarded as raw JSON using the vLLM environment's msgspec package. Only the coordinator's other fields are converted to Python objects. Check the forwarded P and D payloads, rank and transfer IDs, streaming mode and wrapper digest with `python3 -m pytest -q experiments/hy4_pd_proxy/test_proxy_request_fields.py`.

The 2026-12-21 proxy and matching wrapper can be retrieved together from commit `4c69831e`. That proxy had SHA256 `eb5ece79778d7d57a97bd78cef1dcabec290efb775cb418d682db3e36a3c23b3`. Its qualification covered 44 native PD requests and HumanEval32 32/32. The measurements apply only to that revision.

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

## Optional fresh prefill connections

Apply `fresh_prefill_connection.patch` for a separate experiment on the same upstream revision. The patch sets the prefill HTTPX pool's idle connection count to zero and keeps the active connection limit, decoder pool, timeouts and payloads unchanged. It can be used with `owned_stream.patch`. The response handling and socket policy are separate changes. An experiment including both measures the combined behavior.

The experimental arm tests whether reusing idle producer connections contributes to intermittent prefill read errors. It may add TCP setup overhead, and it cannot prevent server-side failures. Do not merge failed requests into successful runs or retry a partial generation.

To test the combined arm after applying the first patch, in the plugin checkout run

```bash
git -C "$VLLM_TREE" apply "$PWD/experiments/hy4_pd_proxy/fresh_prefill_connection.patch"
export HY4_PD_FRESH_PROXY_PATH="$HY4_PD_PROXY_PATH"
python3 -m pytest -q experiments/hy4_pd_proxy/test_owned_stream.py experiments/hy4_pd_proxy/test_fresh_prefill_connection.py tests/vllm033/test_hy4_standard_pd_proxy.py
```

The socket test opens a private loopback HTTP/1.1 listener and checks that three sequential producer requests use separate connections while three decoder requests share one.
