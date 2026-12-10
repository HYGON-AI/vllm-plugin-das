# DSV4.1 P-sampled first token with Layer Split Mooncake

First-token handoff is enabled by default for eligible requests sent
through the first-token Router. Install the updated DAS adapter extension
on P and D and keep the vLLM V2 model runner enabled.

Use `HcuLayerSplitMooncakeConnector` from
`hcu_vllm_das.mooncake_layer_split` on both P and D. Set P to `kv_producer` and
D to `kv_consumer`. The D connector uses PCP1 with Layer Split disabled. Use
compatible cache layouts and the same DSpark context-transfer setting on the
two servers.

Run the separately deployed first-token Router inside the container. The example uses
the shared PD scripts directory mounted under `/workspace`.

```bash
python -u /workspace/dsv41_w4a8_heads_20261127/pd_overlap/first_token_router/pd_proxy.py \
    --prefill http://P:6541 29019 \
    --decode http://D:8020 \
    --host 127.0.0.1 --port 10470
```

The feature covers single-prompt, single-choice streaming `/v1/completions`
with explicit `max_tokens`. Other request forms use the base path. This
includes chat, nonstreaming requests, explicit seeds with stochastic sampling,
logprobs, weight-version tracking, string stops and structured outputs.
The Router rejects multi-prompt, multi-choice and beam-search requests with
HTTP 400. Each PD exchange currently owns one KV transfer.

When `OPENAI_API_KEY` is set on the Router, clients must send
`Authorization: Bearer <key>` for both completion endpoints. The Router
uses the same configured key for upstream API calls, including Decode's
`/v1/models` and the smoke model readiness probe.

The Router checks the requested output budget against Decode's advertised
context length and sends a one-token request to Prefill. It checks explicit
model names using Decode's model list and its native adapter resolver.
Prefill applies Decode's prompt truncation and checks its own prompt capacity
before sampling. Decode receives the same prompt tokens and the original
output budget. Prefill bootstrap polling updates routing after a restart.
Seeded pulls and release notifications use the producing engine ID returned
by Prefill, including when the server restarts between routing and delivery.

P computes the original N prompt tokens and samples one output token. The
Router sends that token immediately as SSE. D pulls the N-token context and
consumes the token as its next input, with the first token already counted
in its output history. This preserves D's prompt boundary, token budget,
incremental text state and position numbering. A one-token request completes
on the P token and uses an asynchronous release notification to free P's
retained cache. D applies the native output budget before scheduling. If the
context or server limit leaves room for one token, the response ends on the P
token and uses the same release notification. The legacy path preserves its
original N-1 context boundary.

For a legacy request with explicit prompt truncation, the Router asks the
selected D frontend to render the request before reserving KV. P receives the
resulting token IDs. D checks its rendered prompt against the same IDs before
scheduling and retains the original request for echo and chat formatting.
This path supports a single text or token-ID engine input. It returns a
parameter error for truncated inputs requiring embeddings or multimodal data.
Legacy P requests also carry the selected engine ID. If P restarted since
discovery, it returns HTTP 409 before allocation. The next bootstrap refresh
makes the replacement instance available.

Deploy matching Router and D plugin versions for rejection cleanup. When
vLLM submits a rejected transfer to the connector, D acknowledges that
transfer ID in an internal HTTP response header. The Router forwards D's
error to the client. If D rejected the request before submitting cleanup,
or the Router could not open a connection to D, the legacy path waits for
a successful P response and sends a release for the same transfer ID.
This also applies with first-token streaming disabled.

For a seeded decode stream, the Router takes responsibility for releasing P's
blocks if D finishes the request before allocating its KV pages. This includes
an EngineCore pause after HTTP 200 and a disconnect before the first decoder
acknowledgement. The release uses a pre-aborted engine request, which a paused
D can accept. A native HTTP rejection uses its own cleanup notification and
the response header described above. If the Router process exits before it
submits its release, the producer connector's normal block timeout applies.
The Router gives abandoned Prefill requests and background cleanup up to
`--kv-cleanup-timeout` seconds (60 by default). If that deadline expires,
the producer connector remains responsible for its ordinary KV timeout.

Deploy the matching P plugin as well. For the seeded path each P owner
registers the transfer before its forward. A full prefix hit on D and a
Router retry can both send an empty notification. Each owner releases its
live allocation once, after the local KV writes and any active transfer
finish. An empty notification that arrives before local registration records
a release intent for the connector abort timeout. Registration consumes the
intent and releases the pages when publication is complete. Each owner holds
up to 8192 such intents. At capacity it rejects new unknown IDs and preserves
previously acknowledged intents. A late request for data from a retired
allocation returns a transfer error.

The first SSE event carries `hcu_first_token` with its version, token ID and
prompt length. The load generator can record TTFT on that event even if the
token's text is empty. Record the time between the first and second generated
tokens separately. To run the same workload through the legacy path for
comparison or rollback, start the Router with
`VLLM_HCU_MOONCAKE_FIRST_TOKEN=0`.

## Same-node smoke test with four cards per role

Use the existing eight-card test container and the historical `pd_overlap`
launch files. The NMZ30 defaults are P GPUs 0-3 (PCP4/EP4), D GPUs 4-7
(DP4/EP4), RDMA 12.12.12.30 on ens30f1np1/mlx5_1, and ports
16541 (P), 18020 (D), 28998 (bootstrap), and 10470 (Router). The runner reuses
`serve_pd.sh` for both roles and starts the standalone Router. Keep the
checkpoint and the matching EP4 expert map mounted at the paths expected by
that launcher.

From the new Plugin checkout inside the container:

```bash
python -m pip install --no-deps -e adapter_extension
python tools/smoke_dsv41_pd_first_token.py run --plan
python tools/smoke_dsv41_pd_first_token.py run --output /workspace/pd_first_token_smoke
```

Use `--router-script` to select a different deployed Router path. Use `--pd-scripts`
and `--expert-map` when those files are mounted elsewhere.
Use `probe --router-url http://127.0.0.1:10470` to test a stack started
separately. The smoke sends streaming requests with output limits 1, 2 and
16. It checks the P marker and Token ID, the continued stream, final usage
and finish reason, and records first-token and first-to-second-token times.
`run` saves the P, D and Router logs plus `result.json` and shuts down its
service processes. Model accuracy and latency percentiles are evaluated
in separate runs.

The standalone Router incorporates the Mooncake proxy used in the prior PD
smoke tests. The protocol is adapted from [the Mooncake first-token implementation](https://github.com/guanyu1998/vllm-plugin-das/commit/1824d05fa340875252209e27bf18ec243d70352b)
and [the empty-text TTFT marker](https://github.com/guanyu1998/vllm-plugin-das/commit/8caed89323d1a1f3e8990fc226d769236df09070).
