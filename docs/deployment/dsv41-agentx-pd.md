# DeepSeek V4.1 prefill indexer memory

On an AgentX PCP8 producer, set the logits budget before starting vLLM.
The tested tuning profile uses 128 MiB per worker. Keep the decode role separate.

~~~bash
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
~~~

For the smaller 32 MiB profile, set the variable to 32 and restart the
producer. Check available device memory and wide Top512 output on the target
system before deploying. This profile does not change the framework default.

## Layer Split compressor projection

The fixed eight-way Split-K interface is limited to 256 input rows, including
replay padding. Larger projections use the original implementation by default.
Set `VLLM_HCU_DSV41_COMPRESSOR_PREFILL=1` on a qualified prefill producer to
enable the separate Adapter prefill API. This requires active prefill pages
and a compatible Adapter. The custom-op master and compressor switches still
apply. The opt-in permits different FP32 accumulation orders with hipBLASLt
or single-stage Triton, including during graph capture. Check identical
prefixes across 256 and 257 rows for projection error, KV bytes and Top512
membership on the deployment hardware before enabling it.

## Async prefill batching with cached prefixes

On a V2 PCP8 Layer Split prefill producer or standalone prefill server with
DP1 and PP1, set `hcu_prefill_batch_wait_ms` in the existing additional
config to bound how long the scheduler can collect requests. The default
is zero. FCFS works without enabling SPF or SLO. Priority scheduling keeps
its original full-prompt estimate and skips FCFS overlap.

For example, with a 32,768-token budget and an 8 ms window, a 65,536-token
prompt with 58,880 cached tokens contributes 6,656 tokens plus any required
replay. With no replay, five such requests fill the budget if they arrive
in time. The last 512 tokens continue in the next step. The scheduler
probes each eligible request at most once per wait window. Core rechecks
the cache when allocating blocks, so eviction can change the actual batch.

For single-output FCFS prefill, a new arrival can also start collection
while one prefill batch is in flight. This requires a plain
`concurrent.futures.Future` that signals completion independently.
The vLLM 0.33 multiprocess executor consumes responses lazily in
`FutureWrapper.result()`, so it skips this overlap and can still collect
requests when the batch queue is empty.

The earlier of the arrival and submission deadlines limits the overlap.
Continuations count toward the budget. Decode, ready results, pending
transfers and capacity limits bypass this overlap. The window bounds the
decision to wait. Engine loop, cache lookup and output delivery can take longer.

Compare step counts, token utilization and TTFT percentiles under the same
arrival pattern. A longer window can increase TTFT at low request rates.

### Optional input block hash reuse

Merge these fields into the existing `--additional-config` object for
single-output asynchronous FCFS prefill on vLLM 0.33.

```json
{
  "hcu_prefill_batch_wait_ms": 8,
  "hcu_prefill_reuse_block_hashes": true
}
```

Reuse is off by default. It requires prefix caching, a positive wait
window, 32- or 64-token hash blocks and zero hash lookahead. The renderer
worker count and the FCFS deadline are unchanged. Only plain text prompts
of at least 8,192 tokens with an explicit nonempty cache salt qualify.
Keep the application's existing isolation policy for salts. Requests from
different clients or salts cannot share the saved block IDs.

The input thread stores one candidate per engine, including token content
for at most 65,536 tokens. It compares consecutive groups of 16 full
blocks exactly. Core computes the remaining hashes and performs normal
KV lookup and allocation. Request retirement, cancellation, collection
and prefix cache reset release the record. On a scope or leading group
change, only the first group is saved until another request matches.
Omit the reuse flag to run the scheduler alone.

### Optional HTTP JSON decoding

Set `"hcu_prefill_fast_json": true` in the same `--additional-config`
object to enable faster parsing on the vLLM 0.33 generation frontend.
This flag is independent of the batch window and block hash reuse.
It defaults to off and requires the Mooncake first-token frontend
extension to be loaded in the API process.

Only the standard FastAPI `POST /v1/completions` route is eligible.
The threshold is 8,192 bytes of JSON body, including options, regardless
of token count. Smaller bodies and decoder errors use Starlette's parser.
FastAPI still selects the content type, checks dependencies and validates
the vLLM request. The per-request JSON cache remains available to endpoints.
Chat routes, custom ASGI wrappers and custom handlers installed with
`request_response()` keep their original handlers. If the standard FastAPI
handler cannot be identified, the optimization is skipped.
To disable this optimization alone, remove the flag and restart the frontend.
