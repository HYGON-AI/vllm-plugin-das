# Server integration

This layer contains real OpenAI-compatible server tests.

Current coverage:

- `test_qwen3_protocol_features.py` uses `Qwen3-8B` to verify
  completions, chat/Jinja rendering, reasoning and logprobs, JSON mode,
  JSON Schema, EBNF grammar, named function calls, Anthropic Messages,
  streaming, seeded top-k/top-p sampling, Prometheus metrics, request-length
  rejection, truncation, and `ignore_eos`.
- `test_qwen25_server_smoke.py` verifies that `Qwen2.5-1.5B-Instruct`
  starts as an OpenAI-compatible chat service.
- `test_qwen3_pooling_server.py` starts Qwen3 embedding and reranking models
  with the pooling runner, and verifies `/v1/embeddings`, `/score`, and
  `/rerank` responses.
- `test_evalscope_qwen3_8b_gsm8k.py` starts a single-HCU, eager-mode
  `Qwen3-8B` server and runs a 100-sample EvalScope GSM8K accuracy test.
- `test_evalscope_qwen35_9b_gsm8k.py` starts a single-HCU, eager-mode
  `Qwen3.5-9B` server and checks EvalScope GSM8K Pass@1 on 100 samples.
- `test_evalscope_qwen3_vl_8b_mmmu.py` starts a single-HCU, eager-mode
  `Qwen3-VL-8B-Instruct` server and checks EvalScope MMMU multimodal accuracy.
- `test_evalscope_deepseek_r1_gsm8k.py` starts `vllm serve` for
  DeepSeek-R1 Channel-FP8 W8A8 with TP=8, waits for `/health`, then runs
  EvalScope on 100 GSM8K samples through the OpenAI API.
- `test_evalscope_glm52_pcp_humaneval.py` checks the collection-safe
  GLM-5.2 model-runner-v2 TP=4, PCP=2, EP, eager, Triton-MoE launch contract,
  then runs 32 deterministic HumanEval samples through the OpenAI API and
  requires `mean_acc >= 0.90`.
- `test_evalscope_deepseek_v4_dspark_humaneval.py` defines TP8+DSpark and
  DP8+EP8+DSpark profiles for both Channel-FP8 and Channel-INT8 checkpoints on
  the first 32 ModelScope HumanEval samples. The DP profile exposes only
  `--all2all-backend deepep_auto`; PCP, P/D
  disaggregation, a public MoE backend, and separate HT/LL switches are
  excluded. Acceptance requires 32 predictions, 32 reviews, and exact `1.0`
  scores for both HumanEval metrics.
- `test_evalscope_deepseek_v4_dspark_mooncake_pd.py` adds the isolated
  4-prefill-card + 4-decode-card Mooncake topology for the same FP8 and INT8
  checkpoints. It starts and stops only its own P, D, and proxy process trees,
  runs HumanEval-32 through the proxy, and requires positive Mooncake transfer,
  DeepEP/DeepGEMM HT+LL, and DSpark metrics evidence.

All GSM8K cases use the first 100 samples without shuffling and require
`mean_acc >= 0.95`, with exactly 100 predictions, reviews, and reported samples.

The Qwen3-8B accuracy test needs one local HCU device, the checkpoint at
`/models/llm-models/qwen3/Qwen3-8B`, `vllm`, and `evalscope`. Select it with
`-k qwen3_8b_gsm8k_evalscope_server`.

The Qwen3.5-9B and Qwen3-VL-8B accuracy tests are selected with
`-k qwen35_9b_gsm8k_evalscope_server` and
`-k qwen3_vl_8b_mmmu_evalscope_server`.

The protocol suite runs two server configurations sequentially on one device.
The tool and reasoning tests use the Qwen3 parsers. The raw EBNF completions
run without those parsers and must return `HCU` even when the prompt asks
for `XYZ`.

Run the protocol coverage with:

```bash
python tools/run_patch_tests.py --suite model -- -k qwen3_protocol
```

Set `VLLM_HCU_PROTOCOL_MODEL` to override the default `qwen3/Qwen3-8B`
checkpoint. Server output is stored under
`/tmp/vllm-hcu-integration/logs` unless
`VLLM_HCU_INTEGRATION_LOG_DIR` is set.

The DeepSeek-R1 test needs eight local HCU devices, the local model path,
`vllm`, and `evalscope`. It is marked `hcu`, `model`, `multi_hcu`,
`hcu_count(8)`, `slow`, `nightly`, and `external_service("evalscope")`, so it
is excluded from `integration-smoke`.

The GLM-5.2 acceptance server defaults to
`/models/GLM-5___1-Channel-FP8-w8a8`; override it with
`VLLM_HCU_GLM52_MODEL`. The EvalScope configuration itself can be replaced
with `VLLM_HCU_GLM52_HUMANEVAL_CONFIG`. It requires eight HCU devices and
EvalScope, and intentionally uses model-runner v2 with `TP=4`, `PCP=2`, EP,
eager execution, and the Triton MoE backend.

The DeepSeek-V4 acceptance server defaults to
`/models/DeepSeek-V4-Flash-0731-Channel-FP8-w8a8`; override it with
`VLLM_HCU_DEEPSEEK_V4_FLASH_0731_MODEL`. Override the profiled YAML with
`VLLM_HCU_DEEPSEEK_V4_DSPARK_HUMANEVAL_CONFIG`.

The Channel-INT8 acceptance profile defaults to
`/models/DeepSeek-V4-Flash-0731-Channel-INT8-w8a8`; override it with
`VLLM_HCU_DEEPSEEK_V4_FLASH_0731_INT8_MODEL`. Override its profiled YAML with
`VLLM_HCU_DEEPSEEK_V4_INT8_DSPARK_HUMANEVAL_CONFIG`.

The P/D profiles use those same model override variables. Override their
shared YAML with `VLLM_HCU_DEEPSEEK_V4_DSPARK_MOONCAKE_PD_CONFIG` and point
`VLLM_V0251_SOURCE_ROOT` at the vLLM source tree that contains the official
Mooncake proxy. See
`docs/deepseek_v4_flash_0731_dspark_mooncake_pd_validation.md` for the exact P,
D, proxy, curl, and pytest commands.

## Qwen3-32B FlashAttention batch invariance on gfx936

The v0.28.1 published-image check runs the DTK2610 FlashAttention regression
with the image's installed packages. It uses two gfx936 cards for TP2 and
a local Qwen3-32B BF16 checkpoint. Set the repository variable
`HCU_CI_MODEL_ROOT` if the checkpoint is outside the default model roots.

The operator check requires the installed FlashAttention wheel to report BI
as enabled after import. The server test also checks the plugin's BI switch
before startup. Set both switches before Python imports FlashAttention.

To reproduce inside the image, run these commands from the repository root.

```bash
export FA_BATCH_INVARIANCE_ENABLE=1 VLLM_BATCH_INVARIANT=1
export VLLM_KV_CACHE_LAYOUT=HND VLLM_USE_NN=0
export VLLM_HCU_QWEN3_32B_MODEL=/models/llm-models/qwen3/Qwen3-32B
python3 -I tests/integration/server/repro_public.py --sweep --check
python3 -I .github/scripts/hcu_ci/run_release_wheel_tests.py \
  --repository "$PWD" --artifact-root /tmp/qwen3-fa-results --mode qwen3-fa
```

- **Operator**. The standalone script calls `flash_attn_varlen_func` with
  BHSD pages, 32 query heads, 4 KV heads and head dimension 128. For each
  cache dtype it compares the first request's BF16 output bits with BS1
  over 10 lengths, 8 other decode batch sizes and mixed queries [1,72,72,72].
  Additional decode and mixed controls move the target to slot 2 with
  distinct neighbouring Q/K/V data. The mixed target starts at query row 144.
  CI repeats the sweep in a new process and compares all 260 output hashes,
  including BS1 and repeat controls. The operator test needs no model.
- **Server**. Each KV dtype (BF16 via auto, FP8 E5M2) runs independently
  with FLASH_ATTN, HND, TP2, prefix caching, seed 42 and greedy generation.
  Each round has 31 HTTP calls and 88 completions. Each request ignores EOS
  and sets both token limits to 256 to keep the decode length fixed. Check
  12/12 matched single versus four-prompt pairs in each round and 88/88
  corresponding outputs across rounds, including slot rotations and repeated
  prompts. All 88 outputs in each round must also match the first default
  singleton for their prompt. Repeated default singletons must hit the cache.
  The second round sets one unique cache salt per HTTP call and requires
  zero cache hits for every singleton.
  Prompts in the same call may still reuse cache. Compare token IDs, text,
  raw logprobs (numeric equality and FP32 bits), finish and stop reasons.
  A four-prompt call does not guarantee a specific internal scheduler batch.
  If a request or cache check fails, the per-dtype JSON report records the
  failing round, case and check. See the pytest log for the full exception.

## Runtime requirements for BI on gfx936

The reference wheel is flash-attn 2.8.4+dtk2610.torch2110.2612211255.g6bcb82.
Start a new process after setting both BI flags. The FA module reads its
switch at import time. In the standard varlen backend, 64-token HND pages
with 32 BF16 query heads, 4 KV heads and D128 use the public FA entry point
for supported causal BF16 and E5M2 calls. This keeps the original KV pages
and scale handling for the vendor BI path. Other geometries and calls
requesting LSE keep their existing dispatch.

With vLLM BI enabled, the worker also adjusts Core's fallback BF16 persistent
GEMM tile (128 x 128 x 64) from three stages to two on gfx936. The three-stage
kernel requested 96 KiB of shared memory, exceeding the 64 KiB limit.
Core's tuned entries take priority. No Core file edit or command-line
`num_stages` override is needed. Keep the tested `VLLM_USE_NN=0` setting.
