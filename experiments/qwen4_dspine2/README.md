# Qwen4-35B-A3B with DSpine2-b8 on HCU

This experiment adds a text-only proposer for the vLLM 0.33 V2 runner.
Run it from this directory. Installing the Plugin alone leaves normal serving unchanged.
Use greedy requests on a private test endpoint. Accuracy and high-concurrency performance
are still under investigation.

## Prepare the draft

Use Python 3.12 and a working HCU Qwen4 environment. The test used gfx936, Core
`0.33.0+das.4816a469e`, Adapter `a4e2d8a5`, Plugin `439eb845` and the W4A8
`Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors` target.
Use the [Tencent checkpoint](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8)
and [Tencent draft implementation](https://github.com/Tencent/DSpine/tree/63d70e56a381c0e11c648a1a57746f9bbdb273a7)
under their respective licenses. Choose a fresh directory outside the repository for
the upstream checkout and weights.

```bash
export TARGET_MODEL=/path/to/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors
export DSPINE2_MODEL=/path/to/Qwen4-35B-A3B-DSpine2-b8
export DSPINE_SRC=/path/to/DSpine
git clone https://github.com/Tencent/DSpine.git "$DSPINE_SRC"
git -C "$DSPINE_SRC" checkout 63d70e56a381c0e11c648a1a57746f9bbdb273a7
hf download tencent/Qwen4-35B-A3B-DSpine2-b8 --revision 52c91fbb36fb9e9e6de6300869b931fd9b18c97e --local-dir "$DSPINE2_MODEL"
python prepare.py "$DSPINE_SRC"
```

Preparation checks source hashes and creates an ignored local Python package once.
It keeps the BF16 draft step, removes the SGLang server entry point, adjusts imports
and handles the missing shared-memory property on HCU. The worker verifies both
checkpoint files it reads before packing weights with the target embedding and head.

## Serve

```bash
python -u serve_dspine.py serve "$TARGET_MODEL" --served-model-name qw4 --host 127.0.0.1 --port 49863 \
 --tokenizer-mode qwen4 --trust-remote-code --language-model-only \
 --tensor-parallel-size 1 --max-model-len 16384 --gpu-memory-utilization 0.94 \
 --mamba-ssm-cache-dtype bfloat16 --attention-backend FLASH_ATTN --block-size 48 --moe-backend aiter \
 --max-num-batched-tokens 8192 --max-num-seqs 16 --safetensors-load-strategy eager \
 --engram-config '{"cpu_offload":true}' --no-enable-prefix-caching \
 --speculative-config '{"method":"custom_class","model":"dbridge.DSpine2","num_speculative_tokens":7}'
```

For the baseline, run the same command with `vllm serve` in place of
`python -u serve_dspine.py serve`, remove `--speculative-config` and
`--block-size 48`, and use port 49862. Run the two modes sequentially.
The target alone used a final page size of 544. The speculative run used 624
for the QSA 12-slot ring. This layout change is included in the comparison.

The launcher intercepts three internal V2 imports in the launcher and spawned
workers. Only the explicit seven-token `dbridge.DSpine2` configuration uses
the alternate admission and speculator. The Qwen4 validator receives a shallow
configuration copy with its supported linear `ngram_gpu` method. The actual
runner uses DSpine2 to propose seven tokens and the target to verify them.
Recheck these hooks against any Core update.

The proposer reads five auxiliary layers, maps sparse QSA selections to physical
slots for five attention layers and selects the accepted GDN state at two layers.
It tracks the last three boundary inputs per request slot. Draft graphs cover
batches 1, 2, 4 and 8. Other sizes run the draft step directly. The target uses
FULL_AND_PIECEWISE. Keep TP1, DP1, BF16 KV and GDN, prefix caching disabled and
at most 16 sequences. Only the shown text configuration has been exercised.
The launcher reserves 3 GiB for draft packing during target memory profiling.

## Verify and measure

Run the HCU probes on an idle device before starting the service.

```bash
python check_dispatch.py
python check_state.py
python probe.py
```

The first check is CPU-only. The state check covers reordered requests, mixed
prefill/decode, partial acceptance, QSA page boundaries and two KV layouts.
The graph probe uses real draft weights and target vocabulary with synthetic
context. It changes inputs between replays and compares token IDs to direct execution.

For each running server, set `port` and `run` accordingly in the client shell.

```bash
port=49863
run=draft
python answers.py "$port" "$run"
python bench.py "$port" "$run"
python bench.py "$port" "${run}8k" long
```

Use `port=49862` and `run=base` for the target alone. Each point warms up
one batch, then measures four requests per concurrency slot at temperature zero
with EOS ignored. The 8K case repeats a synthetic code prefix. TTFT ends at the
first nonempty text chunk. TPOT divides remaining time by output tokens minus one.
The JSON files contain generated text, server metric deltas and client timings.

## Prototype measurements

| Input / output | Concurrency | Target tok/s | DSpine2 tok/s | Target → draft P90 TPOT (ms) | Draft acceptance |
|---|---:|---:|---:|---:|---:|
| ~36 / 256 | 1 | 55.01 | 151.43 | 17.00 → 6.38 | 58.55% |
| ~36 / 256 | 4 | 192.01 | 198.46 | 18.04 → 21.58 | 56.18% |
| ~36 / 256 | 8 | 313.63 | 234.04 | 21.84 → 35.94 | 56.00% |
| 8192 / 1024 | 1 | 35.50 | 61.19 | 17.14 → 6.03 | 67.04% |
| 8192 / 1024 | 4 | 63.87 | 68.20 | 41.55 → 60.69 | 76.49% |

Short results use the second pass. The first speculative pass at concurrency 4
gave 158.35 tok/s. At concurrency 8 both runs regressed. Long results use one pass.
P90 TTFT with speculation was 11.63 s and 46.80 s at concurrency 1 and 4.
The prototype included debug checks on its first two steps. Repeat end-to-end
measurements after packaging before making deployment decisions.

Both modes passed 16/16 sorting prompts at concurrency 1 and 8. Exact code
completion matches between modes were 0/52 short and 0/20 long. Short repeat
matches within each mode were 48/52 for the target and 32/52 with speculation.
The sorting smoke test cannot establish task accuracy. Investigate the first
divergent token and run HumanEval before enabling this outside the experiment.
