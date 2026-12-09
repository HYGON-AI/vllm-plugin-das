# Qwen4 GPTQ compressed-tensors W4A8

Verified on 2026-12-09 with vLLM `0.33.0+dtk2610.torch2130.2611101131.g7364da` on nmz30, container
`lwc-qwen4w4a8-test-2610`, physical GPU3 / API port8001.

Checkpoint: `/model_fast/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors`. It contains 62 safetensors shards,
63109038400 bytes. Routed experts are symmetric static
channel INT4 with dynamic symmetric token INT8 activations. Other Linear
layers retain the serialized INT8 or BF16 policy, including ignored router,
attention output, norms, head and MTP fusion projections. PLE tables remain
BF16 on the GPU. Only the independent DAS plugin is changed.

## Serialization and runtime

The plugin registers `hcu_qwen4_ct_w4a8` through the public quantization
registry. Automatic admission requires Qwen4 main/MTP model types, ROCm
and the compressed-tensors pack-quantized channel-INT4/token-INT8 schema.
Unrelated models and explicit alternative quantization methods are not
selected. Expert construction requires uniform schemas and TP1/EP1;
inherited native provider checks reject unsupported topology/activation.

CT stores eight offset-binary INT4 values, low nibble first, in INT32.
The loader reorders nibbles and removes the offset in packed byte storage,
retaining every integer. CT channel scales are exactly converted into the
reused provider's /16 serialization domain; its existing x16 preparation
restores the original scales without rounding loss. No offline checkpoint
rewrite, dequantized expert weight expansion, or re-quantization is used.

Exact per-expert packed-weight/scale/shape mappings are attached to the
owned layer, retaining Core's native gate/up/down loading decisions.
All expert shape metadata and inherited weight/scale coverage are checked
before native AITER moe_c/Marlin preparation. Post-load updates require
a worker restart. The Core CPU-only CT W4A8 expert selector is bypassed
only by this owned Qwen4 configuration.

Core 0.33 moves standalone MTP layer 0 to runtime layer 40 and changes its
model type to `qwen4_exp_mtp`. The plugin admits this type and resolves
draft quantization/ignore regexes against checkpoint MTP names, preserving
BF16 fc/router/attention-output projections. Its PLE compatibility hook
defers to the existing plugin CT shard selector, preserving BF16 storage.

## Validation

- 12 actual matrices from target layers 0/19/39 and MTP0: canonical INT4
  integers and dequantized values are bitexact against the installed
  compressed-tensors unpacker; the full signed INT4 range round-trips.
- Native RoutedExperts CPU loading of 18 tensors from two actual experts:
  weights/scales are bitexact, shape metadata and loading coverage are
  complete, and post-load updates are rejected.
- Main/draft registration, layer schemes, BF16 PLE selection and unrelated
  model/explicit-method rejection are checked without GPU kernels.
- Full model loading, native learned MTP2 and FULL decode graph capture
  succeed. Arithmetic and Python function generation smokes pass.
- Worker audit verifies 40 target and 1 draft native packed INT4 methods,
  full 248320 draft vocabulary, GPU BF16 PLE, FP8 E4M3 main KV and FP8
  indexer KV. No forced acceptance or draft vocabulary trimming is enabled.
- Full HumanEval: **155/164 (94.51% pass@1)**,
  zero truncations, 164 response files. Temperature 0, seed 42, thinking off,
  max_tokens 4096, client concurrency 8, serving max_num_seqs 1, 16K context.
  Functional evaluator and prompts are unchanged from the SlimQuant runs.
  Failed tasks: HumanEval/67, HumanEval/77, HumanEval/108, HumanEval/115, HumanEval/127, HumanEval/130, HumanEval/132, HumanEval/140, HumanEval/145.
- AST and git diff checks pass. All 2993 installed vLLM Python
  files, the private native library and the HumanEval runner retain their
  recorded SHA256. The original plugin directory is untouched.

No serving TPS benchmark was run for this loading/accuracy change.
The previous SlimQuant accuracy was 154/164; weight format, quantized
weights and PLE storage differ, so score changes are not attributed to
the packing adapter alone.

## Reproduction and artifacts

Run: `/pod/workspace/qwen4/logs/w4a8-gptq-ct/20261209-135619`. Configuration, argv and environment are in `service.json`;
runtime/quantization/PLE audits, source manifests and all HumanEval raw
responses, samples and functional results are preserved there.
Validation scripts and format/loader reports live in `/pod/workspace/qwen4/experiments/w4a8-gptq-ct-20261209`.

Use `python3 /pod/workspace/qwen4/experiments/w4a8-gptq-ct-20261209/start_service.py` only with this task's GPU3/8001 free;
then `python3 /pod/workspace/qwen4/experiments/w4a8-gptq-ct-20261209/evaluate.py` runs readiness, generation smokes and the
full 164 evaluation serially. The launcher retains the existing tokenizer
compatibility directory: vocabulary, tokenizer Python sources, chat template,
added-token definitions and EOS token match this checkpoint. Its metadata
normalization is recorded separately from the source checkpoint.

The verified launcher uses GPU memory utilization 0.60 because the checkpoint
has about 40.96 GB of BF16 PLE tables. No new environment knobs are introduced.
The service alias is `Qwen4-35B-A3B-GPTQ-W4A8`. Stop only the PID group recorded
in this experiment's `active-service.json`; other GPU services are outside
this task. Changes are committed locally without a push.
