# Qwen3.5/3.6 vision framework opt-ins

The independent branch contains no new HIP/Triton kernels and does not replace operator backends, linear layers, quantization, input frames, resolution, or generation rules. Both switches default to off.

- `VLLM_HCU_VISION_POS_EMBED_REUSE=1`: deduplicate equal `(t,h,w)` grids inside a single inference invocation. Call the original interpolation implementation on unique grids, split its result and concatenate in the original order. No cache survives the invocation. Training or enabled autograd uses the original path.
- `VLLM_HCU_VISION_COMPILE_BLOCK=1`: compile the existing `Qwen3_VisionBlock.forward` with PyTorch Inductor, dynamic shapes and explicit BF16 precision-cast emulation. Existing custom-op boundaries remain. The wrapper uses the original forward for CPU, non-BF16, training, autograd, active CUDA graph capture, and compilation already owned by vLLM/an outer compiler. Compiler errors are surfaced rather than silently masking failures.

The tested environment has encoder compilation/encoder graphs disabled in vLLM; this opt-in selectively compiles the vision blocks while keeping the language model's compilation configuration unchanged. Do not simultaneously enable another encoder compilation route for this experiment.

## Preliminary validation

- Portable contract and worker dispatcher tests: 35 passed.
- 27 real vLLM block instances, three token lengths: one shared compiled graph.
- Real checkpoint: all 333 vision parameters loaded; positional embeddings are bitwise identical with reuse enabled.
- On four small real-image cases, the complete BF16 encoder takes approximately 5%–6% less time with both opt-ins. These are component measurements, not business throughput gains.
- Whole-encoder outputs differ from eager BF16 (relative L2 approximately 2.2%–3.8% in these cases). The compiler changes floating-point reduction behavior despite preserving BF16 tensor/cast boundaries. Full business-label comparison is required; this measurement alone does not establish accuracy preservation.
- The installed vLLM maps the model's `gelu_pytorch_tanh` setting to `GELU(approximate='none')` on ROCm. The patch preserves that existing activation function.

## End-to-end comparison

Use GPU1, concurrency32, all550 original business rows, same frames/resolution/prompts/output rules and BF16 vision. Both arms enable the existing A/B and D256 fixes. Keep the validated scheduling/cache settings including `--num-gpu-blocks-override 1176`. Compare the unchanged current-best commit against an integration commit that adds only this independent framework change.

Record req/min and rows/min, total successful calls and output tokens, P/D/TPOT histograms, runtime source paths and hashes, plus per-row audit changes. Accuracy on clearly annotated normal/unrelated rows must be separated from the other task labels. Preserve all original results. Component speedups are not a promise of40req/min.
