# Exact vision FC2 padding candidate

Base is `ddafbfc0` (Attention dispatch fix, exact vision GELU/INT8 and bias
fusion). This branch does not include the unpromoted FA experiment.
`VLLM_HCU_VISION_FC2_PADDING=1` is opt-in, default off.

For the qualified TP1 dynamic symmetric SlimQuant W8A8 vision RowParallelLinear
with weight [1152,4304], emit 48 zero INT8 values from the existing GELU/quant
kernel and consume K4352 with the same native LightOp GEMM. The real operands,
FP32 scale, BF16 intermediate rounding and post-GEMM bias are unchanged.
Unsupported types, schemes, hooks, master-off and layouts keep the old path.

Original weights are intact. Padded copies are cached by Tensor identity,
storage pointer and version; inference weights without counters use identity
and pointer. Cache capacity is 64 and actual vision weights add about129 MiB;
record KV capacity during model acceptance. This is an inference-only cache,
not support for mutating inference tensors after capture.

99 combined CPU/GPU regressions pass (including the old GELU/bias checks),
plus2 cache-dispatch checks for regular and inference tensors. Real INT8
operands, FP32 scales, zero tails and native BF16 outputs are bitwise equal;
tests include262144 rows, changed-input Graph replay, fullgraph compilation
and normal weight-version invalidation. The initial combined collection had
duplicate test basenames; the GPU file was renamed and the failure retained.

12 independent raw GEMM comparisons pass bitwise; large FC2 gains~14–22%,
whereas FC1 alignment offers<1% and is omitted. The complete existing
bias/GELU/quant+FC2 pipeline, including padding stores and cached execution,
is~1.04–1.075x faster over5 shapes, also bitwise equal. These are microbenchmarks.

`VLLM_HCU_VISION_FC2_PADDING_AUDIT=1` compares the whole optimized MLP
output to the original prequantized FC2 on actual model activations and fails
on any bit difference. This diagnostic is excluded from timed rounds.
Real32 audit and OFF/ON timing/trace acceptance are in progress; no new
full550 throughput is claimed. Original vLLM, FA, LightOp and hcu_ops stay
unchanged; only plugin Python/Triton code changes.

### Review fixes: loading lifecycle and hooks

Padded copies are now owned by the live Parameter, with no global strong cache.
Only the tracked HCU RowParallel loader lifecycle qualifies the model's padding
path. Both loader variants refresh an existing padded allocation in place after
loading; the SlimQuant post-load stage marks the final Parameter when the layer
uses that exact tracked implementation. Untracked layers retain their ordinary
FC2 path. Same-storage reloads therefore update already-captured consumers;
allocation/device changes still require the model's ordinary recapture policy.
Model loading and inference retain the caller's existing stream/order contract.

CPU regressions execute the exact RowParallel loader/helper AST independently
of unrelated platform registration, covering normal and inference tensors,
`.data.copy_` reload, stable padded pointers and weight-lifetime release. Device
regressions compare a Graph consumer after reload against the unchanged GEMM.
Both local and global hooks conservatively disable bypass paths; optional
LayerNorm fusion declines unavailable native libraries and retains original
LayerNorm module calls, including global hooks.

After quantization postprocessing, the final Parameter must still expose this
layer's canonical `weight_loader` or `weight_loader_v2`; missing or foreign
bindings disable padding. Runtime guards recheck that binding before eager
reuse. A captured Graph assumes this qualified binding stays fixed; changing
loader binding or replacing a Parameter after capture requires recapture.
