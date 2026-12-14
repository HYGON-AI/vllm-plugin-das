# Exact Qwen vision rotary without a Q/K input copy

Base is FC2 experiment commit58c4dfd8; FC2 padding is explicitly OFF during
this candidate's model acceptance. The previously accepted GELU/INT8 and bias
fusion remain ON. This change does not install or rebuild any native library.

For canonical TP1 Qwen2_5_VisionAttention, BF16[T,1,1152],16 heads of72,
Neox ApplyRotaryEmb on the installed HIP dispatch and BF16[T,36] cos/sin,
pass the Q/K view with strides(1152,3456,72,1) to the installed FA Triton
rotary_kernel. Allocate the original contiguous[2,T,16,72] output explicitly.
The kernel, grid, tile sizes, arithmetic, QKV bias, V view/strides, downstream
FA call, projection and residual operations remain the same. Only the Q/K
input materialization is removed. A custom-op boundary retains compile caching.

The first probe passed output bits but failed its contiguous-output assertion:
apply_rotary uses empty_like, which changes the output dimension order for the
noncontiguous input. That failed experiment is retained as strided_micro_r1.
The corrected launch reuses the same installed rotary_kernel with an explicit
contiguous output; it does not insert a compensating output copy.

18 CPU checks pass for dispatch/shape/style/hook fallback, same QKV/attention/
projection calls, V layout and fake output. The corrected six-shape GPU Event
probe passes output bits, including393216 rows (>2 GiB QKV input), and a Graph
replay with changed QKV/cos/sin. Large-shape chain speedup is about1.686x;
262144 rows take13.637197ms originally versus8.088858ms after removal.
These are microbenchmarks, not model throughput claims.

VLLM_HCU_VISION_STRIDED_ROPE defaults to0. Strictly unsupported inputs retain
the original forward. Audit flag VLLM_HCU_VISION_STRIDED_ROPE_AUDIT compares
actual outputs as int16 bit patterns against the original contiguous route;
audit rounds are excluded from timing. Model audit, two OFF/ON fixed-output
rounds, independent traces and full550 acceptance remain pending.

The visible baseline Q/K copies sum to1.548568s over486 calls/72809280 vision
rows; estimated copy read/write bytes are624.93GiB. This tensor byte model is
not a hardware-counter measurement. Full550 wall-time shares cannot be inferred
from a prefill-dominant trace with incomplete CUDA Graph child coverage.
