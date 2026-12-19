# SPDX-License-Identifier: Apache-2.0
"""Small-row FP8 projections with Core's activation quantization unchanged."""

import os

import torch
import triton
import triton.language as tl

from vllm.model_executor.kernels.linear.scaled_mm.triton import (
    TritonFP8ScaledMMLinearKernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    triton_scaled_mm,
)
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _fp8_gemv(
    Q, W, AS, WS, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    SQ: tl.constexpr, SA: tl.constexpr, SW: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    weight = tl.load(
        W + n[:, None] * K + k[None, :],
        (n[:, None] < N) & (k[None, :] < K), other=0.0,
    ).to(tl.float32)
    ws = tl.load(WS + n * SW, n < N, other=0.0)
    for m in tl.static_range(M):
        q = tl.load(Q + m * SQ + k, k < K, other=0.0).to(tl.float32)
        acc = tl.sum(weight * q[None, :], axis=1)
        scale = tl.load(AS + m * SA)
        tl.store(Y + m * N + n, (acc * scale) * ws, n < N)


@triton.jit
def _fp8_mmac(Q, W, AS, WS, Y, M: tl.constexpr, N: tl.constexpr,
              K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(1) * 16 + tl.arange(0, 16)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.float32)
    for start in range(0, tl.cdiv(K, BK)):
        k = start * BK + inner
        q = tl.load(Q + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & (k[None, :] < K), other=0.0)
        w = tl.load(W + cols[None, :] * K + k[:, None],
                    (cols[None, :] < N) & (k[:, None] < K), other=0.0)
        acc += tl.dot(q, w)
    qs = tl.load(AS + rows, rows < M, other=0.0)
    ws = tl.load(WS + cols, cols < N, other=0.0)
    tl.store(Y + rows[:, None] * N + cols[None, :],
             (acc * qs[:, None]) * ws[None, :],
             (rows[:, None] < M) & (cols[None, :] < N))


_large_prefill_calls = {}


def small_fp8_mm(
    q: torch.Tensor, w: torch.Tensor, qs: torch.Tensor, ws: torch.Tensor,
    dtype: torch.dtype, bias: torch.Tensor | None,
) -> torch.Tensor:
    m, k = q.shape
    n = w.shape[1]
    # Separate opt-in: qualify shared-expert large-row shapes without changing
    # QKV routing or the <=512-row decode kernels.
    if (os.getenv('HCU_QWEN4_FP8_PREFILL_SHARED_CHANNELWISE', '0') == '1'
            and dtype == torch.bfloat16 and bias is None):
        from .low_latency_fp8_channelwise import try_shared_mm
        shared_native = try_shared_mm(q, w, qs, ws)
        if shared_native is not None:
            return shared_native
    if (65 <= m <= 512
            and os.getenv('HCU_QWEN4_FP8_MEDIUM_GEMM', '0') == '1'):
        from .low_latency_fp8_medium_gemm import try_mm
        medium = try_mm(q, w, qs, ws, dtype, bias)
        if medium is not None:
            return medium
    # Keep the existing small-row/decode kernels unchanged. This path uses
    # the native per-token/per-channel FP8 GEMM with a supported prefill tile.
    if ((512 < m <= 8192
            or (8192 < m <= 16384 and (os.getenv('HCU_QWEN4_FP8_PREFILL_TORCH_MM', '0') == '1' or (os.getenv('HCU_QWEN4_FP8_PREFILL_NATIVE_TUNED', '0') == '1' and k == 2048 and n in (8192,9216,12288))))
            or (m in (12864, 14512, 16384) and os.getenv('HCU_QWEN4_FP8_LARGE_PREFILL', '0') == '1'))
            and (k, n) in ((2048, 12288), (2048, 9216), (2048, 8192),
                           (2048, 4096), (4096, 2048), (2048, 1024),
                           (512, 2048))
            and q.dtype == w.dtype == torch.float8_e4m3fn
            and dtype == torch.bfloat16 and bias is None
            and q.is_cuda and q.is_contiguous() and w.shape[0] == k
            and w.stride() == (1, k)
            and qs.dtype == ws.dtype == torch.float32
            and qs.numel() == m and ws.shape == (n, 1)
            and qs.is_contiguous() and ws.is_contiguous()
            and q.device == w.device == qs.device == ws.device
            and os.getenv('HCU_QWEN4_FP8_PREFILL_GEMM', '1') == '1'):
        if m > 8192:
            _large_prefill_calls[str((m, k, n))] = _large_prefill_calls.get(str((m, k, n)), 0) + 1
        from .low_latency_fp8_prefill import prefill_fp8_mm
        return prefill_fp8_mm(q, w, qs, ws)
    shared = (k, n) in ((2048, 1024), (512, 2048))
    qkv = (k, n) in ((2048, 12288), (2048, 9216))
    if not (
        1 <= m <= 32 and (shared or qkv)
        and q.dtype == w.dtype == torch.float8_e4m3fn
        and dtype == torch.bfloat16 and bias is None
        and q.is_cuda and q.is_contiguous() and w.stride() == (1, k)
        and qs.dtype == ws.dtype == torch.float32
        and qs.numel() == m and ws.shape == (n, 1)
        and qs.is_contiguous() and ws.is_contiguous()
        and q.device == w.device == qs.device == ws.device
    ):
        return triton_scaled_mm(
            q, w, scale_a=qs, scale_b=ws, out_dtype=dtype, bias=bias
        )
    output = torch.empty((m, n), dtype=dtype, device=q.device)
    bn, bk = (64, 256) if qkv else ((32, 256) if k == 2048 else (32, 128))
    _fp8_mmac[(triton.cdiv(n, bn), triton.cdiv(m, 16))](
        q, w, qs, ws, output, m, n, k, bn, bk,
        num_warps=4, num_stages=2,
    )
    return output


def _fake(q, w, qs, ws, dtype, bias):
    return q.new_empty((q.shape[0], w.shape[1]), dtype=dtype)


direct_register_custom_op(
    op_name="hcu_qwen4_fp8_small_mm", op_func=small_fp8_mm, fake_impl=_fake
)


class Qwen4DecodeFp8Kernel(TritonFP8ScaledMMLinearKernel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if os.getenv('HCU_QWEN4_FP8_SMALL_QUANT', '0') == '1':
            from .low_latency_fp8_quant import SmallQuantFP8
            self.quant_fp8 = SmallQuantFP8(self.quant_fp8)

    def apply_scaled_mm(self, *, A, B, out_dtype, As, Bs, bias, output_shape):
        return torch.ops.vllm.hcu_qwen4_fp8_small_mm(
            A, B, As, Bs, out_dtype, bias
        ).view(*output_shape)


def enable_qwen4_decode_fp8(module):
    if os.getenv("HCU_QWEN4_DECODE_FP8", "0") != "1":
        return
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import (
        CompressedTensorsW8A8Fp8,
    )

    context = get_current_vllm_config_or_none()
    if envs.VLLM_BATCH_INVARIANT or not isinstance(
        getattr(context, "quant_config", None), CompressedTensorsConfig
    ):
        return
    if "Qwen4ExpForConditionalGeneration" not in (
        getattr(context.model_config.hf_config, "architectures", None) or []
    ):
        return
    if torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx938":
        return
    count = 0
    for layer in module.modules():
        scheme = getattr(layer, "scheme", None)
        kernel = getattr(scheme, "fp8_linear", None)
        if (
            type(scheme) is CompressedTensorsW8A8Fp8
            and type(kernel) is TritonFP8ScaledMMLinearKernel
            and not scheme.is_static_input_scheme
            and scheme.weight_block_size is None
            and kernel.config.activation_quant_key.scale.group_shape.is_per_token()
            and kernel.config.weight_quant_key.scale.group_shape.is_per_channel()
        ):
            scheme.fp8_linear = Qwen4DecodeFp8Kernel(
                kernel.config, kernel.layer_param_names
            )
            count += 1
    if count and all(getattr(context.parallel_config, name) == 1 for name in
                     ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size")) and not context.parallel_config.enable_expert_parallel:
        from .low_latency_fp8_prefill_gdn import enable as enable_prefill_gdn
        enable_prefill_gdn()
        if os.getenv('HCU_QWEN4_GDN_CONV_CORE', '0') == '1':
            from .gdn_k11_conv_candidate_20261211 import enable as enable_gdn_conv_core
            if not enable_gdn_conv_core():
                raise RuntimeError('GDN convolution core requires the supported gfx938 worker')
        # Model construction precedes profiling/capture. The immutable table
        # needs no checkpoint values; use this worker's actual local device.
        if os.getenv("HCU_QWEN4_FP8_PREFILL_SILU_ROUNDED_LUT", "0") == "1":
            from .low_latency_fp8_prefill_silu_rounded_lut import prepare
            prepare(torch.device("cuda", torch.cuda.current_device()))
    from vllm.logger import init_logger
    init_logger("vllm.hcu_qwen4").info(
        "Enabled Qwen4 small-row FP8 projections on %d dense layers", count
    )
