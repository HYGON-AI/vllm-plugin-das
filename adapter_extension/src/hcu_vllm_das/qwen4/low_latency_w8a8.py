# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 dynamic W8A8 decode kernels over canonical CT weights.

The INT8 quantizer and per-channel scales retain Core's contract. Only M=1..4
uses the specialized GEMM; larger batches keep the selected Core backend.
"""

import os

import torch
import triton
import triton.language as tl
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.scaled_mm.triton import (
    TritonInt8ScaledMMLinearKernel,
)
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _qwen4_int8_gemv(Q, W, S, WS, Y, N: tl.constexpr, K: tl.constexpr):
    n = tl.program_id(0) * 8 + tl.arange(0, 8)
    k = tl.arange(0, K)
    w = tl.load(W + n[:, None] * K + k[None, :], n[:, None] < N, 0).to(tl.int32)
    q = tl.load(Q + k).to(tl.int32)
    acc = tl.sum(w * q[None, :], axis=1)
    scale = tl.load(S)
    weight_scale = tl.load(WS + n, n < N, 0)
    y = (acc.to(tl.float32) * scale) * weight_scale
    tl.store(Y + n, y, n < N)


def _small_mm(
    q: torch.Tensor, w: torch.Tensor, qs: torch.Tensor, ws: torch.Tensor,
    dtype: torch.dtype, canonical_scales: bool = False,
) -> torch.Tensor:
    m, k = q.shape
    n = w.shape[1]
    # Keep small-M selection opaque to broad symbolic prefill compile ranges.
    if not 1 <= m <= 4:
        from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import triton_scaled_mm
        return triton_scaled_mm(q, w, qs, ws, dtype)
    if m == 1:
        out = torch.empty((m, n), device=q.device, dtype=dtype)
        if os.getenv("HCU_QWEN4_PACKED_DENSE_M1", "0") == "1":
            from .low_latency_int8_packed import packed_dense
            packed_dense[(triton.cdiv(n, 8),)](
                q.view(torch.int32), w.t().view(torch.int32), qs, ws,
                out, n, k, m, 8, num_warps=4,
            )
            return out
        _qwen4_int8_gemv[(triton.cdiv(n, 8),)](
            q, w, qs, ws, out, n, k, num_warps=4
        )
        return out
    if canonical_scales and k == 2048 and n == 1024:
        # Native CT applies the token scale before the channel scale.
        # hipBLASLt's combined-scale epilogue can round differently.
        from .low_latency_w8a8_splitk_candidate import small_int8_mfma
        return small_int8_mfma(q, w, qs, ws, bn=64, bk=256, stages=2)
    if os.getenv("HCU_QWEN4_DENSE_MFMA", "0") == "1" and (
        (k == 2048 and n in (12288, 9216)) or (k == 512 and n == 2048)
    ):
        from .low_latency_w8a8_splitk_candidate import small_int8_mfma
        return small_int8_mfma(q, w, qs, ws, bn=64, bk=256, stages=2)
    # The processed Core KN storage transposes to contiguous NK without a copy.
    from lightop._lmslim_native.quantize.quant_ops import (
        hipblaslt_w8a8_channelwise_gemm,
    )

    ok, out = hipblaslt_w8a8_channelwise_gemm(
        q, w.t(), qs, ws, m, n, k, "NT", dtype, None
    )
    if (
        not ok
        or out.shape not in ((m, n), (1, m, n))
        or out.dtype != dtype
        or out.device != q.device
        or not out.is_contiguous()
    ):
        raise RuntimeError("Qwen4 hipBLASLt W8A8 returned an unsupported output ABI")
    return out.view(m, n)


def _small_mm_fake(q, w, qs, ws, dtype, canonical_scales=False):
    return torch.empty((q.shape[0], w.shape[1]), device=q.device, dtype=dtype)


direct_register_custom_op(
    "hcu_qwen4_int8_small_mm", _small_mm, fake_impl=_small_mm_fake
)


def _qkv_quant_mm(x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    if (x.shape[0] == 4 and x.stride(1) == 1
            and torch.cuda.get_device_properties(x.device).gcnArchName.split(":", 1)[0] == "gfx938"):
        from .low_latency_qkv_quant_candidate import quantized_qkv
        return quantized_qkv(x, w, ws)
    q, qs, zp = ops.scaled_int8_quant(x.contiguous(), None, None, symmetric=True)
    if zp is not None:
        raise RuntimeError("Unexpected zero point for symmetric QKV input")
    return _small_mm(q, w, qs, ws, x.dtype)


def _qkv_quant_mm_fake(x, w, ws):
    return torch.empty((x.shape[0], w.shape[1]), device=x.device, dtype=x.dtype)


direct_register_custom_op("hcu_qwen4_qkv_quant_mm", _qkv_quant_mm, fake_impl=_qkv_quant_mm_fake)


class Qwen4DecodeInt8Kernel(TritonInt8ScaledMMLinearKernel):
    _ct_canonical_scales = False

    def apply_weights(self, layer, x, bias=None):
        w, ws, ins, izp, azp = self._get_layer_params(layer)
        if not torch.compiler.is_compiling() and not hasattr(self, "_eager_metadata"):
            self._eager_metadata = {
                "x_shape": list(x.shape), "x_dtype": str(x.dtype),
                "weight_stride": list(w.stride()), "scale_stride": list(ws.stride()),
                "scale_contiguous": ws.is_contiguous(),
                "has_bias": bias is not None, "has_input_scale": ins is not None,
                "has_zero_point": izp is not None, "has_azp": azp is not None,
            }
        if (
            x.ndim != 2
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or bias is not None
            or ins is not None
            or izp is not None
            or azp is not None
            or w.dtype != torch.int8
            or w.ndim != 2
            or w.shape not in ((2048, 1024), (512, 2048), (2048, 12288), (2048, 9216))
            or w.stride() != (1, w.shape[0])
            or x.shape[1] != w.shape[0]
            or ws.shape != (w.shape[1], 1)
            or ws.dtype != torch.float32
            or not ws.is_contiguous()
            or w.device != x.device
            or ws.device != x.device
        ):
            return super().apply_weights(layer, x, bias)
        if (os.getenv("HCU_QWEN4_QKV_QUANT_FUSION", "0") == "1"
                and w.shape in ((2048, 12288), (2048, 9216))):
            return torch.ops.vllm.hcu_qwen4_qkv_quant_mm(x, w, ws)
        q, qs, zp = ops.scaled_int8_quant(x.contiguous(), None, None, symmetric=True)
        if zp is not None:
            raise RuntimeError("Unexpected zero point for symmetric W8A8 input")
        return torch.ops.vllm.hcu_qwen4_int8_small_mm(
            q, w, qs, ws, x.dtype, self._ct_canonical_scales
        )


def enable_qwen4_decode_w8a8(module):
    if os.getenv("HCU_QWEN4_DECODE_W8A8", "0") != "1":
        return
    from vllm.logger import init_logger
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )
    from .decode_profile import is_ct_decode_config, is_int8_decode_config

    # Do not change another model's or another quantization scheme's policy.
    context = get_current_vllm_config_or_none()
    if not is_int8_decode_config(getattr(context, "quant_config", None)):
        return
    count = 0
    for name, layer in module.named_modules():
        scheme = getattr(layer, "scheme", None)
        kernel = getattr(scheme, "kernel", None)
        if (
            type(scheme) is CompressedTensorsW8A8Int8
            and type(kernel) is TritonInt8ScaledMMLinearKernel
            and not kernel.config.is_static_input_scheme
            and kernel.config.is_channelwise
            and kernel.config.input_symmetric
        ):
            scheme.kernel = Qwen4DecodeInt8Kernel(kernel.config, kernel.layer_param_names)
            scheme.kernel._ct_canonical_scales = is_ct_decode_config(context.quant_config)
            count += 1
    from .low_latency_quant_ba import enable_qwen4_quant_ba
    enable_qwen4_quant_ba(module)
    init_logger("vllm.hcu_qwen4").info(
        "Enabled HCU Qwen4 W8A8 decode kernels on %d dense layers",
        count,
    )
