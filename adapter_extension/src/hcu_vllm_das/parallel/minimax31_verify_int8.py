# SPDX-License-Identifier: Apache-2.0
"""Qualified VERIFY-only INT8 multiplication over unchanged KN weight storage."""
from functools import cache

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.scaled_mm.triton import (
    TritonInt8ScaledMMLinearKernel,
)


@cache
def supports_w8a8_fusion(device):
    return getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").split(":")[0] == "gfx938"


def supports_native_verify_mm(m, n, k, device):
    """Shapes supported by the native gfx938 transposed hipBLASLt path."""
    return (
        m > 0 and n == 6144 and k in (3072, 6144, 8192, 12288)
        and device.type == "cuda" and supports_w8a8_fusion(device)
    )


class VerifyTransposeInt8Kernel(TritonInt8ScaledMMLinearKernel):
    """Compute (W_NK @ Q_MK.T).T for any positive VERIFY row count."""

    def __init__(self, config, layer_param_names, *, row_major=False):
        super().__init__(config, layer_param_names)
        self._row_major = row_major
        self._verify_solution = None

    def supports_shape(self, layer, shape, dtype, device, bias=None, *, rows=None):
        w, ws, ins, izp, azp = self._get_layer_params(layer)
        if (len(shape) < 2 or dtype != torch.bfloat16 or device.type != "cuda"
                or w.ndim != 2 or w.shape[1] != 6144
                or w.shape[0] not in (3072, 6144, 8192, 12288)
                or (rows is not None and torch.Size(shape).numel() != rows * w.shape[0])
                or shape[-1] != w.shape[0]
                or any(value is not None for value in (bias, ins, izp, azp))):
            return False
        k, n = w.shape
        m = torch.Size(shape).numel() // k
        if m != 128 and not supports_native_verify_mm(m, n, k, device):
            return False
        if (w.dtype != torch.int8 or w.stride() != (1, k)
                or ws.dtype != torch.float32 or ws.shape != (n, 1)
                or not ws.is_contiguous() or ws.device != device or w.device != device):
            raise ValueError("VERIFY transposed INT8 requires unchanged KN channelwise storage")
        return True

    def supports_input(self, layer, x, bias=None):
        return isinstance(x, torch.Tensor) and self.supports_shape(
            layer, x.shape, x.dtype, x.device, bias,
        )

    def apply_weights(self, layer, x, bias=None):
        if not self.supports_input(layer, x, bias):
            return super().apply_weights(layer, x, bias)
        q, scales = self._quantize(x)
        output = self.apply_prequantized(
            layer, q, scales, x.dtype, row_major=self._row_major and supports_w8a8_fusion(x.device),
        )
        return output.contiguous().view(*x.shape[:-1], output.shape[-1])

    def apply_weights_strided(self, layer, x):
        q, scales = self._quantize(x)
        return self.apply_prequantized(layer, q, scales, x.dtype)

    @staticmethod
    def _quantize(x):
        q, scales, zp = ops.scaled_int8_quant(
            x.reshape(-1, x.shape[-1]).contiguous(), None, None, symmetric=True,
        )
        if zp is not None:
            raise RuntimeError("unexpected dynamic symmetric INT8 quantizer zero point")
        return q, scales

    def apply_prequantized(self, layer, q, scales, dtype, *, row_major=False):
        w, ws, _, _, _ = self._get_layer_params(layer)
        k, n = w.shape
        m = q.shape[0] if q.ndim == 2 else 0
        if (m <= 0 or q.shape != (m, k) or q.dtype != torch.int8 or not q.is_contiguous()
                or scales.shape != (m, 1) or scales.dtype != torch.float32
                or not scales.is_contiguous() or scales.device != q.device or q.device != w.device):
            raise RuntimeError("unexpected dynamic symmetric INT8 quantizer ABI")
        # An explicitly qualified plan already produces row-major output.
        if m == 128 and self._verify_solution is not None:
            from lightop.minimax31_decode_lt import project

            width, solution = self._verify_solution
            if (k != width or n != 6144 or dtype != torch.bfloat16
                    or not self.supports_shape(layer, q.shape, dtype, q.device)):
                raise ValueError("VERIFY projection changed after plan binding")
            return project(None, w.t(), ws, q, scales, solution)

        # Attention O receives quantized FlashMLA output directly. Dense Down
        # reaches this same boundary after quantization in apply_weights.
        if m != 128 and supports_native_verify_mm(m, n, k, q.device):
            from .minimax31_blas import native_mm

            if not self.supports_shape(layer, q.shape, dtype, q.device):
                raise ValueError("Unsupported native MiniMax W8A8 input")
            return native_mm(q, w, scales, ws)
        if m != 128:
            raise ValueError("Unqualified VERIFY shape")

        if row_major and k in (3072, 6144):
            from .minimax31_w8a8_direct import scaled_mm_row_major

            return scaled_mm_row_major(q, w, scales, ws)

        from lightop._lmslim_native.quantize.quant_ops import (
            hipblaslt_w8a8_channelwise_gemm,
        )

        ok, out = hipblaslt_w8a8_channelwise_gemm(w.t(), q, ws, scales, n, m, k, "NT", dtype)
        if (not ok or out.shape not in ((n, m), (1, n, m)) or not out.is_contiguous()
                or out.dtype != dtype or out.device != q.device):
            raise RuntimeError("unexpected VERIFY transposed Lt return ABI")
        return out.view(n, m).t()


def bind_verify_plans(model, solutions, device, *, shared_stream=None):
    """Opt into locally qualified M128 projection plans before graph capture.

    Bound plans take precedence over automatic dispatch, including shared
    expert fusion. All selected widths must exist on this consumer. Prepare
    every required stream before publishing the plans to kernel instances.
    """
    if not solutions:
        return 0
    from .minimax31_blas import VERIFY_SOLUTIONS

    for width, solution in solutions.items():
        if (type(width) is not int or width not in (6144, 8192)
                or type(solution) is not int or not 0 <= solution < 2**31
                or solution not in VERIFY_SOLUTIONS):
            raise ValueError("Invalid VERIFY projection width or solution")
    from lightop.minimax31_decode_lt import warmup

    device = torch.device(device)
    pending = {}
    for layer in model.modules():
        kernel = getattr(getattr(layer, "scheme", None), "kernel", None)
        if not isinstance(kernel, VerifyTransposeInt8Kernel):
            continue
        k = layer.weight.shape[0]
        if k not in solutions:
            continue
        if not kernel.supports_shape(layer, (128, k), torch.bfloat16, device, getattr(layer, "bias", None)):
            raise ValueError("Invalid VERIFY weight layout")
        if kernel in pending and pending[kernel][0] != k:
            raise ValueError("Shared VERIFY kernel with conflicting widths")
        pending[kernel] = (k, solutions[k])
    if {k for k, _ in pending.values()} != set(solutions):
        raise ValueError("No matching VERIFY kernel for selected projection")
    if shared_stream is not None and shared_stream.device != device:
        raise ValueError("VERIFY stream belongs to a different device")
    streams = (None, shared_stream) if shared_stream is not None else (None,)
    for stream in streams:
        with torch.cuda.stream(stream):
            for k, solution in solutions.items():
                warmup(None, device, 6144, 128, k, solution)
    for kernel, binding in pending.items():
        kernel._verify_solution = binding
    return len(pending)
