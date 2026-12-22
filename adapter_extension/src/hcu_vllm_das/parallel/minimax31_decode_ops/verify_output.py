"""O projection for the fused Verify8 attention result."""
from functools import cache
import json
import os
from pathlib import Path

import torch


def supports(proj, rows, device):
    kernel = getattr(getattr(proj, "scheme", None), "kernel", None)
    if kernel is None or not hasattr(kernel, "_get_layer_params"):
        return False
    w, ws, ins, zp, correction = kernel._get_layer_params(proj)
    return (
        rows > 0 and proj.tp_size == 1 and proj.bias is None
        and w.shape == (8192, 6144) and w.dtype == torch.int8 and w.stride() == (1, 8192)
        and ws.shape == (6144, 1) and ws.dtype == torch.float32 and ws.is_contiguous()
        and w.device == ws.device == device and all(x is None for x in (ins, zp, correction))
    )


def _lt_configuration(raw, directory):
    solutions = json.loads(raw)
    if not isinstance(solutions, dict):
        raise ValueError("Invalid VERIFY O projection map")
    solution = solutions.get("8192")
    if solution is None:
        return None, None
    from ..minimax31_blas import VERIFY_SOLUTIONS

    if type(solution) is not int or not 0 <= solution < 2**31 or solution not in VERIFY_SOLUTIONS:
        raise ValueError("Invalid VERIFY O projection solution")
    if directory is None:
        # Current LightOp exposes the Lt plans from its installed extension.
        return None, solution
    path = (Path(directory) / "lt_plans.so").resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing Verify8 Lt plans library at {path}")
    return path, solution


def warmup(rows, device, *, proj=None):
    # bind_verify_plans already warms the model's streams. The legacy replay
    # map contains only M128 plans, even when this driver runs multiple cases.
    if rows != 128 or (proj is not None and getattr(proj.scheme.kernel, "_verify_solution", None) is not None):
        return
    path, solution = _lt_configuration(
        os.environ.get("M31_CROSS_VERIFY_LT", "{}"), os.environ.get("M31_CROSS_LT_DIR")
    )
    if solution is not None:
        from lightop.minimax31_decode_lt import warmup as lt_warmup

        lt_warmup(path, torch.device(device), 6144, rows, 8192, solution)


def bind_projector():
    """Snapshot legacy M128 settings, resolving them only for unbound layers."""
    raw = os.environ.get("M31_CROSS_VERIFY_LT", "{}")
    directory = os.environ.get("M31_CROSS_LT_DIR")

    @cache
    def legacy_plan():
        return _lt_configuration(raw, directory)

    def apply(proj, q, scale):
        rows = q.numel() // 8192
        if not supports(proj, rows, q.device) or q.dtype != torch.int8 or scale.dtype != torch.float32:
            raise ValueError("Unexpected Verify8 O projection input")
        from ..minimax31_verify_int8 import VerifyTransposeInt8Kernel, supports_w8a8_fusion

        kernel = proj.scheme.kernel
        q, scale = q.view(rows, 8192), scale.view(rows, 1)
        verify = isinstance(kernel, VerifyTransposeInt8Kernel)
        bound = rows == 128 and verify and kernel._verify_solution is not None
        if rows == 128 and not bound:
            path, solution = legacy_plan()
            if solution is not None:
                from lightop.minimax31_decode_lt import project

                w, ws, _, _, _ = kernel._get_layer_params(proj)
                return project(path, w.t(), ws, q, scale, solution)

        if bound or (verify and supports_w8a8_fusion(q.device)):
            return kernel.apply_prequantized(proj, q, scale, torch.bfloat16).contiguous()
        w, ws, _, _, _ = kernel._get_layer_params(proj)
        if getattr(kernel, "use_plan", False):
            return kernel._apply_quantized(w, ws, q, scale, torch.bfloat16, None, quantizer="attention")
        from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import triton_scaled_mm

        return triton_scaled_mm(q, w, scale_a=scale, scale_b=ws, out_dtype=torch.bfloat16).contiguous()

    return apply
