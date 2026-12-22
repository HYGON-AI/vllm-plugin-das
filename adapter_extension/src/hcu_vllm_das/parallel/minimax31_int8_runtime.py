# SPDX-License-Identifier: Apache-2.0
"""Select trace-workload INT8 execution objects without changing IPC weights.

The legacy LightOp channelwise wrapper may report success on unsupported
N6144 shapes. Transpose the M128 VERIFY GEMM and use native Lt plans
for other supported row counts on gfx938.
"""
import json

import torch


def select_qualified_int8(model, *, verify_transpose=True, verify_row_major=False):
    """Use native BLAS for target VERIFY unless a replay opts into Triton."""
    from hcu_vllm_das.quantization.minimax31_w8a8 import MiniMax31HipBlasLtInt8Kernel
    from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel

    from .minimax31_verify_int8 import VerifyTransposeInt8Kernel

    pending = []
    counts = {}
    for name, layer in model.named_modules():
        scheme = getattr(layer, "scheme", None)
        kernel = getattr(scheme, "kernel", None)
        if not isinstance(kernel, MiniMax31HipBlasLtInt8Kernel):
            continue
        w = layer.weight
        if w.ndim != 2 or w.dtype != torch.int8 or w.stride() != (1, w.shape[0]):
            raise ValueError("unexpected processed INT8 layout: " + name)
        k, n = w.shape
        if n != 6144:
            continue
        args = (kernel.config, kernel.layer_param_names)
        if verify_transpose:
            replacement = VerifyTransposeInt8Kernel(*args, row_major=verify_row_major)
        else:
            replacement = TritonInt8ScaledMMLinearKernel(*args)
        pending.append((scheme, replacement))
        key = f"{k}x{n}"
        counts[key] = counts.get(key, 0) + 1

    backend = "native hipBLASLt" if verify_transpose else "Core Triton"
    for scheme, replacement in pending:
        scheme.kernel = replacement
    print("MINIMAX_INT8_RUNTIME " + json.dumps({
        "backend": backend, "geometries": counts,
        "weight_repack_count": 0, "permanent_weight_mutations": 0,
    }), flush=True)
    return len(pending)
