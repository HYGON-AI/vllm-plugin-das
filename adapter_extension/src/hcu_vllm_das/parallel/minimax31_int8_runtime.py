# SPDX-License-Identifier: Apache-2.0
"""Select trace-workload INT8 execution objects without changing IPC weights.

The legacy LightOp channelwise wrapper may report success on unsupported
N6144 shapes. Use explicit Lt plans for the MiniMax target on gfx938.
"""
import json

import torch


def select_qualified_int8(model, *, verify_transpose=None, verify_row_major=False):
    """Keep the target loader's choice unless a replay requests a specific backend."""
    from hcu_vllm_das.quantization.minimax31_w8a8 import MiniMax31HipBlasLtInt8Kernel
    from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel

    from .minimax31_verify_int8 import VerifyTransposeInt8Kernel, supports_w8a8_fusion

    pending = []
    devices = set()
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
        use_lt = getattr(kernel, "ordered", False) if verify_transpose is None else verify_transpose
        if use_lt:
            replacement = VerifyTransposeInt8Kernel(*args, row_major=verify_row_major)
            devices.add(w.device)
        else:
            replacement = TritonInt8ScaledMMLinearKernel(*args)
        pending.append((scheme, replacement))
        key = f"{k}x{n}"
        counts[key] = counts.get(key, 0) + 1

    backend = "Core Triton"
    for device in devices:
        if device.type == "cuda" and supports_w8a8_fusion(device):
            from .minimax31_blas import verify_library

            verify_library(device)
            backend = "gfx938 fused ordered Verify8 INT8"
        else:
            backend = "qualified M128 transposed Lt"
    for scheme, replacement in pending:
        scheme.kernel = replacement
    print("MINIMAX_INT8_RUNTIME " + json.dumps({
        "backend": backend, "geometries": counts,
        "weight_repack_count": 0, "permanent_weight_mutations": 0,
    }), flush=True)
    return len(pending)
