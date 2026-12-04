# SPDX-License-Identifier: Apache-2.0
"""FP32 router logits for packed GLM-5.3 on gfx938 at Decode batch sizes."""

from functools import wraps

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger("vllm." + __name__)

HIDDEN = 4096
EXPERTS = 288
MAX_ROWS = 4


@triton.jit
def _glm53_router_rows(X, W, Y, ROWS: tl.constexpr, ROW_TILE: tl.constexpr,
                       K: tl.constexpr, N: tl.constexpr, BLOCK_K: tl.constexpr):
    expert = tl.program_id(0)
    row = tl.arange(0, ROW_TILE)
    col = tl.arange(0, BLOCK_K)
    accumulator = tl.full((ROW_TILE, BLOCK_K), 0, tl.float32)
    for start in range(0, K, BLOCK_K):
        x = tl.load(X + row[:, None] * K + start + col[None, :],
                    row[:, None] < ROWS, other=0).to(tl.float32)
        weight = tl.load(W + expert * K + start + col).to(tl.float32)
        accumulator = tl.fma(x, weight[None, :], accumulator)
    tl.store(Y + row * N + expert, tl.sum(accumulator, axis=1), row < ROWS)


def glm53_router_logits(x, weight):
    result = torch.empty((x.shape[0], EXPERTS), device=x.device, dtype=torch.float32)
    _glm53_router_rows[(EXPERTS,)](
        x, weight, result, x.shape[0], triton.next_power_of_2(x.shape[0]),
        HIDDEN, EXPERTS, 1024, num_warps=4,
    )
    return result


def _bind_gate(gate):
    if getattr(gate, "_hcu_glm53_decode_router", False):
        return True
    weight = gate.weight
    if (not gate.allow_cublas_router_gemm or gate.bias is not None
            or weight.device.type != "cuda" or weight.dtype != torch.bfloat16
            or weight.shape != (EXPERTS, HIDDEN) or not weight.is_contiguous()):
        return False
    original_forward = gate.forward

    @wraps(original_forward)
    def forward(x):
        current = gate.weight
        if (current is weight and x.device == current.device and x.dtype == torch.bfloat16
                and x.ndim == 2 and x.shape[1] == HIDDEN and 1 <= x.shape[0] <= MAX_ROWS
                and x.is_contiguous() and gate.out_dtype == torch.float32):
            return gate._return(glm53_router_logits(x, current))
        return original_forward(x)

    gate.forward = forward
    gate._hcu_glm53_decode_router = True
    return True


def bind_decode_router(context):
    from vllm.models.glm5next.common.model import Glm5NextMoE

    cfg = context.vllm_config
    parallel = cfg.parallel_config
    if (cfg.load_config.load_format != "ipc_cache"
            or (parallel.tensor_parallel_size, parallel.data_parallel_size,
                parallel.prefill_context_parallel_size) != (1, 8, 1)):
        return
    model = context.worker.model_runner.model
    layers = [layer for layer in model.modules() if isinstance(layer, Glm5NextMoE)]
    if not layers:
        raise RuntimeError("GLM-5.3 decode router found no target MoE layers")
    device = layers[0].gate.weight.device
    if device.type != "cuda":
        raise RuntimeError("GLM-5.3 decode router requires HCU weights")
    properties = torch.cuda.get_device_properties(device)
    if properties.gcnArchName.split(":")[0] != "gfx938":
        raise RuntimeError("GLM-5.3 decode router requires gfx938")
    bound = sum(_bind_gate(layer.gate) for layer in layers)
    if bound != len(layers):
        gate = next(layer.gate for layer in layers if not getattr(layer.gate, "_hcu_glm53_decode_router", False))
        raise RuntimeError(
            f"GLM-5.3 decode router bound {bound}/{len(layers)} gates; "
            f"unmatched shape={tuple(gate.weight.shape)}, dtype={gate.weight.dtype}, "
            f"stride={gate.weight.stride()}, native GEMM={gate.allow_cublas_router_gemm}"
        )
    logger.info("Enabled GLM-5.3 gfx938 FP32 decode router for %d target layers", bound)
