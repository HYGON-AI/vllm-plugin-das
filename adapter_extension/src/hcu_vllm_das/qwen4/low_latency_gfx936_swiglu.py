# SPDX-License-Identifier: Apache-2.0
"""Opt-in fixed-width SwiGLU for the Qwen4 gfx936 shared experts.

Keep the compiled BF16-input/FP32-pointwise/BF16-output recipe, including
libdevice.exp. Only launch geometry and static stride arithmetic change.
"""
import os
from types import MethodType
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from vllm.utils.torch_utils import direct_register_custom_op


_EXACT_GRID = os.getenv("HCU_QWEN4_GFX936_SHARED_SILU_EXACT_GRID", "0") == "1"


@triton.jit
def _shared_silu_kernel(X, Y, ROWS: tl.constexpr, D: tl.constexpr,
                        SX: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = i // D
    col = i % D
    a = tl.load(X + row * SX + col, i < ROWS * D, 0).to(tl.float32)
    b = tl.load(X + row * SX + col + D, i < ROWS * D, 0).to(tl.float32)
    value = (a / (1.0 + libdevice.exp(-a))) * b
    tl.store(Y + i, value.to(Y.dtype.element_ty), i < ROWS * D)


@triton.jit
def _shared_silu_exact_grid_kernel(X, Y, D: tl.constexpr, SX: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = i // D
    col = i % D
    a = tl.load(X + row * SX + col).to(tl.float32)
    b = tl.load(X + row * SX + col + D).to(tl.float32)
    value = (a / (1.0 + libdevice.exp(-a))) * b
    tl.store(Y + i, value.to(Y.dtype.element_ty))


def _select_exact_grid(rows: int, d: int) -> int:
    # Only use the larger gfx936 tile for the supported TP1 prefill shape.
    # Same BF16->FP32 exp->BF16 math; exact grid must cover all output cells.
    if d == 512 and rows >= 4096 and (rows * d) % 2048 == 0:
        return 2048
    if d == 512 and rows >= 1024:
        return 512
    return 256


def shared_silu(x: torch.Tensor) -> torch.Tensor:
    if (x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda
            or x.shape[1] not in (512, 1024) or x.stride(1) != 1):
        raise ValueError("Unsupported gfx936 Qwen4 shared-expert activation")
    rows, width = x.shape
    output = x.new_empty((rows, width // 2))
    if rows:
        d = width // 2
        total = rows * d
        if _EXACT_GRID:
            block = _select_exact_grid(rows, d)
            if total % block == 0:
                _shared_silu_exact_grid_kernel[(total // block,)](
                    x, output, d, x.stride(0), block, num_warps=4)
                return output
        _shared_silu_kernel[(triton.cdiv(total, 256),)](
            x, output, rows, d, x.stride(0), 256, num_warps=4)
    return output


def _fake(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], x.shape[1] // 2))


direct_register_custom_op("hcu_qwen4_gfx936_shared_silu", shared_silu,
                          fake_impl=_fake)


def enable_shared_silu(module, dtype):
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.models.qwen3_next import Qwen3NextMLP
    if (os.getenv("HCU_QWEN4_GFX936_SHARED_SILU", "0") != "1"
            or dtype != torch.bfloat16 or envs.VLLM_BATCH_INVARIANT
            or torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx936"):
        return
    context = get_current_vllm_config_or_none()
    if (context is None or context.lora_config is not None
            or context.parallel_config.tensor_parallel_size not in (1, 2)
            or context.parallel_config.enable_expert_parallel):
        return

    def forward(activation, x):
        if (x.ndim == 2 and x.shape[1] == activation._hcu_shared_silu_width
                and x.dtype == torch.bfloat16 and x.is_cuda and x.stride(1) == 1):
            return torch.ops.vllm.hcu_qwen4_gfx936_shared_silu(x)
        return activation._hcu_shared_silu_original(x)

    count = 0
    for mlp in module.modules():
        if (type(mlp) is not Qwen3NextMLP
                or type(getattr(mlp, "act_fn", None)) is not SiluAndMul
                or getattr(mlp, "expert_gate", None) is None):
            continue
        up, down = mlp.gate_up_proj, mlp.down_proj
        if (up.input_size != 2048 or up.output_size != 1024
                or down.input_size != 512 or down.output_size != 2048
                or up.tp_size != down.tp_size or up.tp_size not in (1, 2)):
            continue
        activation = mlp.act_fn
        if hasattr(activation, "_hcu_shared_silu_original"):
            continue
        activation._hcu_shared_silu_width = 1024 // up.tp_size
        activation._hcu_shared_silu_original = activation._forward_method
        activation._forward_method = MethodType(forward, activation)
        count += 1
    from vllm.logger import init_logger
    init_logger("vllm.hcu_qwen4").info(
        "Enabled opt-in gfx936 fixed-width BF16 shared SwiGLU on %d MLPs", count)
    if _EXACT_GRID:
        init_logger("vllm.hcu_qwen4").info(
            "Shared SwiGLU exact-grid enabled on %d MLPs; release=%s", count, __file__)
