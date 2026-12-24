# SPDX-License-Identifier: Apache-2.0
"""BF16 Qwen3-VL-8B projections. The routing decision uses unflattened weight dimensions."""

import torch
from torch import Tensor
from torch.nn import functional as F

# Logical [out_features, in_features], before packing.
TEXT_SHAPES = frozenset({(6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288)})
VISION_SHAPES = frozenset({(3456, 1152), (4304, 1152), (1152, 4304)})
MAX_NATIVE_ROWS = 256


@torch.inference_mode()
def _refresh_projection(layer: torch.nn.Module, packed: Tensor) -> None:
    weight = layer.weight
    if (
        weight.ndim != 2
        or weight.T.shape != packed.shape
        or weight.dtype != packed.dtype
        or weight.device != packed.device
        or not weight.is_contiguous()
        or not packed.is_contiguous()
    ):
        raise RuntimeError("Incompatible Qwen3-VL projection after weight update")
    # Captured graphs still reference this allocation, including vision layers.
    packed.copy_(weight.T)


def refresh_projections(model: torch.nn.Module) -> None:
    """Refresh non-persistent buffers after native or checkpoint-format updates."""
    for layer in model.modules():
        packed = getattr(layer, "_qwen3_vl_kn", None)
        if packed is not None:
            _refresh_projection(layer, packed)


def _after_load_state_dict(layer: torch.nn.Module, incompatible_keys) -> None:
    # PyTorch loads only persistent state. A direct load on a parent module
    # bypasses both Worker callbacks, including when assign=True replaces weight.
    _refresh_projection(layer, layer._qwen3_vl_kn)


def pack_projection(layer: torch.nn.Module) -> None:
    # Checkpoint loaders can call process_weights_after_loading again.
    packed = getattr(layer, "_qwen3_vl_kn", None)
    if packed is not None:
        _refresh_projection(layer, packed)
    else:
        weight = layer.weight
        if (
            weight.dtype != torch.bfloat16
            or not weight.is_cuda
            or tuple(weight.shape) not in TEXT_SHAPES | VISION_SHAPES
        ):
            return
        if not weight.is_contiguous():
            raise ValueError("Expected contiguous Qwen3-VL [N, K] weights")
        layer.register_buffer(
            "_qwen3_vl_kn", weight.detach().t().contiguous(), persistent=False
        )
    if not getattr(layer, "_qwen3_vl_reload_hook_registered", False):
        layer.register_load_state_dict_post_hook(_after_load_state_dict)
        layer._qwen3_vl_reload_hook_registered = True


def _packed_mm(x: Tensor, weight_kn: Tensor) -> Tensor:
    k, n = weight_kn.shape
    # Column-major activations and output preserve the profiled NT rocBLAS keys.
    a = x.reshape(-1, k).t().contiguous().t()
    col = x.new_empty((n, a.shape[0])).t()
    torch.mm(a, weight_kn, out=col)
    return col.contiguous().view(*x.shape[:-1], n)


@torch.library.custom_op("vllm_hcu::qwen3_vl_phase_linear", mutates_args=())
def project(x: Tensor, weight: Tensor, weight_kn: Tensor) -> Tensor:
    """Dispatch inside the op so dynamic M does not specialize the AOT graph."""
    if x.shape[-1] != weight.shape[1]:
        raise ValueError("Unexpected Qwen3-VL projection input width")
    if (
        tuple(weight.shape) in TEXT_SHAPES
        and x.numel() // x.shape[-1] <= MAX_NATIVE_ROWS
    ):
        return F.linear(x, weight)
    return _packed_mm(x, weight_kn)


@project.register_fake
def _fake_project(x: Tensor, weight: Tensor, weight_kn: Tensor) -> Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))
