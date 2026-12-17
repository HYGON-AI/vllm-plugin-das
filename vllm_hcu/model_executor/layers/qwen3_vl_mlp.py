# SPDX-License-Identifier: Apache-2.0
"""Opt-in BF16 NN projections for Qwen3-VL-8B on gfx946."""

from functools import cache, partial
import inspect
import logging

import torch
from vllm.config import get_current_vllm_config_or_none

from vllm_hcu.platforms.hcu import on_gfx946

# (K, N) -> rows: (block M, block N, block K, K partitions, warps)
_TILES = {
    (4096, 24576): {16: (16, 256, 64, 1, 4)},
    (12288, 4096): {
        16: (16, 64, 64, 4, 4),
        64: (64, 64, 64, 4, 4),
        256: (128, 256, 32, 6, 8),
    },
}


@cache
def _bolt_gemm():
    try:
        from boltops.gemm import gemm_a16w16

        signature = inspect.signature(gemm_a16w16)
        if "config" in signature.parameters:
            signature.bind(None, None, backend="triton", config={})
            return partial(gemm_a16w16, backend="triton")

        # Newer BoltOps exposes explicit tile settings only on the Triton backend.
        signature.bind(None, None, backend="triton")
        from boltops.gemm.triton.gemm_a16w16 import gemm_a16w16 as triton_gemm
        from boltops.utility.arch_info import get_device_info

        inspect.signature(get_device_info).bind(0)
        inspect.signature(triton_gemm).bind(
            None, None, None, bias=None, activation=None, device=None, config={}
        )
    except (ImportError, OSError, TypeError, ValueError) as exc:
        logging.getLogger(__name__).warning(
            "Qwen3-VL BoltOps GEMM unavailable (%s), using torch.matmul", exc
        )
        return None

    def launch(x, w, *, config):
        out = x.new_empty((x.shape[0], w.shape[0]))
        with torch.cuda.device(x.device):
            triton_gemm(
                x, w, out, bias=None, activation=None,
                device=get_device_info(x.device.index), config=config,
            )
        return out

    return launch


def enabled() -> bool:
    cfg = get_current_vllm_config_or_none()
    selected = (
        cfg is not None
        and cfg.model_config is not None
        and getattr(cfg.model_config.hf_config, "model_type", None) == "qwen3_vl"
        and cfg.parallel_config.tensor_parallel_size == 1
        and on_gfx946()
    )
    if selected:
        # Resolve once at initialization. Keep the same custom-op graph even
        # without BoltOps so a cached graph can run with either backend.
        _bolt_gemm()
    return selected


def _matching_k(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return x.ndim == weight.ndim == 2 and x.shape[1] == weight.shape[0] > 0


def eligible(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        _matching_k(x, weight)
        and not torch.is_grad_enabled()
        and x.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and tuple(weight.shape) in _TILES
    )


@torch.library.custom_op("vllm_hcu::qwen3_vl_mlp", mutates_args=())
def project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if not _matching_k(x, weight):
        return torch.matmul(x, weight)
    # Keep the row count dynamic when vLLM traces the model with fullgraph.
    tile = _TILES.get(tuple(weight.shape), {}).get(x.shape[0])
    gemm = _bolt_gemm() if tile is not None else None
    if gemm is None:
        return torch.matmul(x, weight)

    bm, bn, bk, split, warps = tile
    config = dict(
        BLOCK_SIZE_M=bm,
        BLOCK_SIZE_N=bn,
        BLOCK_SIZE_K=bk,
        NUM_KSPLIT=split,
        SPLITK_BLOCK_SIZE=weight.shape[0] // split,
        GROUP_SIZE_M=1,
        num_warps=warps,
        num_stages=2,
        cache_modifier=".ca",
    )
    return gemm(x, weight.t(), config=config)


@project.register_fake
def _fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Meta matmul enforces the same shape constraints as eager fallback.
    return torch.matmul(x, weight)
