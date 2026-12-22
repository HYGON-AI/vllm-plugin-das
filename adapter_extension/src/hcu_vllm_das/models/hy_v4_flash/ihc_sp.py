# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel iHC for TP4 prefill. Keep both original BF16 reductions.

Every worker sees the same leading dimension, including in compiled graphs.
Between Engram boundaries only the rank-owned rows of the residual and gates
are stored. Only pad the tail of the last shard to the common row count.
No rank-local dispatch, shape guard or TP rank is baked into the AOT graph.
"""
import torch
from torch.nn import functional as F

from vllm.distributed import get_tensor_model_parallel_rank
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.utils.torch_utils import direct_register_custom_op

from .flash_ihc_backend import _pre, _post
from .tp_policy import agree_tp4_fast_path


def _slice(n: int, rank: int) -> tuple[int, int, int]:
    width = (n + 3) // 4
    start = rank * width
    return start, min(start + width, n), width


def _restore(local, n, width):
    flat = local.view(local.shape[0], -1)
    if flat.shape[0] < width:
        flat = F.pad(flat, (0, 0, 0, width - flat.shape[0]))
    return sp_all_gather(flat)[:n].view(n, *local.shape[1:])


def _packed_rows(n):
    # Express the lower bound explicitly for AOT's stride guards. A singleton
    # is possible only when the input is a singleton.
    w = torch.sym_ite((n >= 6144) & (n <= 8192), (n + 3) // 4, n)
    return torch.sym_max(torch.sym_min(n, 2), w)


def _local(x, n, start, end, width):
    if x.shape[0] == n:
        return x[start:end]
    if x.shape[0] != width:
        raise ValueError("unexpected TP4 iHC residual length")
    return x[:end - start]


def _pack(x, width):
    if x.shape[0] == width:
        return x
    return F.pad(x, (0, 0) * (x.ndim - 1) + (0, width - x.shape[0]))


def pre(x: torch.Tensor, n: int, weight: torch.Tensor, scale: torch.Tensor,
        base: torch.Tensor, magnitude: float, hc_eps: float,
        norm_eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    args = weight, scale, base, magnitude, hc_eps, norm_eps
    if n < 6144 or n > 8192:
        if x.shape[0] != n:
            raise ValueError("unsharded iHC residual must have all tokens")
        return _pre(x, *args)
    start, end, width = _slice(n, get_tensor_model_parallel_rank())
    y, gates = _pre(_local(x, n, start, end, width), *args)
    return _restore(y, n, width), _pack(gates, width)


def _pre_fake(x, n, weight, scale, base, magnitude, hc_eps, norm_eps):
    return x.new_empty((n, x.shape[2])), scale.new_empty((_packed_rows(n), x.shape[1]))


def post(x: torch.Tensor, residual: torch.Tensor, gates: torch.Tensor,
         restore: bool) -> torch.Tensor:
    n = x.shape[0]
    if n < 6144 or n > 8192:
        return _post(x, residual, gates)
    start, end, width = _slice(n, get_tensor_model_parallel_rank())
    local = _local(residual, n, start, end, width)
    result = _post(x[start:end], local, gates[:end - start])
    if restore:
        return _restore(result, n, width)
    return _pack(result, width)


def _post_fake(x, residual, gates, restore):
    n = x.shape[0]
    rows = n if restore else _packed_rows(n)
    return residual.new_empty((rows, *residual.shape[1:]))


direct_register_custom_op("hcu_hyv4_sp_pre", pre, fake_impl=_pre_fake)
direct_register_custom_op("hcu_hyv4_sp_post", post, fake_impl=_post_fake)


def _uses_flash_experts(layers, method_cls):
    # The global quantization config stays CompressedTensorsConfig.
    # The HY4 backend is selected by HYV4FlashMoE at layer construction.
    # FusedMoEFactory returns a MoERunner. The routed experts own the
    # quantization method, regardless of the shared experts' precision.
    experts = [
        getattr(getattr(layer.mlp, "experts", None), "routed_experts", None)
        for layer in layers if getattr(layer, "block_type", None) == "moe"
    ]
    return len(experts) == 41 and all(
        type(getattr(expert, "quant_method", None)) is method_cls
        for expert in experts
    )


def install(model, config):
    from .flash_ihc_backend import _FlashHCPre, _FlashHCPost
    from .aiter_w4a8_moe import HYV4FlashAiterW4A8Method

    parallel = config.parallel_config
    if parallel.tensor_parallel_size != 4:
        return
    layers = model.layers
    opt = config.additional_config
    bound = config.scheduler_config.max_num_batched_tokens
    enabled = agree_tp4_fast_path(
        4, bool(
            isinstance(opt, dict)
            and _uses_flash_experts(layers, HYV4FlashAiterW4A8Method)
            and parallel.data_parallel_size == parallel.pipeline_parallel_size == 1
            and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
            and not parallel.enable_expert_parallel and not parallel.enable_dbo
            and not getattr(parallel, 'enable_hc_sp', False)
            and config.attention_config.hisparse_config is not None
            and config.offload_config.uva.cpu_offload_gb == 0
            and config.offload_config.prefetch.offload_group_size == 0
            and bound == 8192 and len(layers) == 42 and model.enable_ihc
            and list(model.config.engram_layer_ids) == [2, 12, 22, 32]
            and all(
                type(hc.hc_pre) is _FlashHCPre and type(hc.hc_post) is _FlashHCPost
                and hc.hc_pre.hpc_op is None and hc.hc_post.hpc_op is None
                for layer in layers for hc in (layer.hc_attn_layer, layer.hc_mlp_layer)
            )
        ), require_80_cu=True,
    )
    # Include peer votes in normal and user-specified cache directories.
    if isinstance(opt, dict):
        config.additional_config = {**opt, "_hcu_hyv4_sp_prefill_v3": enabled}
    compilation = config.compilation_config
    if compilation.cache_dir:
        from pathlib import Path
        compilation.cache_dir = str(Path(compilation.cache_dir) / f"sp-prefill-v3-{int(enabled)}")
    if not enabled:
        return
    for index, layer in enumerate(layers):
        layer._sp_prefill = True
        for hc in (layer.hc_attn_layer, layer.hc_mlp_layer):
            hc.hc_pre._sp_prefill = hc.hc_post._sp_prefill = True
        # Engram consumes all residual rows. The final iHC head does too.
        layer.hc_mlp_layer.hc_post._sp_restore = (
            index + 1 == len(layers) or index + 2 in model.config.engram_layer_ids
        )
