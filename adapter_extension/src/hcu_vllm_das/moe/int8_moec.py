# SPDX-License-Identifier: Apache-2.0
"""Use AITER's automatic W8A8 plans to choose one layout for ordinary CT TP."""
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
import os


class _NoPlan(RuntimeError):
    """Raw CT weights can still use the current kernel before preparation."""


@lru_cache(maxsize=512)
def _automatic(pid, device, query, tokens, geometry, dtype, quant_type):
    # Cache misses as well as hits. The raw ASM admission check needs the
    # vendor's original dict config, not a converted or synthesized plan.
    return query(tokens, *geometry, 0, dtype, quant_type, activation="silu", use_shuffle=0)


def _resolve(found, plan, tokens, geometry, dtype, quant_type, solution):
    values = getattr(plan, "config", None)
    # The verified MOE_C ABI uses a fixed GEMM2 permutation for both weights.
    # MODE and the M tile can change across calls. Padding or unknown layout
    # keys require requalification before the raw CT tensors can be replaced.
    if (not found or getattr(plan, "solution_type", None) != solution
            or getattr(plan, "quant_type", None) != quant_type
            or getattr(plan, "dtype", None) != dtype
            or getattr(plan, "need_shuffle", None) is not True
            or getattr(plan, "need_shuffle_scale", None) is not False
            or not isinstance(values, Mapping)
            or not set(values) <= {"MODE", "BLOCK_SIZE_M", "PADDED_K"}
            or type(values.get("MODE")) is not int or values["MODE"] <= 0
            or type(values.get("BLOCK_SIZE_M")) is not int or values["BLOCK_SIZE_M"] <= 0
            or values.get("PADDED_K") is not None):
        raise _NoPlan(f"No compatible shuffled AITER MOE_C W8A8 plan for M={tokens}, {geometry}")
    return plan


@lru_cache(maxsize=128)
def _select(pid, device, query, sizes, geometry, dtype, quant_type, solution):
    # Mixed grids must stay raw. A shuffled M on a raw grid must use the
    # existing whole-call fallback, never a different hand-selected plan.
    layout = _Layout(pid, device, query, geometry, dtype, quant_type, solution)
    if solution is None:
        return layout
    try:
        for tokens in sizes:
            layout.plan(tokens)
        # Graph sizes do not cover arbitrary eager prefills. Pin one compatible
        # vendor plan per power of two before changing either weight in place.
        # Any in-range batch can then be served in at most bit_length launches.
        blocks = tuple(layout.plan(1 << bit) for bit in range(max(sizes).bit_length()))
    except _NoPlan:
        return _Layout(pid, device, query, geometry, dtype, quant_type, None)
    return replace(layout, blocks=blocks)


@dataclass(frozen=True)
class _Layout:
    pid: int
    device: int
    query: object
    geometry: tuple
    dtype: object
    quant_type: object
    solution: object
    blocks: tuple = ()

    def lookup(self, tokens):
        return _automatic(self.pid, self.device, self.query, tokens, self.geometry,
                          self.dtype, self.quant_type)

    def raw(self, tokens):
        found, plan = self.lookup(tokens)
        if (not found or getattr(plan, "solution_type", None) not in ("asm", "triton")
                or getattr(plan, "quant_type", None) != self.quant_type
                or getattr(plan, "dtype", None) not in (None, self.dtype)
                or getattr(plan, "need_shuffle", None) is not False
                or getattr(plan, "need_shuffle_scale", None) is not False):
            return False, None
        return True, plan

    def plan(self, tokens):
        # After shuffling, a miss must never reach the raw ASM/Triton paths.
        return _resolve(*self.lookup(tokens), tokens, self.geometry, self.dtype,
                        self.quant_type, self.solution)

    def apply(self, x, w1, w2, weights, ids, scales):
        import torch
        from aiter.moe import aiter_moe
        from .int8_asm import _prepare_sorting_routes

        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("AITER W8A8 MOE_C requires int32 or int64 expert IDs")
        # Pure TP has no expert map. Mask invalid wide IDs before narrowing
        # exactly as ASM does, while leaving contiguous int32 routes in place.
        experts = self.geometry[0]
        routes, _ = _prepare_sorting_routes(ids, None, experts, experts)
        routes = routes.contiguous()

        def launch(hidden, scores, indices, plan):
            return aiter_moe(
                hidden, w1, w2, scores, indices, moe_config=plan, activation="silu",
                w1_scale=scales.w1_scale, w2_scale=scales.w2_scale,
                use_weight_shuffle=True, output_dtype=self.dtype,
            )

        try:
            plan = self.plan(x.shape[0])
        except _NoPlan:
            # No kernel has run. Slice only tokens and their corresponding
            # routes. A raw-layout operator cannot read these packed weights.
            if not self.blocks:
                raise
        else:
            return launch(x, weights, routes, plan)

        parts = []
        start = 0
        while start < x.shape[0]:
            bit = min((x.shape[0] - start).bit_length(), len(self.blocks)) - 1
            end = start + (1 << bit)
            parts.append(launch(x[start:end], weights[start:end], routes[start:end],
                                self.blocks[bit]))
            start = end
        return torch.cat(parts, dim=0)


def prepare(moe, layer):
    import torch
    from ..environment import optional_custom_ops_allowed

    p = moe.moe_parallel_config
    if (moe.moe_backend != "aiter" or p.use_ep or p.ep_size != 1
            or moe.in_dtype not in (torch.bfloat16, torch.float16) or moe.swiglu_limit not in (None, 0)
            or not optional_custom_ops_allowed()):
        return None

    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_w8a8_int8 as ct,
    )

    # IPC and model-specific subclasses own their layout and reload contracts.
    if type(layer.quant_method) is not ct.CompressedTensorsW8A8Int8MoEMethod:
        return None
    config = get_current_vllm_config_or_none()
    if config is None or config.load_config.load_format not in ("auto", "safetensors"):
        return None
    offload = config.offload_config
    if offload and (offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size):
        return None

    import aiter.moe as vendor
    geometry = (moe.num_experts, 2 * moe.intermediate_size_per_partition, moe.hidden_dim,
                moe.hidden_dim, moe.experts_per_token)
    solution = getattr(getattr(vendor, "MoeSolutionType", None), "MOE_C", None)
    shuffle = getattr(vendor, "aiter_moe_shfl_weight", None)
    if not callable(getattr(vendor, "aiter_moe", None)):
        return None
    if not callable(shuffle) or moe.in_dtype != torch.bfloat16:
        solution = None
    capture = config.compilation_config.cudagraph_capture_sizes or ()
    sizes = tuple(dict.fromkeys((1, moe.max_num_tokens, *capture)))
    layout = _select(os.getpid(), torch.cuda.current_device(), vendor.get_aiter_moe_config,
                     sizes, geometry, moe.in_dtype, vendor.MoeQuantType.W8A8, solution)
    if layout.solution is None:
        return layout
    originals = layer.w13_weight, layer.w2_weight
    packed = shuffle(*originals, layout.blocks[0], block_shape=None)
    if len(packed) != 2 or any(
        new.shape != raw.shape or new.dtype != raw.dtype or new.device != raw.device
        or not new.is_contiguous() for new, raw in zip(packed, originals)
    ):
        raise RuntimeError("AITER W8A8 shuffle changed the CT weight contract")
    # Preserve Core's reload/graph pointers. Only weights change, scales stay
    # in the checkpoint's original channel order and numerical domain.
    with torch.no_grad():
        for raw, new in zip(originals, packed):
            raw.copy_(new)
    return layout
