# SPDX-License-Identifier: Apache-2.0
"""Explicit Flash AITER channel INT4/token INT8 candidate.

CT owns parameter creation/loading and completeness checks. AITER owns native
layout preparation, routing and arithmetic. Its activation rounding differs
from the exact CT reference; full-model qualification is required separately.
"""
from types import SimpleNamespace
import math
import os

import torch
from vllm.logger import init_logger

from ...moe.aiter_fp8 import shared_plan
from .w4a8 import (
    HYV4FlashChannelW4A8Method,
    HYV4FlashW4A8Config,
    packed_byte_view,
    routed_reference,
)

logger = init_logger(__name__)


def ct_to_aiter_packed(value):
    """Losslessly convert CT offset/low-even nibbles to HIPC signed/high-even."""
    if value.dtype != torch.uint8 or value.ndim != 3 or not value.is_contiguous():
        raise ValueError('AITER packing needs contiguous uint8 [experts, N, K/2]')
    return (((value << 4) | (value >> 4)) ^ 0x88).contiguous()


def _device_supported(value):
    if value.device.type != 'cuda':
        return False
    arch = torch.cuda.get_device_properties(value.device).gcnArchName.split(':')[0]
    return arch in ('gfx938', 'gfx936')


def _vendor_api():
    from aiter.moe import (
        MoeQuantType, MoeSolutionType, aiter_moe, aiter_moe_shfl_weight,
        get_aiter_moe_config,
    )
    from hcu_adapter._base import Missing

    for value in (aiter_moe, aiter_moe_shfl_weight, get_aiter_moe_config):
        if isinstance(value, Missing) or not callable(value):
            raise RuntimeError('Requested AITER W4A8 native API is unavailable')
    return SimpleNamespace(execute=aiter_moe, prepare=aiter_moe_shfl_weight,
                           config=get_aiter_moe_config,
                           w4a8=MoeQuantType.W4A8, moe_c=MoeSolutionType.MOE_C)


def _raw_offload_vendor_api():
    # Explicit imports avoid treating the top-level fused_moe module as a
    # function. Missing requested providers and real kernel errors propagate.
    from aiter import QuantType
    from aiter.fused_moe import fused_moe
    from aiter.fused_moe_layout import fused_moe_prepare_weights
    from aiter.moe import MoeQuantType, get_aiter_moe_config
    from hcu_adapter._base import Missing

    for value in (fused_moe, fused_moe_prepare_weights, get_aiter_moe_config):
        if isinstance(value, Missing) or not callable(value):
            raise RuntimeError('Requested AITER W4A8 public API is unavailable')
    return SimpleNamespace(execute=fused_moe, prepare=fused_moe_prepare_weights,
                           config=get_aiter_moe_config, quant_type=QuantType.per_Token,
                           w4a8=MoeQuantType.W4A8)


def _identity(layer):
    return tuple((id(p), p.data_ptr(), tuple(p.shape), tuple(p.stride()), p.dtype, p.device)
                 for p in (layer.w13_weight_packed, layer.w2_weight_packed,
                           layer.w13_weight_scale, layer.w2_weight_scale))


def _parameter_schema(layer):
    return tuple((tuple(p.shape), tuple(p.stride()), p.dtype)
                 for p in (layer.w13_weight_packed, layer.w2_weight_packed,
                           layer.w13_weight_scale, layer.w2_weight_scale))


def _unique_padded_route_ids(ids):
    """Fill padding with distinct unused IDs, retaining Core's valid routes.

    The native sorter has one mesh cell per (expert, token), so repeated IDs
    lose route slots even when their weights are zero. Core's valid top-k IDs
    are distinct. Among K candidate IDs there are always enough unused IDs for
    K minus the valid-slot count. All masks/ranks stay on the device.
    """
    valid = ids >= 0
    candidates = torch.arange(ids.shape[1], device=ids.device, dtype=ids.dtype)
    blocked = (ids[:, :, None] == candidates).any(dim=1)
    free_rank = (~blocked).to(torch.int32).cumsum(-1) - 1
    pad_rank = (~valid).to(torch.int32).cumsum(-1) - 1
    match = (free_rank[:, None, :] == pad_rank[:, :, None]) & (~blocked[:, None, :])
    dummy = (match.to(ids.dtype) * candidates).sum(-1).to(ids.dtype)
    return torch.where(valid, ids, dummy).to(torch.int32)


class HYV4FlashAiterW4A8Config(HYV4FlashW4A8Config):
    """Inherit serialized CT admission, overriding only admitted routed experts."""

    def get_quant_method(self, layer, prefix):
        method = super().get_quant_method(layer, prefix)
        if isinstance(method, HYV4FlashChannelW4A8Method):
            if layer.moe_config.moe_backend != 'aiter':
                raise ValueError('Flash AITER W4A8 requires explicit moe_backend=aiter')
            return HYV4FlashAiterW4A8Method(layer.moe_config)
        return method


class _MissingShape(RuntimeError):
    """AITER reported no plan. Malformed plans and launch errors still propagate."""


def _w4a8_config(query, tokens, experts, intermediate, hidden, topk, quant_type, solution):
    ok, config = query(
        tokens, experts, 2 * intermediate, hidden, hidden, topk, 0, torch.bfloat16,
        quant_type, activation='silu', gated=True, spec_sol_type=solution,
    )
    if (not ok or config.solution_type != solution or config.quant_type != quant_type
            or config.dtype != torch.bfloat16 or not config.need_shuffle
            or config.need_shuffle_scale):
        error = RuntimeError if ok else _MissingShape
        raise error(
            'AITER MOE_C W4A8 configuration unavailable/incompatible: '
            f'M={tokens}, E={experts}, N={intermediate}, K={hidden}, topk={topk}')
    return config


def _tile_routes(ids, rank, offsets, remote):
    local = ids - rank * 128
    in_range = (local >= 0) & (local < 128)
    return torch.where(in_range, local + offsets, remote).reshape(-1, 16)


def _split_gate_up(tensor, parts):
    # CT stores the two projections consecutively per expert. Each local
    # tile must include the matching rows of both projections and scales.
    experts, rows, tail = tensor.shape
    return (tensor.view(experts, 2, parts, rows // (2 * parts), tail)
            .permute(2, 0, 1, 3, 4).contiguous()
            .view(parts, experts, rows // parts, tail))


def _split_down(tensor, parts):
    experts, hidden, packed = tensor.shape
    return (tensor.view(experts, hidden, parts, packed // parts)
            .permute(2, 0, 1, 3).contiguous())


def _prefill_geometry(method, experts):
    if method.hidden != 1536 or method.moe.experts_per_token != 16:
        return False
    if method._expert_parallel:
        return experts == 128 and method._partitions == 4 and method.intermediate == 1536
    return experts == 512 and method.moe.tp_size == 4 and method.intermediate == 384


def _prefill_supported(values, weights, ids, *, expert_parallel=True):
    # Retain EP decode tiling. Very short TP decodes show no consistent gain.
    minimum = 4096 if expert_parallel else 96
    return (
        minimum <= values.shape[0] <= 8192
        and ids.dtype == torch.int32
        and values.is_contiguous() and weights.is_contiguous() and ids.is_contiguous()
        and not os.getenv('WHICH_TO_TEST')
        and os.getenv('AITER_PTQ_I8_BACKEND', 'auto') == 'auto'
        and os.getenv('AITER_PTQ_I8_HIP_MAX_ELEMS', '25000000') == '25000000'
    )


class HYV4FlashAiterW4A8Method(HYV4FlashChannelW4A8Method):
    """Use the exact CT loader ABI and a single postload native packed owner."""

    _supports_ep = True
    _use_packed_routes = False
    _expert_parallel = False

    def _check_graph_worker(self, device):
        from .fullgraph_runner import _require_qualified_graph_worker

        if self._expert_parallel:
            props = torch.cuda.get_device_properties(device)
            if (props.gcnArchName.split(':')[0], props.multi_processor_count) != ('gfx936', 80):
                raise NotImplementedError('Flash W4A8 EP requires gfx936/80CU')
        physical_tp = self.moe.ep_size if self._expert_parallel else self.moe.tp_size
        _require_qualified_graph_worker(physical_tp, device)

    @property
    def _partitions(self):
        # EP changes expert ownership, not the intermediate quantization
        # domain. Use the same 384-channel blocks as TP4 on gfx936. This
        # also avoids relying on a vendor plan for N=K=1536.
        return self.moe.ep_size if self._expert_parallel else 1

    def _config_for_tokens(self, tokens):
        return shared_plan(
            self._api.config, _w4a8_config, tokens, self._experts,
            self.intermediate // self._partitions,
            self.hidden, self.moe.experts_per_token, self._api.w4a8, self._api.moe_c,
        )

    def create_weights(self, layer, *args, **kwargs):
        if self.moe.moe_backend != 'aiter':
            raise ValueError('Flash AITER W4A8 requires explicit moe_backend=aiter')
        from vllm.config import get_current_vllm_config
        from ...environment import fp8_fusions_enabled
        from .quantization import _validate_aiter_w4a8_weight_residency

        self._use_packed_routes = fp8_fusions_enabled()

        # Core only guarantees its current config while constructing weights.
        self._raw_offload = _validate_aiter_w4a8_weight_residency(
            get_current_vllm_config()
        )
        self._expert_parallel = self.moe.moe_parallel_config.use_ep
        if self._expert_parallel and self._raw_offload:
            raise NotImplementedError('Flash W4A8 EP requires resident expert weights')
        return super().create_weights(layer, *args, **kwargs)

    def validate_weight_update(self, layer, *, operation):
        # Native repacking replaces CT storage and is deliberately one-shot.
        raise NotImplementedError(f"AITER W4A8 requires restart for {operation}")

    def process_weights_after_loading(self, layer):
        if getattr(self, '_weights_processed', False) or getattr(self, '_prepared', None) is not None:
            raise RuntimeError('AITER W4A8 weights already processed; cannot repack')
        if self.moe.moe_backend != 'aiter':
            raise ValueError('Flash AITER W4A8 requires explicit moe_backend=aiter')
        if not _device_supported(layer.w13_weight_packed):
            raise NotImplementedError('Flash AITER W4A8 requires gfx938 or gfx936')
        if self._graph_admitted:
            self._check_graph_worker(layer.w13_weight_packed.device)
        if self._expert_parallel:
            # The AITER sorter consumes global IDs and a canonical -1/local
            # map. Reject 0/1 masks and shuffled ownership before capture.
            mapping = layer.expert_map
            start = self.moe.ep_rank * 128
            expected = torch.full((512,), -1, dtype=torch.int32,
                                  device=layer.w13_weight_packed.device)
            expected[start:start + 128] = torch.arange(128, device=expected.device)
            if (mapping is None or mapping.dtype != torch.int32
                    or mapping.device != expected.device or not mapping.is_contiguous()
                    or not torch.equal(mapping, expected)):
                raise ValueError('Flash W4A8 EP requires the canonical linear expert map')
        super().process_weights_after_loading(layer)
        self._weights_processed = False
        raw_offload = getattr(self, '_raw_offload', False)
        api = _raw_offload_vendor_api() if raw_offload else _vendor_api()
        limit = layer.swiglu_limit
        if limit is not None and (type(limit) not in (float, int) or not math.isfinite(limit) or limit <= 0):
            raise ValueError('AITER W4A8 requires a positive SwiGLU clamp or None')
        experts = layer.w13_weight_packed.shape[0]
        if not 0 < self.moe.experts_per_token <= experts:
            raise ValueError('AITER W4A8 requires 0 < topk <= number of experts')
        self._api, self._experts = api, experts
        self._triton_fallback = False
        if raw_offload:
            ok, _ = api.config(
                1, experts, 2 * self.intermediate, self.hidden, self.hidden,
                self.moe.experts_per_token, 0, torch.bfloat16, api.w4a8,
                activation='silu', gated=True,
            )
            if not ok:
                self._triton_fallback = True
        else:
            try:
                vendor_config = self._config_for_tokens(1)
                self._config_for_tokens(self.moe.max_num_tokens)
            except _MissingShape:
                self._triton_fallback = True
        if self._triton_fallback:
            # Retain CT encoding and scales. EP needs the same independent
            # activation quantizers as TP4, including after SwiGLU.
            if self._expert_parallel:
                parts = self._partitions
                for param in (layer.w13_weight_packed, layer.w13_weight_scale):
                    param.data = _split_gate_up(param, parts).view_as(param)
                down = layer.w2_weight_packed
                down.data = _split_down(down, parts).view_as(down)
            self._weights_processed = True
            self._limit = limit
            self._lifecycle = None if raw_offload else _identity(layer)
            self._schema = _parameter_schema(layer)
            logger.info_once(
                "HYV4 W4A8 has no AITER configuration for E=%d N=%d K=%d, using Triton MoE",
                experts, self.intermediate // self._partitions, self.hidden,
            )
            return
        w1 = ct_to_aiter_packed(packed_byte_view(layer.w13_weight_packed))
        w2 = ct_to_aiter_packed(packed_byte_view(layer.w2_weight_packed))
        if raw_offload:
            # Preserve the existing raw-layout CPU weight-offload contract.
            w1, w2, prepared = api.prepare(
                w1, w2, quant_type=api.quant_type,
                w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
                dtype=torch.bfloat16, topk=self.moe.experts_per_token,
                activation='silu', quant_dtype_a=torch.int8, backend='auto',
                max_num_tokens=self.moe.max_num_tokens,
            )
        else:
            scale1 = layer.w13_weight_scale
            if self._expert_parallel:
                # Store a single contiguous owner for each parameter.
                # Prepare the slices once. Forward only reads aliased views.
                parts = self._partitions
                gates = _split_gate_up(w1, parts)
                downs = _split_down(w2, parts)
                scale1 = _split_gate_up(scale1, parts).view_as(scale1)
                packed = [api.prepare(g.view(torch.int8), d.view(torch.int8), vendor_config)
                          for g, d in zip(gates, downs)]
                w1 = torch.stack([p[0] for p in packed])
                w2 = torch.stack([p[1] for p in packed])
            else:
                w1, w2 = api.prepare(w1.view(torch.int8), w2.view(torch.int8),
                                     vendor_config)
            # Native W4A8 expands signed nibbles into the high bits of INT8.
            # Compensate x16 exactly once, in FP32 channel scales at postload.
            prepared = SimpleNamespace(
                layout='moe_c_w4a8',
                w1_scale=(scale1.float() / 16).contiguous(),
                w2_scale=(layer.w2_weight_scale.float() / 16).contiguous(),
            )
        if raw_offload and prepared.layout != 'raw':
            raise NotImplementedError('AITER W4A8 CPU weight offload requires raw prepared layout')
        if any(w.dtype not in (torch.int8, torch.uint8, torch.int32, torch.uint32) for w in (w1, w2)):
            raise RuntimeError('AITER W4A8 preparation must retain packed integer weights')
        # Keep Parameter objects/loader attributes, replacing their CT storage
        # once before Graph capture. Prepared views share native storage; the
        # old full-model CT packed storage is not retained as another copy.
        # Preserve CT's INT32 Parameter dtype and element-count ABI as well as
        # its Python owner; the uint8 native views alias these same bytes.
        owned1 = w1.view(layer.w13_weight_packed.dtype)
        owned2 = w2.view(layer.w2_weight_packed.dtype)
        if self._expert_parallel:
            owned1 = owned1.view_as(layer.w13_weight_packed)
            owned2 = owned2.view_as(layer.w2_weight_packed)
        layer.w13_weight_packed.data = owned1
        layer.w2_weight_packed.data = owned2
        layer.w13_weight_scale.data = prepared.w1_scale
        layer.w2_weight_scale.data = prepared.w2_scale
        # Core restores CPU owners after this postload scope and functional_call
        # swaps in fresh device tensors during forward. Raw mode must not retain
        # the temporary GPU weights or PreparedMoe's strong scale references.
        self._native_weights = None if raw_offload else (w1, w2)
        self._batched_tiles = None
        self._prefill = None
        if (not raw_offload and self._use_packed_routes and limit == 10.0
                and w1.is_cuda and w1.dtype == w2.dtype == torch.int8
                and _prefill_geometry(self, experts)):
            props = torch.cuda.get_device_properties(w1.device)
            if (props.gcnArchName.split(':')[0], props.multi_processor_count) == ('gfx936', 80):
                from .ep_prefill import resolve_prefill

                self._prefill = resolve_prefill()
        if (self._expert_parallel and self._use_packed_routes
                and self.intermediate == self.hidden == 1536):
            device = w1.device
            local = torch.arange(528, dtype=torch.int32, device=device)
            local[512:] = -1
            offsets = torch.arange(4, dtype=torch.int32, device=device) * 128
            self._batched_tiles = SimpleNamespace(
                w1=w1.flatten(0, 1), w2=w2.flatten(0, 1),
                scales=layer.w13_weight_scale.view(512, 768, 1),
                down_scales=layer.w2_weight_scale.repeat(4, 1, 1),
                expert_map=local, offsets=offsets.view(4, 1, 1),
                remote=torch.arange(512, 528, dtype=torch.int32, device=device),
            )
        self._prepared = None if raw_offload else prepared
        self._api = api
        self._limit = limit
        self._lifecycle = None if raw_offload else _identity(layer)
        self._schema = _parameter_schema(layer)
        self._weights_processed = True
        logger.info_once(
            'HY4 W4A8 MoE: backend=%s E=%s N=%s K=%s topk=%s layout=%s',
            'fused_moe (CPU weight offload)' if raw_offload else 'aiter_moe/moe_c',
            experts, self.intermediate, self.hidden,
            self.moe.experts_per_token, prepared.layout,
        )

    def _prepare_routes(self, x, topk_weights, topk_ids, experts):
        if (
            self._use_packed_routes
            and experts == 512 and x.shape[1] == 1536 and topk_ids.shape[1] == 16
            and 0 < x.shape[0] < 2**20 and x.is_cuda
            and x.is_contiguous() and topk_weights.is_contiguous() and topk_ids.is_contiguous()
            and torch.cuda.get_device_properties(x.device).gcnArchName.split(':')[0] == 'gfx936'
        ):
            from ...moe.packed_routes import prepare_routes

            return prepare_routes(x, topk_weights, topk_ids, experts=experts)
        return self._prepare_routes_reference(x, topk_weights, topk_ids, experts)

    @staticmethod
    def _prepare_routes_reference(x, topk_weights, topk_ids, experts):
        torch._assert_async(torch.all((topk_ids >= -1) & (topk_ids < experts)),
                            'AITER W4A8 expert ID out of range')
        valid = topk_ids >= 0
        active = (valid & (topk_weights != 0)).any(dim=1, keepdim=True)
        # Core Graph padding may contain -1 routes, NaN weights/activations.
        # Mask both operands before multiplication and keep all padding on GPU.
        values = torch.where(active, x, 0)
        weights = torch.where(valid, topk_weights, 0)
        ids = _unique_padded_route_ids(topk_ids)
        return values, weights, ids, active

    def _run_batched_tiles(self, values, weights, ids):
        # Each token visits four disjoint banks of 128 local expert tiles.
        # Distinct masked IDs retain the sorter's per-token uniqueness.
        b = self._batched_tiles
        tokens = ids.shape[0]
        try:
            plan = shared_plan(
                self._api.config, _w4a8_config, tokens * 4, 512, 384, 1536, 16,
                self._api.w4a8, self._api.moe_c,
            )
        except _MissingShape:
            # The optional E=512 fusion uses the prepared E=128 tiles.
            # Reuse them separately. CT storage is no longer available.
            return None
        routes = _tile_routes(ids, self.moe.ep_rank, b.offsets, b.remote)
        out = self._api.execute(
            values.repeat(4, 1), b.w1, b.w2, weights.repeat(4, 1), routes,
            moe_config=plan, activation='silu', w1_scale=b.scales, w2_scale=b.down_scales,
            use_weight_shuffle=True, output_dtype=torch.bfloat16, gemm1_limit=self._limit,
            global_num_experts=528, expert_map=b.expert_map,
        )
        return out.view(4, tokens, self.hidden).sum(0, dtype=torch.float32).to(values.dtype)

    def _mask_output(self, result, active):
        if (self._use_packed_routes and self._prefill is not None
                and result.ndim == 2 and result.shape[1] == 1536
                and 0 < result.shape[0] <= 768 and result.is_cuda
                and result.dtype == torch.bfloat16 and result.is_contiguous()
                and active.shape == (result.shape[0], 1) and active.dtype == torch.bool
                and active.device == result.device and active.is_contiguous()):
            from ...moe.packed_routes import mask_inactive

            return mask_inactive(result, active)
        return torch.where(active, result, 0)

    def _triton_ep(self, layer, x, weights, ids):
        # The packed parameters own contiguous tile-major CT storage. No
        # weight copies or new collectives belong in the decode loop.
        parts, experts = self._partitions, self._experts
        gates = packed_byte_view(layer.w13_weight_packed).view(parts, experts, -1, self.hidden // 2)
        downs = packed_byte_view(layer.w2_weight_packed).view(parts, experts, self.hidden, -1)
        scales = layer.w13_weight_scale.view(parts, experts, -1, 1)
        return routed_reference(
            x, weights, ids, gates, downs, scales, layer.w2_weight_scale,
            swiglu_limit=self._limit,
        )

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        raw_offload = getattr(self, '_raw_offload', False)
        triton = getattr(self, '_triton_fallback', False)
        if not self._weights_processed or (
                not raw_offload and not triton and getattr(self, '_prepared', None) is None):
            raise RuntimeError('AITER W4A8 weights must be processed after CT loading')
        if (not raw_offload and _identity(layer) != self._lifecycle) or layer.swiglu_limit != self._limit:
            raise RuntimeError('AITER W4A8 storage/lifecycle changed; rebuild the method')
        if raw_offload and (
            _parameter_schema(layer) != self._schema
            or any(p.device != x.device for p in (
                layer.w13_weight_packed, layer.w2_weight_packed,
                layer.w13_weight_scale, layer.w2_weight_scale,
            ))
        ):
            raise RuntimeError('AITER W4A8 raw offload parameter schema/device changed')
        if x.dtype != torch.bfloat16 or not _device_supported(x):
            raise ValueError('AITER W4A8 requires gfx938 or gfx936 BF16 activations')
        if (x.ndim != 2 or x.shape[1] != self.hidden or x.shape[0] > self.moe.max_num_tokens
                or topk_ids.shape != topk_weights.shape or topk_ids.ndim != 2
                or topk_ids.shape != (x.shape[0], self.moe.experts_per_token)
                or topk_ids.dtype not in (torch.int32, torch.int64)
                or topk_weights.dtype != torch.float32
                or topk_ids.device != x.device or topk_weights.device != x.device):
            raise ValueError('Invalid AITER W4A8 activation/router shape, dtype or capacity')
        if torch.cuda.is_current_stream_capturing() and not self._graph_admitted:
            raise RuntimeError('Eager AITER W4A8 configuration cannot capture a Graph')
        if x.shape[0] == 0:
            return torch.empty_like(x)
        if triton:
            if self._expert_parallel:
                # The CT reader expects local IDs and -1 for every remote route.
                torch._assert_async(torch.all((topk_ids >= -1) & (topk_ids < 512)),
                                    'W4A8 EP expert ID out of range')
                local = topk_ids - self.moe.ep_rank * self._experts
                topk_ids = torch.where((local >= 0) & (local < self._experts), local, -1)
                return self._triton_ep(layer, x, topk_weights, topk_ids)
            return super().apply(layer, x, topk_weights, topk_ids,
                                 shared_experts, shared_experts_input)
        # Plan GEMMs with local E=128, but validate routes in the global
        # domain so remote experts and Graph padding remain distinguishable.
        experts = layer.w13_weight_packed.shape[0]
        if self._expert_parallel:
            experts = self.moe.num_logical_experts
        values, weights, ids, active = self._prepare_routes(
            x, topk_weights, topk_ids, experts,
        )
        if raw_offload:
            native_weights = (packed_byte_view(layer.w13_weight_packed),
                              packed_byte_view(layer.w2_weight_packed))
            scales = dict(w1_scale=layer.w13_weight_scale,
                          w2_scale=layer.w2_weight_scale)
        else:
            native_weights = self._native_weights
        if self._prefill is not None and _prefill_supported(
            values, weights, ids, expert_parallel=self._expert_parallel,
        ):
            result = self._prefill(self, layer, values, weights, ids)
            if result is not None:
                return self._mask_output(result, active)
        if self._batched_tiles is not None and x.shape[0] in (6, 12, 24, 48, 96, 192):
            result = self._run_batched_tiles(values, weights, ids)
            if result is not None:
                return self._mask_output(result, active)
        if raw_offload:
            result = self._api.execute(
                values, *native_weights, weights, ids,
                quant_type=self._api.quant_type, quant_dtype_a=torch.int8,
                gemm1_limit=self._limit, prepared=None, **scales,
            )
        elif self._expert_parallel:
            config = self._config_for_tokens(x.shape[0])
            scales = layer.w13_weight_scale.view(self._partitions, self._experts, -1, 1)
            # Sum local tiles in FP32. Core still owns the one cross-rank
            # reduction of the routed output (including all-remote rows).
            result = None
            for i in range(self._partitions):
                partial = self._api.execute(
                    values, native_weights[0][i], native_weights[1][i], weights, ids,
                    moe_config=config, activation='silu',
                    w1_scale=scales[i], w2_scale=layer.w2_weight_scale,
                    use_weight_shuffle=True, output_dtype=torch.bfloat16,
                    gemm1_limit=self._limit, global_num_experts=experts,
                    expert_map=layer.expert_map,
                )
                if result is None:
                    result = partial.float()
                else:
                    result.add_(partial)
            result = result.to(x.dtype)
        else:
            result = self._api.execute(
                values, *native_weights, weights, ids,
                moe_config=self._config_for_tokens(x.shape[0]), activation='silu',
                w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
                use_weight_shuffle=True, output_dtype=torch.bfloat16,
                gemm1_limit=self._limit,
            )
        return self._mask_output(result, active)
