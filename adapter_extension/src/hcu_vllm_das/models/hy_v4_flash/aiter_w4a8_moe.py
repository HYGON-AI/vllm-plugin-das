# SPDX-License-Identifier: Apache-2.0
"""Explicit Flash AITER channel INT4/token INT8 candidate.

CT owns parameter creation/loading and completeness checks. AITER owns native
layout preparation, routing and arithmetic. Its activation rounding differs
from the exact CT reference; full-model qualification is required separately.
"""
from types import SimpleNamespace
import math

import torch
from vllm.logger import init_logger

from .w4a8 import (
    HYV4FlashChannelW4A8Method,
    HYV4FlashW4A8Config,
    packed_byte_view,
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


class HYV4FlashAiterW4A8Method(HYV4FlashChannelW4A8Method):
    """Use the exact CT loader ABI and a single postload native packed owner."""

    def _config_for_tokens(self, tokens):
        if tokens not in self._configs:
            ok, config = self._api.config(
                tokens, self._experts, 2 * self.intermediate, self.hidden,
                self.hidden, self.moe.experts_per_token, 0, torch.bfloat16,
                self._api.w4a8, activation='silu', gated=True,
                spec_sol_type=self._api.moe_c,
            )
            if (not ok or config.solution_type != self._api.moe_c
                    or config.quant_type != self._api.w4a8
                    or config.dtype != torch.bfloat16
                    or not config.need_shuffle or config.need_shuffle_scale):
                raise RuntimeError(
                    'AITER MOE_C W4A8 configuration unavailable/incompatible: '
                    f'M={tokens}, E={self._experts}, N={self.intermediate}, '
                    f'K={self.hidden}, topk={self.moe.experts_per_token}')
            self._configs[tokens] = config
        return self._configs[tokens]

    def create_weights(self, layer, *args, **kwargs):
        if self.moe.moe_backend != 'aiter':
            raise ValueError('Flash AITER W4A8 requires explicit moe_backend=aiter')
        from vllm.config import get_current_vllm_config
        from .quantization import _validate_aiter_w4a8_weight_residency
        from .tp_dp_runtime import moe_input_capacity

        # Core only guarantees its current config while constructing weights.
        config = get_current_vllm_config()
        self._raw_offload = _validate_aiter_w4a8_weight_residency(
            config
        )
        result = super().create_weights(layer, *args, **kwargs)
        self._max_input_tokens = moe_input_capacity(config, self.moe)
        return result

    def process_weights_after_loading(self, layer):
        if getattr(self, '_weights_processed', False) or getattr(self, '_prepared', None) is not None:
            raise RuntimeError('AITER W4A8 weights already processed; cannot repack')
        if self.moe.moe_backend != 'aiter':
            raise ValueError('Flash AITER W4A8 requires explicit moe_backend=aiter')
        if not _device_supported(layer.w13_weight_packed):
            raise NotImplementedError('Flash AITER W4A8 requires gfx938 or gfx936')
        if self._graph_admitted:
            from .fullgraph_runner import _require_qualified_graph_worker

            _require_qualified_graph_worker(
                self.moe.tp_size, layer.w13_weight_packed.device)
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
        # Core gathers PCP rows before this method and reduce-scatters after it.
        # Its scheduler cap describes one shard, not the gathered expert input.
        self._max_num_tokens = self.moe.max_num_tokens
        if (self.moe.pcp_size > 1
                and not self.moe.moe_parallel_config.use_all2all_kernels):
            self._max_num_tokens *= self.moe.pcp_size
        self._max_num_tokens = max(self._max_num_tokens, getattr(self, '_max_input_tokens', 0))
        self._api, self._experts, self._configs = api, experts, {}
        if raw_offload:
            ok, self._vendor_config = api.config(
                1, experts, 2 * self.intermediate, self.hidden, self.hidden,
                self.moe.experts_per_token, 0, torch.bfloat16, api.w4a8,
                activation='silu', gated=True,
            )
            if not ok:
                raise RuntimeError('AITER has no W4A8 configuration for these experts')
        else:
            self._vendor_config = self._config_for_tokens(1)
            self._config_for_tokens(self._max_num_tokens)
        w1 = ct_to_aiter_packed(packed_byte_view(layer.w13_weight_packed))
        w2 = ct_to_aiter_packed(packed_byte_view(layer.w2_weight_packed))
        if raw_offload:
            # Preserve the existing raw-layout CPU weight-offload contract.
            w1, w2, prepared = api.prepare(
                w1, w2, quant_type=api.quant_type,
                w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
                dtype=torch.bfloat16, topk=self.moe.experts_per_token,
                activation='silu', quant_dtype_a=torch.int8, backend='auto',
                max_num_tokens=self._max_num_tokens,
            )
        else:
            w1, w2 = api.prepare(w1.view(torch.int8), w2.view(torch.int8),
                                 self._vendor_config)
            # Native W4A8 expands signed nibbles into the high bits of INT8.
            # Compensate x16 exactly once, in FP32 channel scales at postload.
            prepared = SimpleNamespace(
                layout='moe_c_w4a8',
                w1_scale=(layer.w13_weight_scale.float() / 16).contiguous(),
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
        layer.w13_weight_packed.data = owned1
        layer.w2_weight_packed.data = owned2
        layer.w13_weight_scale.data = prepared.w1_scale
        layer.w2_weight_scale.data = prepared.w2_scale
        # Core restores CPU owners after this postload scope and functional_call
        # swaps in fresh device tensors during forward. Raw mode must not retain
        # the temporary GPU weights or PreparedMoe's strong scale references.
        self._native_weights = None if raw_offload else (w1, w2)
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

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        raw_offload = getattr(self, '_raw_offload', False)
        if not self._weights_processed or (not raw_offload and getattr(self, '_prepared', None) is None):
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
        if (x.ndim != 2 or x.shape[1] != self.hidden or x.shape[0] > self._max_num_tokens
                or topk_ids.shape != topk_weights.shape or topk_ids.ndim != 2
                or topk_ids.shape != (x.shape[0], self.moe.experts_per_token)
                or topk_ids.dtype not in (torch.int32, torch.int64)
                or topk_weights.dtype != torch.float32
                or topk_ids.device != x.device or topk_weights.device != x.device):
            raise ValueError(
                'Invalid AITER W4A8 activation/router shape, dtype or capacity: '
                f'x={tuple(x.shape)} {x.dtype} {x.device}, '
                f'ids={tuple(topk_ids.shape)} {topk_ids.dtype} {topk_ids.device}, '
                f'weights={tuple(topk_weights.shape)} {topk_weights.dtype} {topk_weights.device}, '
                f'capacity={self._max_num_tokens}, pcp_size={self.moe.pcp_size}')
        if torch.cuda.is_current_stream_capturing() and not self._graph_admitted:
            raise RuntimeError('Eager AITER W4A8 configuration cannot capture a Graph')
        if x.shape[0] == 0:
            return torch.empty_like(x)
        experts = layer.w13_weight_packed.shape[0]
        # Core Graph padding may contain -1 routes, NaN weights/activations.
        # Mask both operands before multiplication and keep all padding on GPU.
        if not raw_offload and x.is_cuda and self.hidden == 1536 and self.moe.experts_per_token == 16:
            from .w4a8_route_prepare import prepare_native_w4a8_routes

            values, weights, ids, active = prepare_native_w4a8_routes(
                x, topk_weights, topk_ids, experts,
            )
        else:
            torch._assert_async(torch.all((topk_ids >= -1) & (topk_ids < experts)),
                                'AITER W4A8 expert ID out of range')
            valid = topk_ids >= 0
            active = (valid & (topk_weights != 0)).any(dim=1, keepdim=True)
            values = torch.where(active, x, 0)
            weights = torch.where(valid, topk_weights, 0)
            ids = _unique_padded_route_ids(topk_ids)
        if raw_offload:
            native_weights = (packed_byte_view(layer.w13_weight_packed),
                              packed_byte_view(layer.w2_weight_packed))
            scales = dict(w1_scale=layer.w13_weight_scale,
                          w2_scale=layer.w2_weight_scale)
        else:
            native_weights = self._native_weights
        if raw_offload:
            result = self._api.execute(
                values, *native_weights, weights, ids,
                quant_type=self._api.quant_type, quant_dtype_a=torch.int8,
                gemm1_limit=self._limit, prepared=None, **scales,
            )
        else:
            result = self._api.execute(
                values, *native_weights, weights, ids,
                moe_config=self._config_for_tokens(x.shape[0]), activation='silu',
                w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
                use_weight_shuffle=True, output_dtype=torch.bfloat16,
                gemm1_limit=self._limit,
            )
        return torch.where(active, result, 0)
