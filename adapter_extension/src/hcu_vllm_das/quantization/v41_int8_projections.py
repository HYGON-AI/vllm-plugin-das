# SPDX-License-Identifier: Apache-2.0
"""Channel-INT8 output projections for the optional V4.1 W4A8 export."""
from types import MethodType

import torch
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from vllm.models.deepseek_v41.amd import rocm

from ..adapter_api import optional_adapter_module
from ..dsa_prefill_pages import active_prefill_pages
from .v41_int8_consumer import native_channel_int8_consumer

_WO_B_CONSUMER = rocm.DeepseekV41ROCMAiterMLAAttention._wo_b_after_wo_a
_WO_B_FORWARD = RowParallelLinear.forward


def _can_bypass_wo_b(self, wo_b, x) -> bool:
    if (torch.nn.modules.module._global_forward_hooks
            or torch.nn.modules.module._global_forward_pre_hooks
            or getattr(wo_b, '_forward_hooks', None)
            or getattr(wo_b, '_forward_pre_hooks', None)):
        return False
    if (rocm.DeepseekV41ROCMAiterMLAAttention._wo_b_after_wo_a is not _WO_B_CONSUMER
            or getattr(getattr(self, '_wo_b_after_wo_a', None), '__func__', None) is not _WO_B_CONSUMER):
        return False
    if (getattr(getattr(wo_b, 'forward', None), '__func__', None) is not _WO_B_FORWARD
            or getattr(wo_b, 'bias', None) is not None
            or getattr(wo_b, 'return_bias', False)
            or getattr(wo_b, 'skip_bias_add', False)
            or not (getattr(wo_b, 'input_is_parallel', True) or getattr(wo_b, 'tp_size', 1) == 1)
            or (getattr(wo_b, 'tp_size', 1) != 1 and getattr(wo_b, 'reduce_results', False))
            or not native_channel_int8_consumer(wo_b, allow_hcu_linear=True)):
        return False
    w_b = getattr(wo_b, 'weight', None)
    ws_b = getattr(wo_b, 'weight_scale', None)
    return (
        isinstance(w_b, torch.Tensor) and w_b.dtype == torch.int8
        and w_b.ndim == 2 and w_b.shape[0] == 8192 and w_b.shape[1] > 0
        and w_b.device == x.device
        and (w_b.is_contiguous() or w_b.t().is_contiguous())
        and isinstance(ws_b, torch.Tensor) and ws_b.dtype == torch.float32
        and ws_b.device == x.device
        and ws_b.shape in ((w_b.shape[1],), (w_b.shape[1], 1))
        and ws_b.is_contiguous()
    )


class _GroupedInt8Method(CompressedTensorsLinearMethod):
    def process_weights_after_loading(self, layer):
        # Grouped GEMM reads the original [group * rank, width] checkpoint order.
        if (layer.weight.dtype != torch.int8 or not layer.weight.is_contiguous()
                or layer.weight_scale.shape != (layer.weight.shape[0], 1)
                or not layer.weight_scale.is_contiguous()):
            raise ValueError("Invalid channel-INT8 WO-A weights or scales")


def _int8_o_proj(self, attn_out, positions):
    # The AMD attention backend has already applied inverse RoPE to these rows.
    rows = attn_out.shape[0]
    x = attn_out[:, :self.n_local_heads].reshape(rows, self.n_local_groups, self.wo_a.weight.shape[1])
    candidate = getattr(self, '_hcu_grouped_int8_candidate', None)
    if rows and candidate is not None:
        z = candidate(x, self.wo_a.weight, self.wo_a.weight_scale)
        if z is not None:
            return self._wo_b_after_wo_a(z.flatten(1))
    kernel = self._hcu_grouped_int8
    pages = active_prefill_pages()
    z = None
    if pages is not None and pages.complete_prompts and pages.has_cached_prefix:
        z = kernel.try_grouped_projection(x, self.wo_a.weight, self.wo_a.weight_scale)
    if z is None and rows and getattr(self, '_wo_b_scale', None) is None and x.dtype == torch.bfloat16:
        wo_b = getattr(self, 'wo_b', None)
        fused_fn = getattr(kernel, 'grouped_projection_quantized', None)
        if wo_b is not None and callable(fused_fn) and _can_bypass_wo_b(self, wo_b, x):
            quantized = fused_fn(x, self.wo_a.weight, self.wo_a.weight_scale)
            if quantized is not None:
                z_q, z_s = quantized
                return torch.ops.vllm.int8_scaled_mm_func(
                    z_q, wo_b.weight, z_s, wo_b.weight_scale, x.dtype, None
                )
    if z is None:
        z = kernel.grouped_projection(x, self.wo_a.weight, self.wo_a.weight_scale)
    return self._wo_b_after_wo_a(z.flatten(1))


def try_bind_grouped_wo_a(attn, quant_config, *, try_projection=None):
    kernel = optional_adapter_module('hcu_adapter.kernels.dsv41_grouped_int8_triton')
    if (kernel is None or not hasattr(kernel, 'grouped_projection')
            or not kernel.supports_grouped_projection(attn.wo_a.weight.device)):
        return False
    # The grouped kernel consumes checkpoint order. Install its load method
    # together with its forward so the upstream CT transpose cannot intervene.
    attn.wo_a.quant_method = _GroupedInt8Method(quant_config)
    attn._hcu_grouped_int8 = kernel
    if try_projection is not None:
        # Both providers consume the original checkpoint order. A candidate
        # preflight miss can use the existing grouped path with the same weights.
        attn._hcu_grouped_int8_candidate = try_projection
    attn._o_proj = MethodType(_int8_o_proj, attn)
    return True
