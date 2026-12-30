# SPDX-License-Identifier: Apache-2.0
"""Channel-INT8 output projections for the optional V4.1 W4A8 export."""
from types import MethodType

import torch
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)

from ..adapter_api import optional_adapter_module
from ..dsa_prefill_pages import active_prefill_pages


class _GroupedInt8Method(CompressedTensorsLinearMethod):
    def process_weights_after_loading(self, layer):
        # Grouped GEMM reads the original [group * rank, width] checkpoint order.
        if (layer.weight.dtype != torch.int8 or not layer.weight.is_contiguous()
                or layer.weight_scale.shape != (layer.weight.shape[0], 1)
                or not layer.weight_scale.is_contiguous()):
            raise ValueError("Invalid channel-INT8 WO-A weights or scales")


def _int8_o_proj(self, attn_out, positions):
    # The ROCm attention backend has already applied inverse RoPE to these rows.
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
