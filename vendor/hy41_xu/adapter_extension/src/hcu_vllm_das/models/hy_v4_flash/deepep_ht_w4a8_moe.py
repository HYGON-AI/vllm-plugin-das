# SPDX-License-Identifier: Apache-2.0
"""Flash-local CT method reusing the existing HIPC/DeepEP HT providers."""

from copy import copy
from functools import partial

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts, modular_kernel as mk
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

from ...quantization.ct_w4a8_method import HcuCTW4A8MoEMethod
from .deepep_ht_runtime import validate_moe
from .w4a8 import HYV4FlashW4A8Config


class FlashDeepEPHTConfig(HYV4FlashW4A8Config):
    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        self._validate_expert_scheme(layer, prefix)
        scheme = self.get_scheme_dict(layer, f'{prefix}.0.{layer.ckpt_gate_proj_name}')
        return FlashDeepEPHTMethod(scheme['weights'], scheme['input_activations'],
                                  layer.moe_config, self._runtime_config)


class FlashDeepEPHTMethod(HcuCTW4A8MoEMethod):
    def __init__(self, weight, activation, moe, config):
        validate_moe(config, moe)
        super().__init__(weight, activation, moe, config)
        from lightop.fuse_silu_mul_quant import is_silu_clamp_product_rounding_available

        if not is_silu_clamp_product_rounding_available():
            raise RuntimeError('Flash HT requires native product-only BF16 activation rounding')
        # Match Flash's BF16 product store without rounding SiLU separately.
        self._ops = copy(self._ops)
        self._ops.clamp_quant = partial(self._ops.clamp_quant, round_silu=False)
        from .ht_prefill_graph import requested as graph_requested

        self._graph_output = None
        self._graph_output_capacity = 0
        if graph_requested(config):
            sizes = config.compilation_config.cudagraph_capture_sizes
            if not sizes or any(type(size) is not int or size <= 0 for size in sizes):
                raise ValueError('Flash HT graphs require explicit positive capture sizes')
            self._graph_output_capacity = max(sizes)
            if self._graph_output_capacity > self._capacity:
                raise ValueError('Flash HT graph size exceeds the admitted token capacity')

    @property
    def supports_eplb(self):
        return False

    def process_weights_after_loading(self, layer):
        from ...moe.ct_w4a8_runtime import make_experts, make_prepare
        from ...moe.ct_w4a8_prepare import HcuCTHTPrepareAndFinalize

        validate_moe(self._config, self.moe)
        if self._packed is None or self._failed:
            raise RuntimeError('Flash HT weights are uninitialized or failed; restart worker')
        if self._backend != self.moe.moe_parallel_config.all2all_backend or self._capacity != self.moe.max_num_tokens:
            raise RuntimeError('Flash HT backend/capacity changed after construction')
        if self._packed.state == 'ready':
            self._packed.pack(self._ops.pack)
            if self.moe_kernel is None:
                raise RuntimeError('Flash HT packed weights have no ready kernel')
            return
        descriptor = FusedMoEQuantConfig.make(torch.int8, per_act_token_quant=True, weight_dtype='int4')
        prepare = make_prepare(self.moe, descriptor, layer._expert_routing_tables(), config=self._config)
        buffer = prepare.buffer
        if (type(prepare) is not HcuCTHTPrepareAndFinalize or prepare.fixed_receive_tokens is not None
                or prepare.num_dispatchers() != self.moe.moe_parallel_config.ep_size
                or prepare.dp_size != self.moe.moe_parallel_config.dp_size
                or buffer.runtime.get_num_rdma_ranks() != 1):
            raise ValueError('Flash HT requires the intranode dynamic Core HT transport')
        try:
            self._packed.pack(self._ops.pack)
            self.moe_quant_config = self.get_fused_moe_quant_config(layer)
            experts = make_experts(self.moe, self.moe_quant_config, self._packed.weights, self._ops, prepare)
            self.moe_kernel = mk.FusedMoEKernel(prepare, experts)
            if self._graph_output_capacity:
                self._graph_output = torch.empty(
                    (self._graph_output_capacity, self.moe.hidden_dim),
                    dtype=self.moe.in_dtype, device=layer.w13_weight_packed.device,
                )
        except BaseException:
            self._failed = True
            raise

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        result = super().apply(layer, x, topk_weights, topk_ids,
                               shared_experts, shared_experts_input)
        if self._graph_output_capacity and x.shape[0] <= self._graph_output_capacity:
            if shared_experts is not None or self._graph_output is None:
                raise RuntimeError('Flash HT graph output storage is not ready')
            # Dynamic HT is outside capture; its next captured consumer must
            # see the same input address on every replay of this layer.
            output = self._graph_output[:x.shape[0]]
            output.copy_(result)
            return output
        return result
