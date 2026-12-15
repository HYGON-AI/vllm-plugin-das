# SPDX-License-Identifier: Apache-2.0
"""Single-node V4 Flash IFB using the native LL owner's shared DeepEP buffer."""
from copy import copy
from dataclasses import replace

import torch
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.v1.worker.workspace import current_workspace_manager
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel

from ..dsv4_decode import ll_capacity
from ..quantization.channel_fp8_moe import HcuDSV41ChannelFP8MoEMethod
from .channel_fp8_prepare import HcuChannelFP8HTPrepareAndFinalize
from .channel_fp8_runtime import ChannelFP8ContiguousExperts, pack_channel_weights

logger = init_logger("vllm." + __name__)


def _use_ll(ctx, buffer, moe):
    # A rank with only decode or dummy work must also use HT when a peer
    # exceeds LL capacity. MRV2 has already synchronized these CPU sizes.
    key = "das_dsv4_auto"
    layout = (id(buffer), moe.max_num_tokens, moe.hidden_dim, moe.num_experts,
              moe.experts_per_token)
    previous = ctx.additional_kwargs.get(key)
    if previous is not None and previous[0] == layout:
        return previous[1]
    dp = ctx.dp_metadata
    if dp is None or ctx.ubatch_slices is not None:
        raise RuntimeError("V4 DeepEP auto requires synchronized DP8 without DBO")
    sizes = dp.num_tokens_across_dp_cpu
    if sizes.device.type != "cpu" or sizes.shape != (8,):
        raise RuntimeError("Expected eight synchronized CPU token counts")
    peak = max(sizes.tolist())
    ll = peak <= moe.max_num_tokens
    if ll:
        # Record the clean in every decode graph. Replay skips Python and
        # may immediately follow an HT dispatch using the same buffer.
        buffer.clean_low_latency_buffer(
            moe.max_num_tokens, moe.hidden_dim, moe.num_experts,
            quant_group_size=0, num_topk=moe.experts_per_token,
        )
        logger.info_once("V4 DeepEP auto selected LL (capacity %d)", moe.max_num_tokens)
    elif ctx.cudagraph_runtime_mode:
        # Core may downgrade decode-only graphs to piecewise after model init.
        raise RuntimeError("V4 DeepEP auto HT requires eager execution")
    else:
        logger.info_once("V4 DeepEP auto selected HT (DP peak %d)", peak)
    ctx.additional_kwargs[key] = (layout, ll)
    return ll


def _reserve_ht(experts, moe):
    # A dummy batch can underrepresent expert skew. Before Core locks its
    # workspace, request the existing provider's upper bound with no counts.
    # Each rank may receive all DP tokens, each routed to up to top-k experts.
    limit = moe.max_num_tokens * moe.dp_size
    w13, w2, _ = experts.workspace_shapes(
        limit, 2 * moe.intermediate_size_per_partition, moe.hidden_dim,
        moe.experts_per_token, moe.num_experts, moe.num_local_experts,
        None, moe.activation,
    )
    current_workspace_manager().get_simultaneous((w13, moe.in_dtype), (w2, moe.in_dtype))


class V4AutoMethod(HcuDSV41ChannelFP8MoEMethod):
    def __init__(self, weight_quant, input_quant, moe, layer_name=None, *, draft=False):
        ll = copy(moe)
        ll.max_num_tokens = ll_capacity(moe.max_num_tokens)
        super().__init__(weight_quant, input_quant, ll, layer_name)
        # DSpark precomputes context KV separately. Only the anchor and
        # draft queries reach its MoE, in a separate MRV2 workspace.
        self._ht_moe = None
        if draft:
            queries = 1 + self._config.speculative_config.num_speculative_tokens
            if self._config.scheduler_config.max_num_seqs * queries <= ll.max_num_tokens:
                return
        self._ht_moe = copy(moe)
        self._ht_moe.moe_parallel_config = replace(
            moe.moe_parallel_config, all2all_backend="deepep_high_throughput"
        )

    def process_weights_after_loading(self, layer):
        if self._ht_moe is None or self._packed is not None:
            return super().process_weights_after_loading(layer)
        # gfx938 provides the same physical layout for both kernels.
        # Verify the actual provider bytes before sharing the installed weights.
        ht = pack_channel_weights(
            layer.w13_weight, layer.w2_weight, layer.w13_weight_scale,
            layer.w2_weight_scale, layout="contiguous",
        )
        super().process_weights_after_loading(layer)
        for src, dst in ((ht.w1, layer.w13_weight), (ht.w2, layer.w2_weight)):
            if not torch.equal(src.view(torch.uint8), dst.view(torch.uint8)):
                raise ValueError("DeepEP auto requires identical HT and LL FP8 packing")
        moe = self._ht_moe
        buf = self.moe_kernel.prepare_finalize.buffer
        if buf.num_nvl_bytes < 1_000_000_000 or not buf.low_latency_mode:
            raise ValueError("V4 DeepEP auto needs a shared HT/LL buffer (>= 1 GB NVL)")
        prepare = HcuChannelFP8HTPrepareAndFinalize(
            buf, moe.ep_size, moe.dp_size, moe.ep_rank * moe.num_local_experts,
        )
        experts = ChannelFP8ContiguousExperts(moe, self.moe_quant_config)
        experts.packed = replace(self._packed, layout="contiguous")
        self._ht_kernel = FusedMoEKernel(prepare, experts)
        self._reserved = False

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if self._ht_moe is not None and not self._reserved:
            _reserve_ht(self._ht_kernel.fused_experts, self._ht_moe)
            self._reserved = True
        buf = self.moe_kernel.prepare_finalize.buffer
        if _use_ll(get_forward_context(), buf, self.moe):
            return super().apply(layer, x, topk_weights, topk_ids,
                                 shared_experts, shared_experts_input)
        if self._ht_moe is None:
            raise RuntimeError("DSpark draft exceeded DeepEP LL capacity")
        return self._ht_kernel.apply(
            x, layer.w13_weight, layer.w2_weight, topk_weights, topk_ids,
            activation=layer.activation, global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts, shared_experts_input=shared_experts_input,
        )
