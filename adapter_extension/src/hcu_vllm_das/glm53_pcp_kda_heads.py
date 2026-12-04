# SPDX-License-Identifier: Apache-2.0
"""Transpose GLM KDA between PCP token shards and recurrent head shards."""

from types import MethodType

import torch
import torch.distributed as dist
import torch.nn.functional as F

from vllm.distributed.parallel_state import get_pcp_group
from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
from vllm.models.glm5next.common.model import (
    Glm5NextForConditionalGeneration,
    MambaStateShapeCalculator,
)
from vllm.forward_context import get_forward_context


class Glm53PCPForConditionalGeneration(Glm5NextForConditionalGeneration):
    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        parallel = vllm_config.parallel_config
        text = vllm_config.model_config.hf_text_config
        if (parallel.tensor_parallel_size, parallel.prefill_context_parallel_size,
                getattr(text, "model_type", None)) != (1, 8, "glm5_next_text"):
            return super().get_mamba_state_shape_from_config(vllm_config)
        spec = vllm_config.speculative_config
        # The native planner runs before GPU runner construction. Describe
        # the same per-rank head layout that install_head_cache will allocate.
        return MambaStateShapeCalculator.kda_state_shape(
            parallel.prefill_context_parallel_size,
            text.linear_num_heads,
            text.linear_head_dim,
            conv_kernel_size=text.linear_conv_kernel_dim,
            num_spec=spec.num_speculative_tokens if spec else 0,
        )


class KdaHeadState:
    def __init__(self, layer, group):
        self.layer = layer
        self.group = group
        self.tp_size = group.world_size
        self.local_num_heads = layer.num_heads // self.tp_size
        self.head_dim = layer.head_dim
        self.local_projection_size = self.local_num_heads * self.head_dim
        rank = group.rank_in_group
        self.heads = slice(rank * self.local_num_heads, (rank + 1) * self.local_num_heads)
        self.channels = slice(rank * self.local_projection_size,
                              (rank + 1) * self.local_projection_size)
        self.A_log = layer.A_log[:, :, self.heads].contiguous()
        self.dt_bias = layer.dt_bias[self.channels].contiguous()
        convs = (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d)
        self._merged_conv_weight = torch.cat([
            m.weight[self.channels].reshape(self.local_projection_size, layer.conv_size)
            for m in convs
        ]).contiguous()

    def __getattr__(self, name):
        return getattr(self.layer, name)

    def state_shape(self):
        return Glm5NextLinearAttention.get_state_shape(self)

    def _exchange(self, send):
        recv = torch.empty_like(send, memory_format=torch.contiguous_format)
        dist.all_to_all_single(recv, send.contiguous(), group=self.group.device_group)
        return recv

    def forward(self, hidden_states, manager):
        layer = self.layer
        full_heads = layer.num_heads
        local_rows = hidden_states.shape[0]
        projected = layer.in_proj_qkvbfg_a(hidden_states)[0]
        qkv, beta, f_a, g_a = projected.split(
            (3 * full_heads * self.head_dim, full_heads, self.head_dim, self.head_dim),
            dim=-1,
        )
        if manager is None:
            # MRV2 profiling can omit recurrent metadata. Keep the ordinary
            # token projections warm and avoid running any cache update.
            ctx = get_forward_context()
            if ctx.attn_metadata and layer.prefix in ctx.attn_metadata:
                raise RuntimeError("GLM53 head-sharded KDA requires a real PCP token plan")
            return layer.o_proj(hidden_states.new_zeros((local_rows, full_heads * self.head_dim)))[0]

        width, heads, ranks = self.local_projection_size, self.local_num_heads, self.tp_size
        qkv = qkv.reshape(local_rows, 3, ranks, width).permute(2, 0, 1, 3)
        qkv = qkv.reshape(ranks, local_rows, 3 * width)
        beta = beta.reshape(local_rows, ranks, heads).transpose(0, 1)
        group_input = torch.cat((qkv, beta, f_a.unsqueeze(0).expand(ranks, -1, -1)), dim=-1)
        ordered = self._exchange(group_input).flatten(0, 1)
        ordered = ordered.index_select(0, manager._hidden_restore_idx)
        full_qkv, full_beta, full_f_a = ordered.split((3 * width, heads, self.head_dim), dim=-1)
        full_g1 = F.linear(full_f_a, layer.f_b_proj.weight[self.channels])
        full_g1 = full_g1.reshape(1, -1, heads, self.head_dim)
        core = hidden_states.new_empty((1, full_qkv.shape[0], heads, self.head_dim))
        Glm5NextLinearAttention._forward(
            self, qkv_proj_states=full_qkv, g1=full_g1,
            beta=full_beta.unsqueeze(0), core_attn_out=core,
        )
        by_rank = core.reshape(-1, width).index_select(0, manager._padded_gather_idx)
        by_rank = self._exchange(by_rank.reshape(ranks, local_rows, width))
        local_core = by_rank.transpose(0, 1).reshape(1, local_rows, full_heads, self.head_dim)
        g2 = layer.g_b_proj(g_a)[0].reshape(local_rows, full_heads, self.head_dim)
        normed = layer.o_norm(local_core, g2).reshape(local_rows, -1)
        return layer.o_proj(normed)[0]


def install_head_cache(layer):
    previous = getattr(layer, "_glm53_pcp_head_state", None)
    if previous is not None:
        return
    group = get_pcp_group()
    if (group.world_size != 8 or layer.tp_size != 1 or layer.num_heads != 64
            or layer.head_dim != 128 or layer.kda_prefill_backend != "triton"
            or any(m.bias is not None for m in (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d))):
        raise RuntimeError("GLM53 head-sharded KDA requires TP1/PCP8, H64/D128 and Triton")
    state = KdaHeadState(layer, group)
    layer._glm53_pcp_head_state = state
    layer.get_state_shape = MethodType(lambda self: state.state_shape(), layer)
