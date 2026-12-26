# SPDX-License-Identifier: Apache-2.0
"""Channel-FP8 vendor grouped GEMMs with Core DeepEP HT dispatch/combine."""
from functools import lru_cache
from types import FunctionType

import torch
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe import deep_gemm_utils as core_layout
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from ..hy4_constructor import bind_constructor
from .dsv41_megamoe import HcuDSV41MegaMoEMethod, MegaExperts

# The HCU grouped GEMM requires 256-row expert tiles. Keep Core's scatter,
# counting, expert mapping and inverse permutation; only bind the alignment.
_permute = FunctionType(core_layout.deepgemm_moe_permute.__code__,
    dict(core_layout.deepgemm_moe_permute.__globals__,
         get_mk_alignment_for_contiguous_layout=lambda: (256, 128)),
    core_layout.deepgemm_moe_permute.__name__,
    core_layout.deepgemm_moe_permute.__defaults__)


class ChannelDeepGemmExperts(MegaExperts):
    @staticmethod
    def kernels():
        from deepgemm import marlin_fp8_contiguous_weight, m_grouped_fp8_gemm_nt_contiguous

        return marlin_fp8_contiguous_weight, m_grouped_fp8_gemm_nt_contiguous

    permute = staticmethod(_permute)
    reduce = staticmethod(core_layout.deepgemm_unpermute_and_reduce)

    @staticmethod
    def quantize_input(x, scale):
        assert x.dtype == torch.bfloat16 and scale is None
        from lightop.quant import per_token_quant_fp8

        return per_token_quant_fp8(x)

    def quantize_activation(self, first, ids, activation, out_q):
        from lightop.quant import per_token_quant_fp8

        activated = torch.empty(out_q.shape, dtype=first.dtype, device=first.device)
        self.activation(activation, activated, first)
        return per_token_quant_fp8(activated, out_q=out_q)

    def __init__(self, moe, quant, packed_w1, packed_w2):
        mk.FusedMoEExpertsModular.__init__(self, moe, quant)
        self.packed_w1, self.packed_w2 = packed_w1, packed_w2

    def workspace_shapes(self, M, N, K, topk, global_num_experts,
                         local_num_experts, expert_tokens_meta, activation):
        rows, _ = core_layout.compute_aligned_M_and_alignment(
            M, topk, local_num_experts, 256, expert_tokens_meta)
        return (rows, max(N // 2, K)), (rows, max(N, K)), (M, K)

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta,
              apply_router_weight_on_input):
        _, grouped_gemm = self.kernels()
        if apply_router_weight_on_input:
            raise ValueError("V4.1 DeepGEMM applies router weights after GEMM2")
        hidden = self.moe_config.hidden_dim
        intermediate = self.moe_config.intermediate_size_per_partition
        rows, _ = core_layout.compute_aligned_M_and_alignment(
            hidden_states.shape[0], topk_ids.shape[1],
            self.moe_config.num_local_experts, 256, expert_tokens_meta)
        aq, scales = self.quantize_input(hidden_states.contiguous(), a1q_scale)
        a_perm = _resize_cache(workspace13.view(torch.float8_e4m3fn), (rows, hidden))
        aq, scales, ids, inverse, _ = self.permute(
            aq, scales, topk_ids, self.moe_config.num_local_experts,
            expert_map, expert_tokens_meta, aq_out=a_perm, block_size=hidden)
        first = _resize_cache(workspace2, (rows, 2 * intermediate))
        # Call deepgemm directly: deep_gemm can be an adapter Triton shim.
        grouped_gemm(
            (aq, scales), (self.packed_w1, self.w1_scale.reshape(w1.shape[0], -1)),
            first, ids)
        aq2 = _resize_cache(workspace13.view(torch.float8_e4m3fn), (rows, intermediate))
        aq2, scales2 = self.quantize_activation(first, ids, activation, aq2)
        second = _resize_cache(workspace2, (rows, hidden))
        grouped_gemm(
            (aq2, scales2), (self.packed_w2, self.w2_scale.reshape(w2.shape[0], -1)),
            second, ids)
        self.reduce(
            second, topk_ids, topk_weights, inverse, expert_map, output)


def _scatter_flash(*, recv_x, recv_x_scale, recv_topk, num_recv_tokens_per_expert,
                   expert_map, expert_start_loc, output_tensor, output_tensor_scale,
                   m_indices, output_index, align_m, block_size, pack_ue8m0,
                   use_psum_layout):
    from lightop.moe import ep_scatter

    if (block_size != 4096 or align_m != 256 or pack_ue8m0 or use_psum_layout
            or recv_x_scale.shape != (recv_x.shape[0], 1) or expert_map is None):
        raise ValueError("Expected V4 Flash DeepEP HT physical per-token FP8 layout")
    # DeepEP replaces non-local routes with an off-rank physical expert.
    # LightOp does not fill the corresponding inverse entries.
    output_index.fill_(-1)
    ep_scatter(recv_x, recv_x_scale, recv_topk, expert_map, num_recv_tokens_per_expert,
               output_tensor, output_tensor_scale, m_indices, output_index,
               num_recv_tokens_per_expert.numel(), align_m)


@lru_cache(maxsize=256)
def _flash_mode(m, n, k, experts, device):
    # Tables and device are fixed for the worker lifetime. Keep the vendor
    # decision without resolving its JSON paths twice per layer on every step.
    try:
        from deepgemm.configs.w8a8_contiguous import select_w8a8_contiguous_mode
    except ModuleNotFoundError as exc:
        if exc.name != "deepgemm.configs.w8a8_contiguous":
            raise
        # DTK 26.10 chooses its own architecture-specific pair32 defaults.
        return None
    return select_w8a8_contiguous_mode(m, n, k, experts, device=device)


def _flash_gemm(a, b, out, ids):
    from deepgemm import m_grouped_fp8_gemm_nt_contiguous

    mode = _flash_mode(out.shape[0], out.shape[1], a[0].shape[1], b[0].shape[0], out.device)
    if mode is None:
        return m_grouped_fp8_gemm_nt_contiguous(a, b, out, ids)
    return m_grouped_fp8_gemm_nt_contiguous(a, b, out, ids, config={"MODE": mode})


class V4ChannelDeepGemmExperts(ChannelDeepGemmExperts):
    @staticmethod
    def kernels():
        from deepgemm import marlin_fp8_contiguous_weight

        return marlin_fp8_contiguous_weight, _flash_gemm

    @property
    def expects_unquantized_inputs(self):
        return False

    # Keep Core's aligned workspace sizes and its post-dispatch physical counts.
    permute = staticmethod(bind_constructor(_permute, {"ep_scatter": _scatter_flash}))

    @staticmethod
    def quantize_input(x, scale):
        if (x.dtype != torch.float8_e4m3fn or scale is None
                or scale.dtype != torch.float32 or scale.shape != (x.shape[0], 1)):
            raise ValueError("V4 HT requires dispatched FP8 rows with per-token scales")
        return x, scale

    @staticmethod
    def reduce(second, ids, weights, inverse, expert_map, output):
        from lightop.moe import ep_gather

        ep_gather(second, ids, weights, inverse, expert_map, output)

    def quantize_activation(self, first, ids, activation, out_q):
        from .channel_fp8_runtime import fuse_silu_mul_fp8_quant

        return fuse_silu_mul_fp8_quant(
            first, fp8type=0, expert_ids=ids, output=out_q,
            limit=self.quant_config.gemm1_clamp_limit)


class HcuDSV41DeepGemmMethod(HcuDSV41MegaMoEMethod):
    # Core DeepEP HT rebuilds dispatch/combine handles for each call's rows.
    # This path has no MegaMoE rank-local token pool to overflow during replay.
    supports_swa_bounded_replay = True
    # Core's routing state remaps logical IDs before DeepEP HT dispatch. The
    # grouped GEMMs and expert maps already use the physical/local expert counts.
    supports_static_eplb = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.experts_cls = V4ChannelDeepGemmExperts if self.v4_flash else ChannelDeepGemmExperts

    @torch.inference_mode()
    def _process_weights(self, layer):
        pack, _ = self.experts_cls.kernels()
        if self._processed:
            raise RuntimeError("DeepGEMM packed weights cannot be processed twice")
        w1, w2 = layer.w13_weight, layer.w2_weight
        packed1 = pack(w1)
        packed2 = pack(w2)
        for param, packed in [(w1, packed1), (w2, packed2)]:
            if param.dtype != packed.dtype or param.numel() != packed.numel():
                raise ValueError("DeepGEMM packing changed weight dtype or size")
            param.data = packed.reshape(param.shape)
        quant = self.get_fused_moe_quant_config(layer)
        self.moe_quant_config = quant
        from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
        prepare = maybe_make_prepare_finalize(self.moe, quant,
            routing_tables=layer._expert_routing_tables(), allow_new_interface=True)
        from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ht import DeepEPHTPrepareAndFinalize
        if not isinstance(prepare, DeepEPHTPrepareAndFinalize):
            raise ValueError("V4.1 DeepGEMM requires Core DeepEP HT prepare/finalize")
        if self.v4_flash:
            from .channel_fp8_prepare import V4FlashHTPrepareAndFinalize
            prepare = V4FlashHTPrepareAndFinalize(
                prepare.buffer, prepare.num_dispatchers(), prepare.dp_size,
                prepare.rank_expert_offset)
        self.moe_kernel = mk.FusedMoEKernel(
            prepare, self.experts_cls(self.moe, quant, packed1, packed2))
        self._processed = True
