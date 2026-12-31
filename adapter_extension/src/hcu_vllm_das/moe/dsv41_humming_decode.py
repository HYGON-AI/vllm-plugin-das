# SPDX-License-Identifier: Apache-2.0
"""DP8 W4A8 target experts. Keep DSpark's BF16 receive/quantization path."""
from dataclasses import replace

import torch
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

from ..dsv41 import humming_backend
from .dsv41_megamoe import MegaKernel, MegaPrepare
from .dsv41_w4a8_megamoe import W4A8MegaExperts, _prepare_humming


# DSpark5 graph rows per rank on 64-CU gfx938. Values are BM, then CTA
# counts per CU for W13, W2, gather and quantization, respectively.
_GFX938_64 = {
    6: (16, 8, 8, 4, 3),
    12: (16, 8, 8, 4, 3),
    18: (32, 8, 12, 2, 2),
    24: (32, 8, 12, 4, 6),
    30: (32, 8, 12, 4, 6),
    36: (32, 8, 12, 8, 8),
    42: (32, 8, 12, 4, 6),
    48: (32, 8, 12, 6, 4),
    60: (32, 8, 12, 6, 4),
    72: (32, 8, 12, 8, 8),
    84: (32, 16, 16, 8, 8),
    96: (32, 16, 16, 8, 8),
    108: (32, 16, 16, 8, 8),
    120: (64, 16, 16, 8, 8),
    144: (32, 16, 16, 8, 8),
    168: (64, 16, 16, 6, 4),
    192: (64, 16, 16, 8, 8),
    216: (64, 16, 16, 8, 8),
    240: (64, 16, 16, 1, 3),
    252: (64, 16, 16, 1, 3),
}


def _launch_policy(rows):
    config = _GFX938_64.get(rows)
    if config is None:
        return {}
    bm, w13, w2, gather, quant = config
    return dict(tile_bm=bm, w13_ctas=64 * w13, w2_ctas=64 * w2,
                gather_ctas=64 * gather, quant_ctas=64 * quant)


def _uniform_graph(rows):
    # V2 captures FULL graphs with runtime mode NONE. Only a synchronized
    # capture can use a different IPC layout. Eager ranks may be ragged.
    if not torch.cuda.is_current_stream_capturing() or not is_forward_context_available():
        return False
    dp = get_forward_context().dp_metadata
    return dp is not None and dp.num_tokens_across_dp_cpu.tolist() == [rows] * 8


class DecodeExperts(W4A8MegaExperts):
    @staticmethod
    def _supports_parallel_config(parallel):
        return parallel.use_deepep_ll_kernels and parallel.dp_size == parallel.ep_size == 8

    def __init__(self, moe, quant, plan, w13, w2):
        super().__init__(moe, quant, plan, w13, w2, None, hang_fix=False)
        arena = plan.arena
        self.short_plan = None
        self._tuned = (arena.arch, arena.cu_count) == ("gfx938", 64)

    def run(self, output, x, ids, weights):
        # Empty ranks must also enter both IPC phases. Core owns shared
        # experts, the logical-to-physical mapping and routed output scaling.
        policy = _launch_policy(x.shape[0]) if self._tuned else {}
        plan = self.buffer
        # At 72 and 84 rows, parallel histogram/scatter beat the short planner.
        if (self.short_plan is not None and policy and x.shape[0] <= 128
                and x.shape[0] not in (72, 84)
                and _uniform_graph(x.shape[0])):
            plan = self.short_plan
        plan.forward(x, ids, weights, self.l1, self.l2, out=output,
                     activation_limit=self.quant_config.gemm1_clamp_limit,
                     **policy)


def _provider(moe, layer, ep):
    from humming.jit.hip import has_symbol
    from humming.ops.hip_megamoe import (
        HummingMegaMoEPool, MoESpec, check_n32_weight, query_layout_v2,
    )
    from humming.ops.hip_w4a8 import pack_w4a8_n32

    device = layer.w13_weight_packed.device
    if (ep.world_size != 8 or layer.apply_router_weight_on_input
            or (moe.num_local_experts, moe.hidden_dim, moe.intermediate_size_per_partition,
                moe.experts_per_token) != (48, 5120, 2304, 6)):
        raise ValueError("Expected DP8 EP8 Flash target with 48 local experts and top-6")
    spec = MoESpec(8, 384, 6, 5120, 2304, moe.max_num_tokens)
    spec.validate()
    if not hasattr(ep, "_hcu_humming_decode_plan"):
        query_layout_v2(device, "decode", spec)
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        for name in ("hm_d_stage_v2", "hm_d_dispatch_v2", "hm_d_w13_quant_v2",
                     "hm_d_w2_combine_v2", "hm_d_w13_quant_v2_tuned",
                     "hm_d_w2_combine_v2_tuned", "hm_d_w13_swiglu_quant_v2_tuned"):
            if not has_symbol("megamoe_decode_n32", name, arch):
                raise ImportError(f"Humming decode lacks {name}")
    return spec, HummingMegaMoEPool, pack_w4a8_n32, check_n32_weight


def install(method, layer):
    ep = get_ep_group()
    error = None
    try:
        if method._packed.state != "loaded":
            raise RuntimeError("Humming requires original CT weights")
        provider = _provider(method.moe, layer, ep)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    votes = [None] * ep.world_size
    with torch.inference_mode(False):
        torch.distributed.all_gather_object(votes, ("humming", error), group=ep.cpu_group)
    humming_backend.agree(votes)
    plan, w13, w2 = _prepare_humming(ep, provider, layer, "humming", decode=True)
    # The original CT scales are in the right domain. Never use HIPC /16 scales.
    owner = method._packed
    owner.scales = w13[1], w2[1]
    owner.weights = w13[0], w2[0]
    quant = method.get_fused_moe_quant_config(layer)
    experts = DecodeExperts(method.moe, quant, plan, w13, w2)
    # Bind once before capture. The smaller spec reuses the existing arena
    # and enables the provider's single-CTA CSR planner for small graphs.
    if plan.capacity == 256:
        if not hasattr(ep, "_hcu_humming_decode_short"):
            from humming.ops.hip_megamoe import HummingMegaMoEDecodePlan

            peers = [None] * ep.world_size
            with torch.inference_mode(False):
                torch.distributed.all_gather_object(peers, experts._tuned, group=ep.cpu_group)
                ep._hcu_humming_decode_short = (
                    HummingMegaMoEDecodePlan(plan.arena, replace(plan.spec, capacity=128))
                    if all(peers) else None
                )
        experts.short_plan = ep._hcu_humming_decode_short
    kernel = MegaKernel(MegaPrepare(), experts)
    for param, data in zip((layer.w13_weight_packed, layer.w2_weight_packed), owner.weights):
        param.data = data.view_as(param)
    owner._signature_ready = owner.signature()
    owner.state = "ready"
    method.moe_quant_config = quant
    method.moe_kernel = kernel
    if ep.rank_in_group == 0:
        init_logger(f"vllm.{__name__}").info_once(
            "Humming MegaMoE DecodePlan ready: DP8 EP8 W4A8 target capacity=%d", plan.capacity)
