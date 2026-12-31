# SPDX-License-Identifier: Apache-2.0
"""DP8 W4A8 target experts. Keep DSpark's BF16 receive/quantization path."""
import os
from dataclasses import replace
from inspect import signature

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


def _c5_plan(ep, plan, copies):
    from humming.ops.hip_megamoe import HummingMegaMoEDecodePlan, HummingMegaMoEPool

    if not hasattr(ep, "_hcu_c5_plan"):
        pool = HummingMegaMoEPool(ep.device_group, plan.device, control_group=ep.cpu_group)
        spec = replace(plan.spec, num_experts=8 * (48 + copies), capacity=128)
        try:
            arena = pool.reserve_arena("decode", [spec])
            ep._hcu_c5_plan = HummingMegaMoEDecodePlan(arena, spec, c5_balance=True)
        except BaseException:
            pool.close(collective=False)
            raise
        old_destroy = ep.destroy

        def destroy():
            try:
                pool.close()
            finally:
                old_destroy()

        ep.destroy = destroy
    if ep._hcu_c5_plan.spec.local_experts != 48 + copies:
        raise ValueError("Cannot change replica count on a live EP group")
    return ep._hcu_c5_plan


def _replicate(ep, tensor, copies):
    # Slot c on peer rank ^ mask[c] is mirrored at local slot 48+c.
    # Keep the primary view and replica tail in the same allocation.
    gathered = tensor.new_empty((8 * copies, *tensor.shape[1:]))
    torch.distributed.all_gather_into_tensor(
        gathered, tensor[:copies].contiguous(), group=ep.device_group)
    full = tensor.new_empty((48 + copies, *tensor.shape[1:]))
    full[:48].copy_(tensor)
    for c, mask in enumerate((1, 2, 4, 3)[:copies]):
        full[48 + c].copy_(gathered[(ep.rank_in_group ^ mask) * copies + c])
    return full


class DecodeExperts(W4A8MegaExperts):
    c5 = None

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
        l1, l2 = self.l1, self.l2
        if self.c5 is not None and plan is self.short_plan and x.shape[0] == 6:
            plan, l1, l2 = self.c5
        plan.forward(x, ids, weights, l1, l2, out=output,
                     activation_limit=self.quant_config.gemm1_clamp_limit,
                     **policy)


def _provider(moe, layer, ep):
    from humming.jit.hip import has_symbol
    from humming.ops.hip_megamoe import (
        HummingMegaMoEDecodePlan, HummingMegaMoEPool, MoESpec, check_n32_weight, query_layout_v2,
    )
    from humming.ops.hip_w4a8 import pack_w4a8_n32

    device = layer.w13_weight_packed.device
    spec = MoESpec(8, 384, 6, 5120, 2304, moe.max_num_tokens)
    spec.validate()
    if hasattr(ep, "_hcu_humming_decode_plan"):
        plan = ep._hcu_humming_decode_plan
        if plan.spec != spec or plan.device != device:
            raise RuntimeError("Incompatible cached Humming Decode plan")
    else:
        signature(HummingMegaMoEPool).bind(None, device, control_group=None)
        signature(HummingMegaMoEPool.get_decode_plan).bind(None, spec)
        signature(HummingMegaMoEPool.close).bind(None)
        signature(HummingMegaMoEPool.close).bind(None, collective=False)
        signature(HummingMegaMoEDecodePlan).bind(None, spec)
        signature(HummingMegaMoEDecodePlan.forward).bind(
            None, None, None, None, None, None, out=None, activation_limit=10., **_launch_policy(6))
        query_layout_v2(device, "decode", spec)
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        for name in ("hm_d_stage_v2", "hm_d_dispatch_v2", "hm_d_w13_quant_v2",
                     "hm_d_w2_combine_v2", "hm_d_w13_quant_v2_tuned",
                     "hm_d_w2_combine_v2_tuned", "hm_d_w13_swiglu_quant_v2_tuned"):
            if not has_symbol("megamoe_decode_n32", name, arch):
                raise ImportError(f"Humming decode lacks {name}")
    return spec, HummingMegaMoEPool, pack_w4a8_n32, check_n32_weight


def _check_c5_provider(spec, device):
    from humming.jit.hip import device_arch, device_cu_count, has_symbol

    from humming.ops.hip_megamoe import HummingMegaMoEDecodePlan, HummingMegaMoEPool

    signature(HummingMegaMoEDecodePlan).bind(None, spec, c5_balance=True)
    signature(HummingMegaMoEPool.reserve_arena).bind(None, "decode", [spec])
    arch = device_arch(device)
    if (spec.capacity != 256 or (arch, device_cu_count(device)) != ("gfx938", 64)
            or not has_symbol("megamoe_decode_n32", "hm_d_dispatch_c5_v2", arch)):
        raise RuntimeError("C5 replicas require capacity 256, gfx938/64CU and a balanced Humming provider")


def _agree_provider(method, layer, ep):
    # Vote before packing or reserving IPC memory, even if a single rank
    # cannot parse the configuration or load the optional C5 kernel.
    mode = method._decode_mode
    copies = 0
    provider = error = unavailable = None
    try:
        if method._packed.state != "loaded":
            raise RuntimeError("Humming requires original CT weights")
        copies = int(os.getenv("HUMMING_DSV41_C5_REPLICAS", "0"))
        if copies not in (0, 1, 2, 4):
            raise ValueError("Expected 0, 1, 2 or 4 C5 copies")
        if getattr(ep, "_hcu_c5_copies", copies) != copies:
            raise ValueError("C5 replica count changed during model loading")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    if error is None:
        try:
            provider = _provider(method.moe, layer, ep)
            if copies and not hasattr(ep, "_hcu_c5_plan"):
                _check_c5_provider(provider[0], layer.w13_weight_packed.device)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError, AttributeError) as exc:
            unavailable = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

    # A cache hit skips a collective allocation. Peers must agree on it too.
    cached = (hasattr(ep, "_hcu_humming_decode_plan"),
              hasattr(ep, "_hcu_humming_decode_short"), hasattr(ep, "_hcu_c5_plan"))
    vote = mode, (copies, cached), error, unavailable
    votes = [None] * ep.world_size
    with torch.inference_mode(False):
        torch.distributed.all_gather_object(votes, vote, group=ep.cpu_group)
    for rank, (_, _, failure, _) in enumerate(votes):
        if failure:
            raise RuntimeError(f"Humming Decode configuration failed on EP rank {rank}: {failure}")
    if any(state != (copies, cached) for _, state, _, _ in votes):
        raise ValueError("All EP ranks must agree on the C5 replica count and cached plans")
    use, reason = humming_backend.agree([(selection, issue) for selection, _, _, issue in votes])
    if not use:
        if ep.rank_in_group == 0:
            init_logger(f"vllm.{__name__}").warning_once("Humming Decode provider fallback: %s", reason)
        return None
    ep._hcu_c5_copies = copies
    return provider, copies


def install(method, layer):
    """Return False only for a coordinated fallback before starting IPC."""
    ep = get_ep_group()
    agreed = _agree_provider(method, layer, ep)
    if agreed is None:
        return False
    provider, copies = agreed
    prepared = _prepare_humming(ep, provider, layer, method._decode_mode, decode=True)
    if prepared is None:
        return False
    plan, w13, w2 = prepared
    c5 = None
    if copies:
        with torch.inference_mode(False), torch.cuda.device(plan.device):
            balanced = _c5_plan(ep, plan, copies)
            full1 = tuple(_replicate(ep, t, copies) for t in w13)
            full2 = tuple(_replicate(ep, t, copies) for t in w2)
            c5 = balanced, full1, full2
            w13 = tuple(t[:48] for t in full1)
            w2 = tuple(t[:48] for t in full2)
        if ep.rank_in_group == 0:
            init_logger(f"vllm.{__name__}").info_once(
                "Humming C5 dynamic balance ready: %d additional experts per rank", copies)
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
    experts.c5 = c5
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
    return True
