# SPDX-License-Identifier: Apache-2.0
"""HY4 Decode on HCU MORI EP-LL, using vLLM 0.33's batched expert interface."""
from __future__ import annotations

from contextlib import ExitStack

import torch
from vllm.distributed.parallel_state import get_ep_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)

from ..quantization.hy4_ct_policy import is_hy4
from .ct_w4a8_prepare import _check_quant

logger = init_logger("vllm." + __name__)


class _MoriSession:
    """One CCO arena per EP group, shared by sequential layers and graph replays."""

    def __init__(self, ep, shape):
        from mori.cco import Communicator
        from mori.ops.dispatch_combine_v2 import (
            EpLowLatencyConfig, EpLowLatencyOp, ep_plans,
        )

        self.shape = shape
        self.pending = None
        hidden, capacity, local_experts, topk = shape
        world, rank = ep.world_size, ep.rank_in_group
        plan = ep_plans.EpLowLatencyDispatchPlan.describe(
            world_size=world, hidden_dim=hidden, max_tokens=capacity,
            experts_per_rank=local_experts, topk=topk,
        )
        cfg = EpLowLatencyConfig(
            hidden_dim=hidden, max_num_inp_token_per_rank=capacity,
            num_experts_per_rank=local_experts, num_experts_per_token=topk,
        )
        uid = ep.broadcast_object(
            Communicator.get_unique_id() if rank == 0 else None, src=0,
        )
        # Initialize outside graph capture. Op construction checks ordered LSA
        # membership and prepares both communication plans on the bound device.
        with ExitStack() as stack:
            comm = stack.enter_context(Communicator.init(
                world, rank, uid, per_rank_vmm=plan["arenaBytes"] + (512 << 20),
            ))
            self.op = stack.enter_context(EpLowLatencyOp(cfg, comm))
            self.resources = stack.pop_all()
        if rank == 0:
            logger.info(
                "HY4 Decode initialized MORI EP-LL INT8 dispatch -> masked "
                "DeepGEMM W4A8 -> BF16 weighted combine (EP=%d, capacity=%d)",
                world, capacity,
            )

    def destroy(self):
        # v0.33's EP manager calls destroy on cached handles at group teardown.
        self.resources.close()


class MoriLLPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """MORI enqueues both legs on the current stream, without receive hooks."""

    def __init__(self, session):
        self.session = session

    @property
    def activation_format(self):
        return mk.FusedMoEActivationFormat.BatchedExperts

    def topk_indices_dtype(self):
        return torch.int64

    def max_num_tokens_per_rank(self):
        return self.session.op.max_tokens

    def num_dispatchers(self):
        return self.session.op.world_size

    def output_is_reduced(self):
        return True

    def prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                apply_router_weight_on_input, quant_config, defer_input_quant=False):
        _check_quant(quant_config)
        if apply_router_weight_on_input or defer_input_quant:
            raise ValueError("MORI requires INT8 dispatch and weighting at combine")
        if topk_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("MORI requires integral router indices")
        if self.session.pending is not None:
            raise RuntimeError("MORI EP-LL cannot interleave dispatch/combine pairs")

        # The v0.33 router can emit int32. Keep the converted tensors and
        # dispatch layout alive until combine, including on zero-token ranks.
        ids = topk_ids.to(dtype=torch.int64).contiguous()
        weights = topk_weights.contiguous()
        op = self.session.op
        (data, scales), counts, handle = op.low_latency_dispatch(
            a1.contiguous(), ids, weights, op.max_tokens, num_experts,
            quant_type=1, quant_group_size=0, fp8_round_scale=False,
        )
        self.session.pending = (self, ids, weights, handle)
        # [local experts, EP * capacity, H], one FP32 scale per row.
        # Masked DeepGEMM consumes the device counts without a host sync.
        return data, scales, mk.ExpertTokensMetadata(counts, None), None, None

    def finalize(self, output, fused_expert_output, topk_weights, topk_ids,
                 apply_router_weight_on_input, weight_and_reduce_impl):
        pending = self.session.pending
        if pending is None or pending[0] is not self:
            raise RuntimeError("MORI combine has no matching layer dispatch")
        if apply_router_weight_on_input or not isinstance(
            weight_and_reduce_impl, TopKWeightAndReduceDelegate
        ):
            raise ValueError("MORI combine must own router weighting and reduction")
        _, ids, weights, handle = pending
        self.session.op.low_latency_combine(
            fused_expert_output, ids, weights, handle, out=output,
        )
        self.session.pending = None


def make_mori_ll_prepare(moe, descriptor, routing_tables, config):
    # CT validate_topology already checks TP/PP, capacity, EP ownership and EPLB.
    _check_quant(descriptor)
    if config is None or not is_hy4(config.model_config.hf_config):
        raise ValueError("MORI EP-LL is available only for HY4 CT W4A8")
    # vLLM queries the native DeepEP buffer for EP faults. MORI never creates it.
    if config.parallel_config.enable_fault_tolerance:
        raise ValueError(
            "MORI EP-LL does not support --enable-fault-tolerance. "
            "Set HCU_VLLM_HY4_MORI_LL=0 to use DeepEP with fault tolerance."
        )
    parallel = moe.moe_parallel_config
    kv = config.kv_transfer_config
    if (parallel.all2all_backend != "deepep_low_latency"
            or moe.moe_backend != "deep_gemm"
            or (kv is not None and kv.kv_role != "kv_consumer")
            or config.parallel_config.use_ubatching
            or (parallel.dp_size, parallel.pcp_size, parallel.ep_size) != (16, 1, 16)):
        raise ValueError("MORI requires HY4 Decode DP16/PCP1/EP16, DeepGEMM LL and no DBO")
    if (routing_tables is not None or moe.apply_router_weight_on_input
            or (moe.num_experts, moe.num_local_experts, moe.experts_per_token,
                moe.hidden_dim) != (256, 16, 8, 6144)):
        raise ValueError("MORI requires contiguous HY4 experts and top-8 output weighting")

    ep = get_ep_group()
    if (ep.world_size, ep.rank_in_group) != (parallel.ep_size, parallel.ep_rank):
        raise RuntimeError("MORI EP group disagrees with the loaded expert partition")
    manager = get_ep_all2all_manager(ep)
    shape = (moe.hidden_dim, moe.max_num_tokens, moe.num_local_experts, moe.experts_per_token)
    session = manager.handle_cache.get_or_create(
        {"hy4_mori_ll": True}, lambda **_: _MoriSession(ep, shape),
    )
    if session.shape != shape:
        raise ValueError("MORI EP-LL layers must share the same shape and token capacity")
    # The manager cache holds weak references. Retain the communicator until
    # group teardown, even if layers are released before the EP manager.
    manager._hy4_mori_session = session
    return MoriLLPrepareAndFinalize(session)
