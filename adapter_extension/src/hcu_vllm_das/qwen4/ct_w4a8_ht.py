"""Explicit Qwen4 CT W4A8 handoff into Core 0.33 DeepEP HT.

No TP/LL/generic fallback. Native AITER packed quantization stays after dispatch.
"""
from __future__ import annotations

import torch
from packaging.version import Version
import vllm
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ht import DeepEPHTPrepareAndFinalize
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP
from ..slimquant_packed_aiter import map_packed_ep_expert_ids, prepare_packed_provider_inputs


TRANSPORT_QUANT_CONFIG = FUSED_MOE_UNQUANTIZED_CONFIG


# Only the isolated HT serving experiment can opt in. No global AITER mutation.
_local_route = None
_local_policy = 'baseline'
_local_state = dict(invocations=0, shadow=0, rows=0, mismatches=0)

def set_local_policy(mode):
    global _local_route, _local_policy
    if mode.startswith("glu-"):
        from .ct_ht_silu_check import activation
        return activation.policy(mode.removeprefix("glu-"))
    if mode.startswith("wire-"):
        from .ct_ht_wire import wire_policy
        return wire_policy(mode.removeprefix("wire-"))
    if mode.startswith("grid-"):
        from .ct_ht_transport import configure
        return configure(mode.removeprefix("grid-"))
    if mode not in ('baseline', 'shadow', 'compact', 'status'):
        raise ValueError(mode)
    if mode == 'shadow':
        import importlib
        from . import ct_ht_local_routes as route
        _local_route = importlib.reload(route)
        _local_state.update(invocations=0, shadow=0, rows=0, mismatches=0)
    if mode == 'compact' and (_local_state['shadow'] < 8 or _local_state['mismatches']):
        raise RuntimeError(f'HT route shadow failed: {_local_state}')
    if mode != 'status':
        _local_policy = mode
    return dict(_local_state, mode=_local_policy, source=__file__)


def check_parallel(p):
    return (
        (p.tp_size,p.dp_size,p.ep_size,p.pcp_size,p.sp_size) == (1,2,2,1,1)
        and p.use_deepep_ht_kernels and p.use_ep and not p.enable_eplb
        and p.ep_rank == p.dp_rank and p.ep_rank in (0,1)
    )


def check_ht_config(moe, config):
    p = moe.moe_parallel_config
    pc = config.parallel_config if config is not None else None
    if not (
        Version(vllm.__version__).release[:2] == (0,33)
        and check_parallel(p)
        and pc is not None and pc.pipeline_parallel_size == 1
        and pc.expert_placement_strategy == "linear"
        and not pc.enable_dbo and getattr(pc,"ubatch_size",1) <= 1
        and config.model_config.enforce_eager
        and (moe.num_experts,moe.num_local_experts,moe.hidden_dim,moe.intermediate_size,moe.experts_per_token)
            == (256,128,2048,512,8)
        and moe.in_dtype == torch.bfloat16 and moe.moe_backend == "aiter"
        and not moe.apply_router_weight_on_input and not moe.aiter_fmoe_shared_expert_enabled
        and not moe.use_deferred_moe_finalize
    ):
        raise ValueError("Qwen4 CT HT requires eager BF16 AITER DP2/TP1/EP2 linear, without DBO/EPLB/fused shared or deferred finalize")


def check_local_map(moe, layer, experts, hidden, width, dtype):
    p = moe.moe_parallel_config
    m = layer.expert_map
    if (
        (experts,hidden,width,dtype) != (128,2048,512,torch.bfloat16)
        or layer.expert_map_manager.num_fused_shared_experts
        or m is None or m.shape != (256,) or m.dtype != torch.int32
    ):
        raise ValueError("Qwen4 CT HT requires a canonical 256-to-128 INT32 expert map")
    slots = m.tolist()
    if slots != [g % 128 if g // 128 == p.ep_rank else -1 for g in range(256)]:
        raise ValueError("Qwen4 CT HT rank does not own its expected contiguous expert interval")
    return tuple(slots)


def build_ht_kernel(method):
    pf = maybe_make_prepare_finalize(method.moe, TRANSPORT_QUANT_CONFIG)
    if not isinstance(pf, DeepEPHTPrepareAndFinalize):
        raise RuntimeError("Qwen4 CT packed HT did not select Core DeepEPHTPrepareAndFinalize")
    rank = method.moe.moe_parallel_config.ep_rank
    if (
        pf.num_dispatchers() != 2 or pf.rank_expert_offset != rank*128
        or pf.topk_indices_dtype() != torch.int64 or not pf.output_is_reduced()
        or pf.buffer.group_size != 2 or pf.buffer.rank != rank
        or pf.buffer.low_latency_mode or pf.buffer.runtime.get_num_rdma_ranks() != 1
    ):
        raise RuntimeError("Wrong communicator or non-intranode HT for Qwen4 CT packed")
    import os
    if os.environ.get("DAS_QWEN4_HT_TRANSPORT") == "1":
        from .ct_ht_transport import QwenHTTransport
        if os.environ.get("DAS_QWEN4_HT_WIRE_I8") == "1":
            from .ct_ht_wire import QwenHTWire
            pf = QwenHTWire(pf)
        else:
            pf = QwenHTTransport(pf)
    return mk.FusedMoEKernel(pf, PackedHTExperts(method))


def dispatch_ht(method, layer, x, weights, ids, shared, shared_input):
    if method.moe_kernel is None or not layer._slimquant_ready:
        raise RuntimeError("Qwen4 CT HT is not ready; refusing legacy dispatch")
    if (x.dtype != torch.bfloat16 or x.ndim != 2 or x.size(1) != 2048
            or not x.is_contiguous() or ids.dtype != torch.int32
            or weights.dtype != torch.float32 or ids.shape != weights.shape
            or ids.shape != (x.size(0),8) or layer.apply_router_weight_on_input):
        raise ValueError("Qwen4 CT HT expects contiguous BF16 hidden states, INT32 router IDs and FP32 weights")
    return method.moe_kernel.apply(
        hidden_states=x,w1=layer.w13_weight,w2=layer.w2_weight,
        topk_weights=weights,topk_ids=ids.to(torch.int64),activation=layer.activation,
        global_num_experts=256,expert_map=layer.expert_map,apply_router_weight_on_input=False,
        shared_experts=shared,shared_experts_input=shared_input,
    )


class PackedHTExperts(mk.FusedMoEExpertsModular):
    consumes_expert_mask = False

    def __init__(self, method):
        super().__init__(method.moe, TRANSPORT_QUANT_CONFIG)
        self.method = method

    @property
    def expects_unquantized_inputs(self):
        return True

    @staticmethod
    def activation_format():
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device():
        from vllm.platforms import current_platform
        return current_platform.is_rocm()

    @staticmethod
    def _supports_no_act_and_mul():
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        # Selection is explicit CT schema validation; never advertise this
        # class as a generic BF16/quantization backend to Core's oracle.
        return False

    @staticmethod
    def _supports_activation(activation):
        return getattr(activation,"value",activation) == "silu"

    @staticmethod
    def _supports_parallel_config(moe_parallel_config):
        return check_parallel(moe_parallel_config)

    def moe_problem_size(self,a1,w1,w2,topk_ids):
        # Marlin may transform the trailing packed dimensions. Use logical dims.
        if (a1.ndim != 2 or a1.shape[1] != 2048 or topk_ids.shape != (a1.shape[0],8)
                or w1.shape[0] != 128 or w2.shape[0] != 128):
            raise ValueError("Qwen4 CT HT packed expert problem geometry changed")
        return 128,a1.shape[0],1024,2048,8

    def workspace_shapes(self,M,N,K,topk,global_num_experts,local_num_experts,expert_tokens_meta,activation):
        return (0,),(0,),(M,2048)

    def finalize_weight_and_reduce_impl(self):
        # AITER applies weights at GEMM2 and reduces local slots exactly once.
        return TopKWeightAndReduceNoOP()

    def apply(self,output,hidden_states,w1,w2,topk_weights,topk_ids,activation,
              global_num_experts,expert_map,a1q_scale,a2_scale,workspace13,workspace2,
              expert_tokens_meta,apply_router_weight_on_input):
        m = self.method
        if hidden_states.dtype == torch.int8:
            from .ct_ht_wire import _state
            if (_state['wire'] != 'on' or _local_policy != 'compact'
                    or a1q_scale is None or a2_scale is not None or apply_router_weight_on_input
                    or a1q_scale.dtype != torch.float32 or a1q_scale.shape != (hidden_states.size(0),1)
                    or global_num_experts != 256 or not self._supports_activation(activation)
                    or not 1024 <= hidden_states.shape[0] <= 16384):
                raise ValueError('unqualified wire shape or input')
            p1,p2,prepared = m._prepared
            if p1.data_ptr() != w1.data_ptr() or p2.data_ptr() != w2.data_ptr():
                raise RuntimeError('HT packed weights changed')
            _state['direct'] += 1
            _local_route.valid_experts(hidden_states, topk_weights, topk_ids,
                                        p1,p2,prepared,output,wire_scale=a1q_scale)
            if topk_ids.dtype == torch.int64:
                # Increment only after successful execution with the raw
                # INT64/strided pair. Detect reformatting in the Core bridge.
                _state['recv_consumed'] += 1
            return
        if (
            a1q_scale is not None or a2_scale is not None or apply_router_weight_on_input
            or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous()
            or topk_ids.dtype != torch.int64 or topk_weights.dtype != torch.float32
            or topk_ids.shape != topk_weights.shape or global_num_experts != 256
            or expert_map is None or expert_map.shape != (256,) or expert_map.dtype != torch.int32
            or not self._supports_activation(activation)
        ):
            raise ValueError("Qwen4 CT HT received incompatible BF16 tokens, scales or routing metadata")
        local = map_packed_ep_expert_ids(topk_ids,expert_map)
        p1,p2,prepared = m._prepared
        if (m._provider is None or p1.data_ptr() != w1.data_ptr()
                or p2.data_ptr() != w2.data_ptr()):
            raise RuntimeError("Qwen4 CT HT must use resident prepared native packed weights")
        test = (_local_policy == 'shadow' and
                (_local_state['shadow'] < 32 or
                 _local_route._activation.should_check(hidden_states.shape[0])))
        trial = None
        if (_local_policy == 'compact' or test) and 1024 <= hidden_states.shape[0] <= 16384:
            _local_state['invocations'] += 1
            _local_state['rows'] += hidden_states.shape[0]
            target = torch.empty_like(output) if test else output
            if test:
                try:
                    _glu = _local_route._activation
                    _sample = len(_glu.samples)
                    _local_route.valid_experts(hidden_states, topk_weights, local, p1, p2, prepared, target)
                    trial = target
                except Exception:
                    import traceback
                    if _local_state['mismatches'] < 2:traceback.print_exc()
                    _local_state['mismatches'] += 1
                    _local_state['shadow'] += 1
            else:
                _local_route.valid_experts(hidden_states, topk_weights, local, p1, p2, prepared, target)
                return
        x,w,ids = prepare_packed_provider_inputs(hidden_states,topk_weights,local)
        result = m._provider(x,p1,p2,w,ids,quant_type=m._quant_type,
                             quant_dtype_a=torch.int8,dtype=x.dtype,activation="silu",prepared=prepared)
        if result.dtype != output.dtype or result.shape != output.shape:
            raise RuntimeError("Qwen4 CT HT native provider returned wrong output geometry")
        if trial is not None:
            _glu.validate_output(_sample, result, lambda dest:
                _local_route.valid_experts(hidden_states, topk_weights, local, p1, p2, prepared, dest))
            _local_state['shadow'] += 1
            if not torch.equal(result, trial):
                _local_state['mismatches'] += 1
                if _local_state['mismatches'] <= 3:
                    print('HT_MISMATCH', hidden_states.shape, (result != trial).sum().item(),
                          (result.float()-trial.float()).abs().max().item(), flush=True)
        output.copy_(result)
