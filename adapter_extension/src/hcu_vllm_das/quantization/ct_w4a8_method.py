# SPDX-License-Identifier: Apache-2.0
"""Owned packed CT W4A8 method; native CPU CT/oracle construction is not used."""
from __future__ import annotations
import torch
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.utils import set_weight_attrs
from .ct_w4a8_weights import PackedCTWeights


def _resolve_deferred_reduction(config, moe, kernel):
    """Reconcile the model's late TP hint with the selected combine kernel."""
    if (moe.skip_final_all_reduce and config.parallel_config.tensor_parallel_size == 1
            and moe.moe_parallel_config.use_ep
            and moe.moe_parallel_config.all2all_backend in (
                "deepep_high_throughput", "deepep_low_latency", "deepep_auto")
            and kernel.output_is_reduced()):
        # No TP shards remain for a subsequent fused norm to sum. The Core
        # runner uses output_is_reduced() to avoid a second all-reduce.
        moe.skip_final_all_reduce = False


class HcuCTW4A8MoEMethod(FusedMoEMethodBase):
    def __init__(self, weight, activation, moe, config):
        super().__init__(moe)
        from .ct_w4a8 import _schema, use_pcp_ht_break
        if not _schema(weight,activation):
            raise ValueError('HCU CT W4A8 requires symmetric static channel INT4 and dynamic token INT8')
        if moe.moe_backend!='deep_gemm' or moe.has_bias or moe.in_dtype!=torch.bfloat16 or not moe.is_act_and_mul or getattr(moe.activation,'value',moe.activation)!='silu':
            raise ValueError('HCU CT W4A8 requires BF16 gated SiLU, DeepGEMM and no expert bias')
        if moe.swiglu_alpha not in (None,1.0) or moe.swiglu_beta not in (None,0.0):
            raise ValueError('HCU CT W4A8 requires standard SwiGLU alpha/beta')
        self._config=config
        self._backend=moe.moe_parallel_config.all2all_backend
        self._pcp_ht_break = use_pcp_ht_break(config, self._backend)
        self._capacity=moe.max_num_tokens
        self._packed=None
        self._failed=False
        from hcu_vllm_das.moe.ct_w4a8_runtime import get_ops, validate_ops
        self._ops=get_ops()
        validate_ops(self._ops,self._backend,moe.swiglu_limit)
        if self._backend == "deepep_auto":
            validate_ops(self._ops, "deepep_low_latency", moe.swiglu_limit)

    @property
    def supports_eplb(self):
        # Only the owned static deployment sizes physical slots before load.
        # Dynamic Core EPLB would move already-converted HIPC storage.
        from ..static_eplb_runtime import validate_config

        return validate_config(self._config)

    def maybe_roundup_sizes(self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config):
        if hidden_size%512 or intermediate_size_per_partition%256:
            raise ValueError('HIPC requires H%512==0 and I%256==0; implicit padding is unsupported')
        if moe_parallel_config.all2all_backend in ("deepep_low_latency", "deepep_auto"):
            from hcu_vllm_das.moe.ct_w4a8_prepare import HcuCTLLPrepareAndFinalize
            if hidden_size not in HcuCTLLPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES:
                raise ValueError('HCU DeepEP LL does not support this hidden size')
        return hidden_size,intermediate_size_per_partition

    def create_weights(self,layer,num_experts,hidden_size,intermediate_size_per_partition,params_dtype,**extra_weight_attrs):
        if self._packed is not None: raise RuntimeError('CT W4A8 parameters already created')
        self._packed=PackedCTWeights(layer,num_experts,hidden_size,intermediate_size_per_partition,extra_weight_attrs.get('weight_loader'))
        extras={k:v for k,v in extra_weight_attrs.items() if k not in ('weight_loader','is_transposed','quant_method')}
        for p in layer.parameters(recurse=False): set_weight_attrs(p,extras)

    def get_fused_moe_quant_config(self,layer):
        if self.moe_quant_config is not None: return self.moe_quant_config
        if self._packed is None or self._packed.scales is None: return None
        return FusedMoEQuantConfig.make(torch.int8,per_act_token_quant=True,per_out_ch_quant=False,
            block_shape=None,weight_dtype='int4',w1_scale=self._packed.scales[0],w2_scale=self._packed.scales[1],
            gemm1_clamp_limit=self.moe.swiglu_limit)

    def process_weights_after_loading(self,layer):
        from .ct_w4a8 import validate_topology
        from hcu_vllm_das.moe.ct_w4a8_runtime import make_prepare, make_experts
        import vllm.model_executor.layers.fused_moe.modular_kernel as mk
        if self._packed is None or self._failed: raise RuntimeError('CT W4A8 is uninitialized or failed; restart worker')
        validate_topology(self._config,self.moe)
        if self._backend!=self.moe.moe_parallel_config.all2all_backend or self._capacity!=self.moe.max_num_tokens:
            raise RuntimeError('CT W4A8 backend/capacity changed after construction')
        auto = self._backend == "deepep_auto"
        view = self._ops.view_n32 if auto or self._backend == "deepep_low_latency" else None
        if self._packed.state=='ready':
            self._packed.pack(self._ops.pack, view)
            if self.moe_kernel is None: raise RuntimeError('CT W4A8 has packed weights but no ready kernel')
            _resolve_deferred_reduction(self._config, self.moe, self.moe_kernel)
            return
        # Build/validate communication before destructive conversion. A plain
        # INT8 descriptor is sufficient to configure its wire format/capacity.
        descriptor=FusedMoEQuantConfig.make(torch.int8,per_act_token_quant=True,weight_dtype='int4')
        tables = layer._expert_routing_tables()
        if auto:
            from ..moe.deepep_auto import DeepEPAutoKernel, prepare_w4a8_pair
            from ..moe.w4a8_auto import WeightBundle
            if layer.expert_placement_strategy != "linear":
                raise ValueError("W4A8 deepep_auto requires linear expert placement")
            ht, ll, ht_pf, ll_pf = prepare_w4a8_pair(
                self._config, self.moe, descriptor, tables, make_prepare)
        else:
            prepare=make_prepare(self.moe,descriptor,tables,config=self._config)
        try:
            self._packed.pack(self._ops.pack, view)
            self.moe_quant_config=self.get_fused_moe_quant_config(layer)
            if auto:
                from vllm.config import CUDAGraphMode
                # The LL N32 views alias the contiguous HIPC weights installed
                # on the layer. Neither kernel retains a second weight copy.
                raw = (layer.w13_weight_packed, layer.w2_weight_packed)
                bundle = WeightBundle(*raw, *self._packed.scales)
                ht_experts = make_experts(ht, self.moe_quant_config, raw, self._ops, ht_pf)
                ll_experts = make_experts(
                    ll, self.moe_quant_config, self._packed.weights, self._ops, ll_pf)
                self.moe_kernel = DeepEPAutoKernel(
                    mk.FusedMoEKernel(ht_pf, ht_experts), mk.FusedMoEKernel(ll_pf, ll_experts),
                    bundle, bundle, ll.max_num_tokens, full_decode_only=True,
                    piecewise_buckets=(self._config.compilation_config.cudagraph_mode
                                       == CUDAGraphMode.PIECEWISE))
                _resolve_deferred_reduction(self._config, self.moe, self.moe_kernel)
                return
            experts=make_experts(self.moe,self.moe_quant_config,self._packed.weights,self._ops,prepare)
            from hcu_vllm_das.hy4_expert_gather import configure
            configure(experts, self._config, self.moe, prepare)
            self.moe_kernel=mk.FusedMoEKernel(prepare,experts)
            _resolve_deferred_reduction(self._config, self.moe, self.moe_kernel)
        except BaseException:
            self._failed=True
            raise

    def apply(self,layer,x,topk_weights,topk_ids,shared_experts,shared_experts_input):
        if self._failed or self.moe_kernel is None or self._packed.state!='ready':
            raise RuntimeError('CT W4A8 weights/kernel are not ready')
        if x.shape[0]>self._capacity: raise ValueError('CT W4A8 input exceeds checked token capacity')
        if self._backend == "deepep_auto":
            from ..moe.w4a8_auto import reserve_ht_workspace
            reserve_ht_workspace(self.moe)
        kwargs = dict(hidden_states=x,w1=layer.w13_weight_packed,w2=layer.w2_weight_packed,
            topk_weights=topk_weights,topk_ids=topk_ids,activation=layer.activation,
            global_num_experts=layer.global_num_experts,expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,shared_experts_input=shared_experts_input)
        if self._pcp_ht_break:
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
            if BreakableCUDAGraphCapture.is_active():
                from ..dsv4_breakable import apply_ht_capture
                return apply_ht_capture(self.moe_kernel, **kwargs)
        from hcu_vllm_das.moe.ct_w4a8_overlap import apply_ll_overlap

        return apply_ll_overlap(self.moe_kernel, kwargs)
