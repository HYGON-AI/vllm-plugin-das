# SPDX-License-Identifier: Apache-2.0
"""Owned packed CT W4A8 method; native CPU CT/oracle construction is not used."""
from __future__ import annotations
import torch
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.utils import set_weight_attrs
from .ct_w4a8_weights import PackedCTWeights


def _offloads_experts(config):
    """Mirror Core's backend precedence and layer-relative segment filters."""
    offload = getattr(config, "offload_config", None)
    backend = getattr(offload, "offload_backend", "auto")
    prefetch = getattr(offload, "prefetch", None)
    group = getattr(prefetch, "offload_group_size", 0)
    if backend == "prefetch" or (backend == "auto" and group):
        # TP1 PP1, one routed FFN per layer. The first selected layer is
        # group_size - num_in_group, including a partial last group.
        first = group - getattr(prefetch, "offload_num_in_group", 1)
        model = getattr(config, "model_config", None)
        hf = getattr(model, "hf_text_config", None) or getattr(model, "hf_config", None)
        if not group or first >= getattr(hf, "num_hidden_layers", group):
            return False
        filters = getattr(prefetch, "offload_params", None)
    else:
        uva = getattr(offload, "uva", None)
        if not getattr(uva, "cpu_offload_gb", 0):
            return False
        filters = getattr(uva, "cpu_offload_params", None)
    # make_layers passes the decoder layer to wrap_modules without a prefix.
    # Only packed data and scales are kept alive by DecodeExperts.
    return not filters or any(
        f".{part}." in f".ffn.experts.routed_experts.{stem}_{field}."
        for part in filters for stem in ("w13", "w2") for field in ("weight_packed", "weight_scale")
    )


def _decode_mode(config, moe):
    enabled = (getattr(config, "additional_config", None) or {}).get(
        "hcu_dsv41_humming_decode", False)
    if type(enabled) is not bool:
        raise ValueError("hcu_dsv41_humming_decode must be a boolean")
    if not enabled or moe.num_experts == 128:
        return "native"
    from ..dsv41 import humming_backend

    mode = humming_backend.mode("MEGAMOE")
    if mode == "native":
        return mode
    p = config.parallel_config
    if p.expert_placement_strategy != "linear" or p.enable_dbo:
        raise ValueError("Humming Decode requires linear expert placement and DBO disabled")
    parallel = moe.moe_parallel_config
    if (parallel.all2all_backend != "deepep_low_latency"
            or (parallel.tp_size, parallel.pcp_size, parallel.dp_size, parallel.ep_size,
                moe.num_experts) != (1, 1, 8, 8, 384)):
        raise ValueError("Humming Decode requires TP1 PCP1 DP8 EP8 and 384 experts")
    if _offloads_experts(config):
        raise ValueError("Humming Decode requires resident expert weights and scales; "
                         "exclude routed experts from CPU offload")
    return mode


def _agree_decode_config(ep, check):
    """Every target rank reports local validation failures before branching."""
    if ep is None:
        return check()
    try:
        vote = (check(), None)
    except Exception as exc:
        vote = (None, f"{type(exc).__name__}: {exc}")
    votes = [None] * ep.world_size
    with torch.inference_mode(False):
        torch.distributed.all_gather_object(votes, vote, group=ep.cpu_group)
    for rank, (_, error) in enumerate(votes):
        if error:
            raise RuntimeError(f"W4A8 Decode validation failed on EP rank {rank}: {error}")
    if any(value != votes[0][0] for value, _ in votes):
        raise RuntimeError(f"W4A8 Decode mode, backend, capacity or state differs across EP ranks: {votes}")
    return votes[0][0]


class HcuCTW4A8MoEMethod(FusedMoEMethodBase):
    def __init__(self, weight, activation, moe, config):
        super().__init__(moe)
        # Membership must not depend on the local opt-in or environment.
        # Use the actual groups so a bad local backend or config still votes.
        self._decode_ep = None
        if moe.num_experts == 384 and torch.distributed.is_initialized():
            from vllm.distributed import get_dp_group, get_ep_group

            ep = get_ep_group()
            if ep.world_size == get_dp_group().world_size == 8:
                self._decode_ep = ep
        self._config = config
        self._packed = None
        self._failed = False
        self._decode_mode, self._backend, self._capacity = _agree_decode_config(
            self._decode_ep, lambda: self._validate_config(weight, activation))

    def _validate_config(self, weight, activation):
        moe, config = self.moe, self._config
        from .ct_w4a8 import _schema, validate_topology
        if not _schema(weight,activation):
            raise ValueError('HCU CT W4A8 requires symmetric static channel INT4 and dynamic token INT8')
        if moe.moe_backend!='deep_gemm' or moe.has_bias or moe.in_dtype!=torch.bfloat16 or not moe.is_act_and_mul or getattr(moe.activation,'value',moe.activation)!='silu':
            raise ValueError('HCU CT W4A8 requires BF16 gated SiLU, DeepGEMM and no expert bias')
        if moe.swiglu_alpha not in (None,1.0) or moe.swiglu_beta not in (None,0.0):
            raise ValueError('HCU CT W4A8 requires standard SwiGLU alpha/beta')
        validate_topology(config, moe)
        mode = _decode_mode(config, moe)
        backend = moe.moe_parallel_config.all2all_backend
        if mode == "native":
            # Only probe local symbols here. No native communication or
            # conversion runs until the configuration vote succeeds.
            self._load_native_ops(backend)
        return mode, backend, moe.max_num_tokens

    def _load_native_ops(self, backend):
        from ..moe.ct_w4a8_runtime import get_ops, validate_ops

        self._ops = get_ops()
        validate_ops(self._ops, backend, self.moe.swiglu_limit)

    @property
    def supports_eplb(self):
        # Only the owned static deployment sizes physical slots before load.
        # Dynamic Core EPLB would move already-converted HIPC storage.
        from ..static_eplb_runtime import validate_config

        return validate_config(self._config)

    def maybe_roundup_sizes(self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config):
        if hidden_size%512 or intermediate_size_per_partition%256:
            raise ValueError('HIPC requires H%512==0 and I%256==0; implicit padding is unsupported')
        if moe_parallel_config.all2all_backend=='deepep_low_latency':
            from hcu_vllm_das.moe.ct_w4a8_prepare import HcuCTLLPrepareAndFinalize
            if hidden_size not in HcuCTLLPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES:
                raise ValueError('HCU DeepEP LL does not support this hidden size')
        return hidden_size,intermediate_size_per_partition

    def create_weights(self,layer,num_experts,hidden_size,intermediate_size_per_partition,params_dtype,**extra_weight_attrs):
        if self._packed is not None: raise RuntimeError('CT W4A8 parameters already created')
        args = (layer, num_experts, hidden_size, intermediate_size_per_partition,
                extra_weight_attrs.get("weight_loader"))
        if self._decode_mode == "native":
            self._packed = PackedCTWeights(*args)
        else:
            from ..moe.dsv41_w4a8_megamoe import _MegaMoEPackedParameters

            self._packed = _MegaMoEPackedParameters(*args, check_shard_shapes=True)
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

        def validate_load():
            if self._packed is None or self._failed:
                raise RuntimeError("CT W4A8 is uninitialized or failed; restart worker")
            validate_topology(self._config, self.moe)
            if (self._backend != self.moe.moe_parallel_config.all2all_backend
                    or self._capacity != self.moe.max_num_tokens):
                raise RuntimeError("CT W4A8 backend/capacity changed after construction")
            if self._decode_mode != "native":
                moe = self.moe
                if (self._decode_ep is None or layer.apply_router_weight_on_input
                        or (moe.num_local_experts, moe.hidden_dim, moe.intermediate_size_per_partition,
                            moe.experts_per_token) != (48, 5120, 2304, 6)):
                    raise ValueError("Expected DP8 EP8 Flash target with 48 local experts and top-6")
                if self._packed.state == "ready":
                    if self.moe_kernel is None or self._packed.signature() != self._packed._signature_ready:
                        raise RuntimeError("Humming Decode weights changed after packing")
                else:
                    from ..moe.dsv41_w4a8_megamoe import validate_weight_shapes

                    self._packed.require_complete(getattr(layer, "layer_name", "Humming Decode"))
                    count, hidden, intermediate = self._packed.shape
                    validate_weight_shapes(layer, hidden, intermediate, num_experts=count)
            return self._decode_mode, self._capacity, self._packed.state

        _agree_decode_config(self._decode_ep, validate_load)
        if self._decode_mode != "native":
            if self._packed.state == "ready":
                return
            from ..moe.dsv41_humming_decode import install
            try:
                if install(self, layer):
                    return
                # All peers declined before any IPC or in-place CT conversion.
                _agree_decode_config(self._decode_ep, lambda: self._load_native_ops(self._backend))
                self._decode_mode = "native"
            except BaseException:
                self._failed = True
                raise
        if self._packed.state=='ready':
            self._packed.pack(self._ops.pack,self._ops.view_n32 if self._backend=='deepep_low_latency' else None)
            if self.moe_kernel is None: raise RuntimeError('CT W4A8 has packed weights but no ready kernel')
            return
        # Build/validate communication before destructive conversion. A plain
        # INT8 descriptor is sufficient to configure its wire format/capacity.
        descriptor=FusedMoEQuantConfig.make(torch.int8,per_act_token_quant=True,weight_dtype='int4')
        prepare=make_prepare(self.moe,descriptor,layer._expert_routing_tables(),config=self._config)
        try:
            self._packed.pack(self._ops.pack,self._ops.view_n32 if self._backend=='deepep_low_latency' else None)
            self.moe_quant_config=self.get_fused_moe_quant_config(layer)
            experts=make_experts(self.moe,self.moe_quant_config,self._packed.weights,self._ops,prepare)
            from hcu_vllm_das.hy4_expert_gather import configure
            configure(experts, self._config, self.moe, prepare)
            self.moe_kernel=mk.FusedMoEKernel(prepare,experts)
        except BaseException:
            self._failed=True
            raise

    def apply(self,layer,x,topk_weights,topk_ids,shared_experts,shared_experts_input):
        if self._failed or self.moe_kernel is None or self._packed.state!='ready':
            raise RuntimeError('CT W4A8 weights/kernel are not ready')
        if x.shape[0]>self._capacity: raise ValueError('CT W4A8 input exceeds checked token capacity')
        kwargs = dict(hidden_states=x,w1=layer.w13_weight_packed,w2=layer.w2_weight_packed,
            topk_weights=topk_weights,topk_ids=topk_ids,activation=layer.activation,
            global_num_experts=layer.global_num_experts,expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,shared_experts_input=shared_experts_input)
        from hcu_vllm_das.moe.ct_w4a8_overlap import apply_ll_overlap

        return apply_ll_overlap(self.moe_kernel, kwargs)
