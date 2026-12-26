"""V4 SlimQuant HIPC and tensor-parallel experts using Core routing and modular kernels."""

from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

from dataclasses import replace
from math import prod

import torch
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel

from ..quantization.dsv4_slimquant_weights import SlimQuantWeights
from .ct_w4a8_runtime import (
    HcuCTContiguousExperts, HcuCTMaskedExperts, contiguous_aligned_rows,
    contiguous_workspace_shapes, get_ops, make_prepare, validate_ops,
)
from .deepep_auto import DeepEPAutoKernel
from .packed_reload import require_update_preflight


def _is_tp8_ep8(parallel, target):
    # Core folds the TP group into EP. Each rank holds complete local experts
    # and sees all tokens, so no DP dispatch/combine manager is needed.
    return (
        parallel.use_ep and parallel.tp_size == 1 and parallel.ep_size == 8
        and parallel.dp_size == 1 and parallel.pcp_size == 1
        and target.tensor_parallel_size == 8 and target.data_parallel_size == 1
        and parallel.all2all_backend == "allgather_reducescatter"
        and not parallel.use_all2all_kernels
    )


def _is_pro_tp16(parallel, target):
    return (
        not parallel.use_ep and parallel.tp_size == 16 and parallel.ep_size == 1
        and parallel.pcp_size == parallel.dp_size == parallel.sp_size == 1
        and target.tensor_parallel_size == 16 and target.data_parallel_size == 1
        and parallel.all2all_backend == "allgather_reducescatter"
    )


def _reserve_ht_workspace(moe):
    from vllm.v1.worker.workspace import current_workspace_manager

    manager = current_workspace_manager()
    if manager.is_locked():
        return
    tokens = moe.max_num_tokens * moe.moe_parallel_config.dp_size
    rows = contiguous_aligned_rows(
        tokens, moe.experts_per_token, moe.num_local_experts, HcuCTContiguousExperts.ALIGNMENT,
    )
    scratch, intermediate, output = contiguous_workspace_shapes(
        tokens, rows, 2 * moe.intermediate_size_per_partition, moe.hidden_dim,
    )
    shared = max(prod(scratch), prod(output))
    manager.get_simultaneous(((shared,), moe.in_dtype), (intermediate, moe.in_dtype))


class SlimQuantMethodBase(FusedMoEMethodBase):
    """Shared Core loader for signed channel weights, before backend packing."""

    def __init__(self, moe):
        require_update_preflight()
        super().__init__(moe)
        self._weights = None
        self._failed = False

    def maybe_roundup_sizes(self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config):
        if (hidden_size, intermediate_size_per_partition) != (4096, 2048):
            raise ValueError("V4 SlimQuant is qualified only for H4096/I2048")
        return hidden_size, intermediate_size_per_partition

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition,
                       params_dtype, **extra_weight_attrs):
        if self._weights is not None:
            raise RuntimeError("V4 packed expert parameters already exist")
        if (num_experts, hidden_size, intermediate_size_per_partition) != (32, 4096, 2048):
            raise ValueError("V4 SlimQuant requires 32 local experts, H4096/I2048")
        if layer.global_num_experts != 256 or layer.apply_router_weight_on_input:
            raise ValueError("V4 SlimQuant requires 256 routed experts and output routing weights")
        self._weights = SlimQuantWeights(layer, num_experts, hidden_size,
                                        intermediate_size_per_partition,
                                        extra_weight_attrs.get("weight_loader"), extra_weight_attrs)

    def validate_weight_update(self, layer, *, operation):
        raise RuntimeError(f"V4 packed experts do not support {operation}; restart the worker")

    def get_fused_moe_quant_config(self, layer):
        if self._weights is None:
            return None
        return FusedMoEQuantConfig.make(
            torch.int8, weight_dtype="int4", per_act_token_quant=True,
            per_out_ch_quant=False, block_shape=None, gemm1_clamp_limit=10,
            w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
        )


class HcuDSV4SlimQuantMoEMethod(SlimQuantMethodBase):
    def __init__(self, moe, config):
        super().__init__(moe)
        from ..dspark_agrs import is_owned_draft

        parallel = moe.moe_parallel_config
        target = config.parallel_config
        backend = parallel.all2all_backend
        draft = is_owned_draft(config)
        local_ep = not draft and _is_tp8_ep8(parallel, target)
        dp8 = parallel.dp_size == 8 and (
            (backend == "deepep_auto" and not draft)
            or (backend == "allgather_reducescatter" and draft)
        )
        self._pro_tp16 = _is_pro_tp16(parallel, target)
        flash = (
            parallel.use_ep and parallel.tp_size == 1 and (local_ep or dp8)
            and parallel.ep_size == 8 and parallel.pcp_size == 1
        )
        if not (
            (flash or self._pro_tp16)
            and target.pipeline_parallel_size == 1 and target.decode_context_parallel_size == 1
            and not target.enable_dbo and not target.enable_eplb and not target.enable_elastic_ep
            and not moe.is_lora_enabled and not moe.has_bias
            and moe.in_dtype == torch.bfloat16 and moe.is_act_and_mul
            and getattr(moe.activation, "value", moe.activation) == "silu"
            and moe.swiglu_limit == 10 and moe.swiglu_alpha in (None, 1.0)
            and moe.swiglu_beta in (None, 0.0)
        ):
            raise ValueError("V4 SlimQuant requires BF16 SiLU/clamp10, TP16, TP8/EP8 or DP8/EP8 with owned auto/draft transport")
        offload = config.offload_config
        if offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size:
            raise ValueError("V4 packed expert offload/reload is not qualified")
        if not uses_gpu_model_runner(config) or config.compilation_config.cudagraph_mode not in (
            CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_AND_PIECEWISE,
        ):
            raise ValueError("V4 DeepEP auto requires the Core V2 decode Graph policy")
        self._config = config
        self._backend = backend
        self._local_ep = local_ep
        if self._pro_tp16:
            self._ops = None
            return
        self._ops = get_ops()
        validate_ops(self._ops, "deepep_high_throughput", 10)
        if not local_ep:
            validate_ops(self._ops, "deepep_low_latency", 10)

    def maybe_roundup_sizes(self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config):
        if self._pro_tp16:
            if (hidden_size, intermediate_size_per_partition) != (7168, 192):
                raise ValueError("V4 Pro TP16 requires H7168/I192")
            return hidden_size, intermediate_size_per_partition
        return super().maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config,
        )

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition,
                       params_dtype, **extra_weight_attrs):
        if not self._pro_tp16:
            return super().create_weights(
                layer, num_experts, hidden_size, intermediate_size_per_partition,
                params_dtype, **extra_weight_attrs,
            )
        if self._weights is not None:
            raise RuntimeError("V4 packed expert parameters already exist")
        if ((num_experts, hidden_size, intermediate_size_per_partition) != (384, 7168, 192)
                or layer.global_num_experts != 384 or layer.apply_router_weight_on_input):
            raise ValueError("V4 Pro TP16 requires 384 experts and output routing weights")
        self._weights = SlimQuantWeights(
            layer, num_experts, hidden_size, intermediate_size_per_partition,
            extra_weight_attrs.get("weight_loader"), extra_weight_attrs, tp_size=16,
        )

    def process_weights_after_loading(self, layer):
        if self._failed or self._weights is None:
            raise RuntimeError("V4 packed experts are uninitialized or failed; restart worker")
        if self._weights.state == "ready":
            self._weights.bundle.validate(layer.w13_weight, layer.w2_weight,
                                          layer.w13_weight_scale, layer.w2_weight_scale)
            if not self._pro_tp16 and self.moe_kernel is None:
                raise RuntimeError("V4 packed weights have no initialized kernel")
            return
        quant = self.get_fused_moe_quant_config(layer)
        if self._pro_tp16:
            self._weights.pack(None)
            self.moe_quant_config = quant
            return
        tables = layer._expert_routing_tables()
        try:
            if self._backend == "deepep_auto":
                parallel = self.moe.moe_parallel_config
                speculative = self._config.speculative_config
                speculative_tokens = (
                    speculative.num_speculative_tokens if speculative is not None else 0
                )
                capacity = self._config.scheduler_config.max_num_seqs * (
                    1 + speculative_tokens)
                ht_moe = replace(self.moe, moe_parallel_config=replace(
                    parallel, all2all_backend="deepep_high_throughput"))
                ll_moe = replace(self.moe, moe_parallel_config=replace(
                    parallel, all2all_backend="deepep_low_latency"), max_num_tokens=capacity)
                ll_prepare = make_prepare(ll_moe, quant, tables, config=self._config)
                ll_prepare.reset_before_dispatch = True
                ht_prepare = make_prepare(ht_moe, quant, tables, config=self._config)
                if ht_prepare.buffer is not ll_prepare.buffer:
                    raise RuntimeError("V4 auto HT/LL must share their native buffer")
            elif self._local_ep:
                from vllm.model_executor.layers.fused_moe.all2all_utils import (
                    maybe_make_prepare_finalize,
                )

                ht_moe = self.moe
                ht_prepare = maybe_make_prepare_finalize(
                    moe=ht_moe, quant_config=quant, routing_tables=tables,
                    allow_new_interface=True,
                )
            else:
                ht_moe = self.moe
                ht_prepare = make_prepare(ht_moe, quant, tables, config=self._config)
            self._weights.pack(self._ops)
            self.moe_quant_config = self.get_fused_moe_quant_config(layer)
            weights = self._weights.bundle
            ht_experts = HcuCTContiguousExperts(ht_moe, self.moe_quant_config,
                                               (weights.w1, weights.w2), self._ops)
            ht_kernel = FusedMoEKernel(ht_prepare, ht_experts)
            if self._backend == "deepep_auto":
                ll_experts = HcuCTMaskedExperts(ll_moe, self.moe_quant_config,
                                               self._weights.views, self._ops, capacity,
                                               ll_prepare.num_dispatchers())
                self.moe_kernel = DeepEPAutoKernel(
                    ht_kernel, FusedMoEKernel(ll_prepare, ll_experts), weights, weights, capacity,
                    full_decode_only=self._config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE,
                )
            else:
                self.moe_kernel = ht_kernel
        except BaseException:
            self._failed = True
            raise

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if (self._failed or self._weights is None or self._weights.state != "ready"
                or (not self._pro_tp16 and self.moe_kernel is None)):
            raise RuntimeError("V4 SlimQuant weights/kernel are not ready")
        if x.shape[0] > self.moe.max_num_tokens:
            raise ValueError("V4 input exceeds the checked MoE capacity")
        weights = self._weights.bundle
        weights.validate(layer.w13_weight, layer.w2_weight,
                         layer.w13_weight_scale, layer.w2_weight_scale)
        if self._pro_tp16:
            from boltops.fused_moe import fused_experts

            if x.shape[0] == 0:
                return torch.empty_like(x)
            # Signed high-nibble first. Scales are converted during packing.
            # Core owns the shared experts and TP reduction.
            return fused_experts(
                x, weights.w1, weights.w2, topk_weights, topk_ids,
                inplace=False, activation="silu", is_gated=True,
                apply_router_weight_on_input=False, use_int4_w4a8=True,
                per_channel_quant=True, w1_scale=weights.s1,
                w2_scale=weights.s2, gemm1_limit=10., output_dtype=x.dtype,
            )
        if self._backend == "deepep_auto":
            _reserve_ht_workspace(self.moe)
        return self.moe_kernel.apply(
            hidden_states=x, w1=layer.w13_weight, w2=layer.w2_weight,
            topk_weights=topk_weights, topk_ids=topk_ids, activation=layer.activation,
            global_num_experts=layer.global_num_experts, expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts, shared_experts_input=shared_experts_input,
        )
