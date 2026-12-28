"""Per-forward HCU DeepEP HT/LL selection and owned buffer geometry."""

from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

import sys

import torch
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.distributed.device_communicators.all2all import DeepEPLLAll2AllManager
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger

logger = init_logger(__name__)


def validated_rdma_size_hint(capacity, hidden, ranks, experts):
    import deep_ep

    if any(type(value) is not int or value <= 0
           for value in (capacity, hidden, ranks, experts)):
        raise ValueError("DeepEP auto buffer dimensions must be positive integers")
    previous = 0
    for token_capacity in range(1, capacity + 1):
        hint = deep_ep.Buffer.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank=token_capacity,
            hidden=hidden, num_ranks=ranks, num_experts=experts,
        )
        if type(hint) is not int or not previous <= hint <= sys.maxsize or hint <= 0:
            raise ValueError(
                f"DeepEP auto RDMA size overflow at capacity {token_capacity}: "
                f"previous={previous}, current={hint!r}; verify the native DeepEP ABI"
            )
        previous = hint
    return previous


class DeepEPAutoAll2AllManager(DeepEPLLAll2AllManager):
    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)
        import deep_ep

        self.num_sms = 48
        self._auto_buffer = None
        self._auto_dimensions = None
        self._auto_rdma_hints = {}
        deep_ep.Buffer.set_num_sms(self.num_sms)

    def _make_all2all_kwargs(self, **dimensions):
        kwargs = super()._make_all2all_kwargs(**dimensions)
        key = tuple(dimensions[name] for name in (
            "max_num_tokens_per_dp_rank", "token_hidden_size",
            "num_ep_ranks", "num_global_experts",
        ))
        if key not in self._auto_rdma_hints:
            self._auto_rdma_hints[key] = validated_rdma_size_hint(*key)
        if kwargs["num_rdma_bytes"] != self._auto_rdma_hints[key]:
            raise ValueError("DeepEP auto native RDMA sizing changed during construction")
        kwargs["num_nvl_bytes"] = max(1_000_000_000, kwargs["num_nvl_bytes"])
        if self.internode and not envs.VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE:
            kwargs["num_rdma_bytes"] = max(500_000_000, kwargs["num_rdma_bytes"])
            kwargs["num_qps_per_rank"] = max(30, kwargs["num_qps_per_rank"])
        return kwargs

    def get_handle(self, kwargs):
        if not kwargs:
            if self._auto_buffer is None:
                raise RuntimeError("DeepEP auto must reserve LL dimensions before HT")
            return self._auto_buffer
        if self._auto_dimensions is not None:
            if kwargs != self._auto_dimensions:
                raise ValueError("DeepEP auto cannot change live native buffer dimensions")
            return self._auto_buffer
        handle = super().get_handle(kwargs)
        self._auto_dimensions = dict(kwargs)
        self._auto_buffer = handle
        return handle

    def max_sms_used(self):
        return self.num_sms


def use_low_latency(context, capacity, *, token_rows=None, full_decode_only=False,
                    piecewise_buckets=False):
    from ..dsv4_graph import capture_mode

    mode = capture_mode()
    if mode == CUDAGraphMode.PIECEWISE and piecewise_buckets:
        # V2 dispatch_cg_and_sync_dp re-dispatches using the global maximum.
        # Only capture callbacks see a guaranteed shared, padded bucket.
        # Never use per-rank live rows for eager execution or mixed graph modes.
        if type(token_rows) is not int or token_rows < 1:
            raise ValueError("DeepEP auto requires a concrete PIECEWISE bucket")
        return token_rows <= capacity
    if mode is None:
        mode = context.cudagraph_runtime_mode
    if mode == CUDAGraphMode.FULL:
        descriptor = context.batch_descriptor
        if (descriptor is None or not descriptor.uniform) and not full_decode_only:
            raise RuntimeError("DeepEP auto FULL capture requires a uniform decode descriptor")
        rows = token_rows if token_rows is not None else getattr(descriptor, "num_tokens", None)
        if type(rows) is not int or not 0 <= rows <= capacity:
            raise ValueError("DeepEP auto FULL descriptor exceeds LL capacity")
        if descriptor is not None and descriptor.num_tokens != rows:
            raise ValueError("DeepEP auto input rows differ from the Core descriptor")
        return True
    if mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
        return False
    raise ValueError("DeepEP auto requires a concrete Core CUDA Graph runtime mode")


class DeepEPAutoKernel:
    is_monolithic = False

    def __init__(self, ht_kernel, ll_kernel, ht_weights, ll_weights, capacity,
                 full_decode_only=False, piecewise_buckets=False):
        if (ht_kernel.output_is_reduced() != ll_kernel.output_is_reduced()
                or ht_kernel.prepare_finalize.topk_indices_dtype()
                != ll_kernel.prepare_finalize.topk_indices_dtype()):
            raise ValueError("DeepEP auto delegates disagree on reduction or routing dtype")
        self.ht_kernel, self.ll_kernel = ht_kernel, ll_kernel
        self.ht_weights, self.ll_weights = ht_weights, ll_weights
        self.capacity = capacity
        self.full_decode_only = full_decode_only
        self.piecewise_buckets = piecewise_buckets
        self.prepare_finalize = ht_kernel.prepare_finalize
        self.fused_experts = ht_kernel.fused_experts

    @property
    def can_overlap_shared_experts(self):
        return (self.ht_kernel.can_overlap_shared_experts
                and self.ll_kernel.can_overlap_shared_experts)

    def output_is_reduced(self):
        return self.ht_kernel.output_is_reduced()

    def supports_deferred_moe_finalize(self):
        return False

    def supports_lora(self):
        return False

    def apply(self, hidden_states, w1, w2, *args, **kwargs):
        self.ht_weights.validate(w1, w2, self.ht_weights.s1, self.ht_weights.s2)
        low_latency = use_low_latency(
            get_forward_context(), self.capacity,
            token_rows=None if hidden_states is None else hidden_states.shape[0],
            full_decode_only=self.full_decode_only,
            piecewise_buckets=self.piecewise_buckets,
        )
        kernel, packed = ((self.ll_kernel, self.ll_weights) if low_latency
                          else (self.ht_kernel, self.ht_weights))
        logger.info_once("DeepEP auto selected %s", "LL/masked" if low_latency else "HT/contiguous")
        if not low_latency and BreakableCUDAGraphCapture.is_active():
            from ..dsv4_breakable import apply_ht_capture

            return apply_ht_capture(
                kernel, hidden_states, packed.w1, packed.w2, *args, **kwargs,
            )
        return kernel.apply(hidden_states, packed.w1, packed.w2, *args, **kwargs)


# Preserve the public FP8 constructor while sharing capture-safe dispatch.
ChannelFP8AutoKernel = DeepEPAutoKernel


def validate_channel_auto(config, moe):
    from hcu_adapter.infra import hcu_env
    from ..dsv4_graph import matches

    p, group = config.parallel_config, moe.moe_parallel_config
    if not hcu_env.vllm_custom_ops_allowed():
        raise ValueError("HCU custom ops disabled for deepep_auto")
    cc = config.compilation_config
    if (not matches(config) or not uses_gpu_model_runner(config)
            or not (cc.cudagraph_mode in (CUDAGraphMode.FULL_DECODE_ONLY,
                                         CUDAGraphMode.FULL_AND_PIECEWISE)
                    or (cc.cudagraph_mode == CUDAGraphMode.PIECEWISE
                        and cc.use_breakable_cudagraph))):
        raise ValueError("Channel W4A8 deepep_auto requires Core V2 decode FULL "
                         "or breakable PIECEWISE graphs")
    if (not p.enable_expert_parallel or not group.use_ep
            or p.data_parallel_size != 8 or group.dp_size != 8 or group.ep_size != 8
            or group.tp_size != 1 or group.pcp_size != 1 or p.prefill_context_parallel_size != 1
            or p.expert_placement_strategy != "linear" or p.enable_dbo
            or group.is_sequence_parallel or moe.is_lora_enabled or moe.has_bias
            or config.offload_config.uva.cpu_offload_gb
            or config.offload_config.prefetch.offload_group_size):
        raise ValueError("Channel W4A8 deepep_auto requires fixed linear TP1 DP8 EP8")


def _pair_configs(config, moe):
    from dataclasses import replace

    parallel = moe.moe_parallel_config
    spec = config.speculative_config
    width = spec.num_speculative_tokens if spec is not None else 0
    seqs = config.scheduler_config.max_num_seqs
    if type(width) is not int or width < 0 or type(seqs) is not int or seqs < 1:
        raise ValueError("DeepEP auto requires a concrete decode token budget")
    ht = replace(moe, moe_parallel_config=replace(
        parallel, all2all_backend="deepep_high_throughput"))
    ll = replace(moe, moe_parallel_config=replace(
        parallel, all2all_backend="deepep_low_latency"), max_num_tokens=seqs * (1 + width))
    return ht, ll


def prepare_w4a8_pair(config, moe, descriptor, tables, prepare):
    """Reserve the native buffer once, before either path packs the weights."""
    ht, ll = _pair_configs(config, moe)
    ll_pf = prepare(ll, descriptor, tables, config=config)
    # A replay can follow an HT call without passing through Python again.
    ll_pf.reset_before_dispatch = True
    ht_pf = prepare(ht, descriptor, tables, config=config)
    if ht_pf.buffer is not ll_pf.buffer:
        raise RuntimeError("DeepEP auto HT and LL must share one native buffer")
    return ht, ll, ht_pf, ll_pf


def build_auto_kernel(method, layer):
    # FP8 leaves are lazy: a mixed-only installation must not import them.
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from . import channel_fp8_runtime as runtime
    from .channel_fp8_prepare import make_channel_prepare

    config, moe = method._config, method.moe
    target = config.parallel_config
    if (target.expert_placement_strategy != "linear"
            or layer.expert_placement_strategy != "linear"):
        raise ValueError("V4 DeepEP auto requires expert_placement_strategy=linear for HT dispatch")
    graph_mode = config.compilation_config.cudagraph_mode
    if not uses_gpu_model_runner(config) or graph_mode not in (
        CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ):
        raise ValueError("DeepEP auto requires Core V2 decode-only FULL Graph policy")
    parallel = moe.moe_parallel_config
    if not (
        parallel.use_ep and parallel.tp_size == 1 and parallel.dp_size == 8
        and parallel.ep_size == 8 and parallel.pcp_size == 1
        and target.pipeline_parallel_size == 1
        and target.decode_context_parallel_size == 1
        and not target.enable_dbo and not parallel.enable_eplb
        and not moe.is_lora_enabled and not moe.has_bias
    ):
        raise ValueError("V4 channel-FP8 DeepEP auto requires TP1/DP8/EP8, PP1/PCP1/DCP1, without DBO/EPLB/LoRA/bias")
    offload = config.offload_config
    if offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size:
        raise ValueError("DeepEP auto packed expert reload/offload is not qualified")
    ht_moe, ll_moe = _pair_configs(config, moe)
    capacity = ll_moe.max_num_tokens
    quant = method.get_fused_moe_quant_config(layer)
    tables = layer._expert_routing_tables()
    ll_prepare = make_channel_prepare(ll_moe, quant, tables, config=config,
                                      clean_before_dispatch=True)
    ht_prepare = make_channel_prepare(ht_moe, quant, tables, config=config)
    if ht_prepare.buffer is not ll_prepare.buffer:
        raise RuntimeError("DeepEP auto HT and LL must share one native buffer")
    raw = (layer.w13_weight, layer.w2_weight,
           layer.w13_weight_scale, layer.w2_weight_scale)
    # Native Marlin packers may reorder input storage in place and return views.
    # Freeze LL's pristine copy before either packer can mutate the HT inputs.
    ll_raw = tuple(tensor.clone() for tensor in raw)
    ll_packed = runtime.pack_channel_weights(
        *ll_raw, layout="masked", max_tokens=capacity,
        num_dispatchers=ll_prepare.num_dispatchers(),
    )
    ht_packed = runtime.pack_channel_weights(*raw, layout="contiguous")
    ht_packed = runtime.install_channel_weights(layer, ht_packed)
    method.moe_quant_config = method.get_fused_moe_quant_config(layer)
    ht_experts = runtime.ChannelFP8ContiguousExperts(ht_moe, method.moe_quant_config)
    runtime.reserve_ht_workspace(ht_experts, ht_moe)
    ll_quant = FusedMoEQuantConfig.make(
        quant.quant_dtype, w1_scale=ll_packed.s1, w2_scale=ll_packed.s2,
        per_act_token_quant=True, per_out_ch_quant=True, is_scale_swizzled=False,
        gemm1_clamp_limit=getattr(layer, "swiglu_limit", None),
    )
    ll_experts = runtime.ChannelFP8MaskedExperts(
        ll_moe, ll_quant, max_num_tokens=capacity,
        num_dispatchers=ll_prepare.num_dispatchers(),
    )
    ht_experts.packed, ll_experts.packed = ht_packed, ll_packed
    method.moe_kernel = ChannelFP8AutoKernel(
        mk.FusedMoEKernel(ht_prepare, ht_experts),
        mk.FusedMoEKernel(ll_prepare, ll_experts),
        ht_packed, ll_packed, capacity,
        full_decode_only=graph_mode != CUDAGraphMode.NONE,
    )
    method._packed = ht_packed
