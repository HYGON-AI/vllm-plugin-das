"""Named INT8 ASM experts retaining Core CT loading and prepare/finalize."""

import sys

import torch

from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kInt8DynamicTokenSym, kInt8StaticChannelSym,
)


def _device_architecture(device=None):
    try:
        if device is None:
            device = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device)
        return properties.gcnArchName.strip().split(':', 1)[0]
    except (AttributeError, AssertionError, RuntimeError, ValueError):
        return None


def _parallel_supported(p):
    # PassThrough declares output reduced; this expert delegates AR to Core.
    if (p.use_passthrough_all2all or p.enable_eplb
            or p.pcp_size != 1 or p.is_sequence_parallel):
        return False
    if p.use_ep:
        # DP2 EP2 (TP1) is the Qwen4 MTP INT8 deployment: the EP path below
        # checks the exact E256/local128/H2048/N512/top8 geometry and uses
        # the provider's global EP profile with Core's canonical expert_map.
        return p.ep_size == 2 and p.tp_size == 1 and p.dp_size in (1, 2)
    return p.dp_size == 1


def config_rejection(config):
    m = config
    if m.in_dtype not in (torch.bfloat16, torch.float16):
        return 'INT8 ASM requires BF16/FP16 inputs'
    if m.activation is not MoEActivation.SILU or not m.is_act_and_mul:
        return 'INT8 ASM currently supports gated SiLU only'
    if m.has_bias or m.is_lora_enabled or m.apply_router_weight_on_input:
        return 'INT8 ASM does not support bias, LoRA or router-weight-on-input'
    p = m.moe_parallel_config
    if not _parallel_supported(p):
        return 'INT8 ASM topology is not validated (static TP-only EP2 or ordinary TP)'
    if p.use_ep and (
        m.in_dtype != torch.bfloat16 or m.num_experts != 256
        or m.num_logical_experts != 256 or m.num_local_experts != 128
        or m.hidden_dim != 2048 or m.intermediate_size_per_partition != 512
        or m.experts_per_token != 8
        # ParallelConfig sets elastic_ep_max_dp_size == data_parallel_size
        # even when elastic EP is disabled; only reject scale-up beyond DP.
        or (
            m.elastic_ep_max_dp_size is not None
            and m.elastic_ep_max_dp_size != p.dp_size
        )
    ):
        return (
            'INT8 ASM EP2 requires qualified BF16 E256/local128/H2048/N512/top8 '
            f'(got dtype={m.in_dtype} E={m.num_experts} '
            f'logical={m.num_logical_experts} local={m.num_local_experts} '
            f'H={m.hidden_dim} N={m.intermediate_size_per_partition} '
            f'topk={m.experts_per_token} elastic={m.elastic_ep_max_dp_size})'
        )
    if p.use_ep and _device_architecture() not in ('gfx936', 'gfx938'):
        return 'INT8 ASM EP2 requires a gfx936 or gfx938 worker device'
    if (getattr(m, "aiter_fmoe_shared_expert_enabled", False)
            or getattr(m, "is_fused_shared_expert_requested", False)):
        return 'INT8 ASM shared expert fusion is not validated'
    if (m.hidden_dim != m.hidden_dim_unpadded
            or m.intermediate_size_per_partition != m.intermediate_size_per_partition_unpadded
            or m.intermediate_pad not in (None, 0) or m.tp_shard_with_padding):
        return 'INT8 ASM padded weight storage is unsupported'
    if m.swiglu_limit not in (None, 0.0) or any(value is not None for value in (
        m.swiglu_alpha, m.swiglu_beta, m.activation_situ_beta, m.activation_situ_linear_beta,
    )):
        return 'INT8 ASM activation parameters are unsupported'
    return None


def _require_active():
    # Host check stays outside the owner lock; owner health never calls the host.
    from hcu_adapter.bridges.vllm import require_extension_healthy
    from hcu_vllm_das.int8_activation import CAPABILITY, require_published
    require_extension_healthy(CAPABILITY)
    return require_published()


def convert_weights(*, w13, w2, layer=None, w13_scale=None):
    _require_active()
    for weight in (w13, w2):
        if (weight.dtype != torch.int8 or weight.ndim != 3 or not weight.is_contiguous()
                or getattr(weight, 'is_shuffled', False)
                or getattr(weight, 'weight_layout', 'raw') not in (None, 'raw')):
            raise ValueError('INT8 ASM requires canonical contiguous raw INT8 weights')
    return w13, w2


class HcuAiterInt8Experts(mk.FusedMoEExpertsModular):
    consumes_expert_mask = False

    def __init__(self, moe_config, quant_config):
        published_architecture = _require_active()
        if _device_architecture() != published_architecture:
            raise ValueError('INT8 ASM worker device differs from the published provider architecture')
        reason = config_rejection(moe_config)
        if reason or not quant_config.use_int8_w8a8 or not quant_config.per_act_token_quant:
            raise ValueError(reason or 'INT8 ASM requires dynamic token INT8 W8A8')
        if any(getattr(quant_config, name) is not None for name in (
            'w1_bias', 'w2_bias', 'w1_zp', 'w2_zp', 'a1_scale', 'a2_scale',
        )):
            raise ValueError('INT8 ASM requires symmetric weights/dynamic activations without bias')
        super().__init__(moe_config, quant_config)
        from hcu_vllm_das.qwen4.low_latency_int8_packed import serving_packed_enabled
        self._qwen4_packed_int8 = serving_packed_enabled(moe_config)
        if self._qwen4_packed_int8:
            from vllm.logger import init_logger
            init_logger("vllm.hcu_qwen4").info_once(
                "Enabled qualified Qwen4 SlimQuant packed INT8 experts for M=1..4"
            )

    @staticmethod
    def is_supported_config(cls, moe_config, weight_key, activation_key, activation_format):
        reason = config_rejection(moe_config)
        if reason:
            return False, reason
        p = moe_config.moe_parallel_config
        if (
            p.use_ep
            and p.ep_size == 2
            and p.dp_size == 2
            and p.tp_size == 1
            and activation_format == mk.FusedMoEActivationFormat.BatchedExperts
        ):
            # DP2 EP2 INT8 MTP uses the direct all-gather/reduce-scatter
            # Standard kernel installed by install_dp2_ep_prepare(), even
            # when the target W4A8 layers use DeepEP LL (batched format).
            activation_format = mk.FusedMoEActivationFormat.Standard
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format,
        )

    @staticmethod
    def _supports_current_device():
        published_architecture = _require_active()
        return _device_architecture() == published_architecture

    @staticmethod
    def _supports_no_act_and_mul():
        return False

    @staticmethod
    def _supports_activation(activation):
        return activation is MoEActivation.SILU

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        return weight_key == kInt8StaticChannelSym and activation_key == kInt8DynamicTokenSym

    @staticmethod
    def _supports_parallel_config(p):
        return _parallel_supported(p)

    @staticmethod
    def activation_format():
        return mk.FusedMoEActivationFormat.Standard

    @property
    def expects_unquantized_inputs(self):
        return True

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(self, M, N, K, topk, global_num_experts, local_num_experts,
                         expert_tokens_meta, activation):
        return (0,), (0,), (M, K)

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
              global_num_experts, expert_map, a1q_scale, a2_scale, workspace13,
              workspace2, expert_tokens_meta, apply_router_weight_on_input):
        published_architecture = _require_active()
        tensor_architecture = _device_architecture(hidden_states.device)
        if tensor_architecture is None or tensor_architecture != published_architecture:
            raise ValueError('INT8 ASM tensor device differs from the published provider architecture')
        if (expert_tokens_meta is not None or apply_router_weight_on_input
                or a1q_scale is not None or a2_scale is not None
                or global_num_experts != self.moe_config.num_experts):
            raise ValueError('INT8 ASM received an unsupported routing/quantization contract')
        ep = self.moe_config.moe_parallel_config.use_ep
        if ep:
            if (tensor_architecture not in ('gfx936', 'gfx938')
                    or not isinstance(expert_map, torch.Tensor) or expert_map.ndim != 1
                    or expert_map.numel() != global_num_experts
                    or expert_map.dtype != torch.int32 or not expert_map.is_contiguous()
                    or expert_map.device != hidden_states.device
                    or tuple(w1.shape) != (128, 1024, 2048)
                    or tuple(w2.shape) != (128, 2048, 512)
                    or hidden_states.ndim != 2 or hidden_states.shape[1] != 2048
                    or hidden_states.dtype != torch.bfloat16 or output.dtype != torch.bfloat16
                    or tuple(topk_ids.shape) != (hidden_states.shape[0], 8)):
                raise ValueError('INT8 ASM received an unsupported EP routing contract')
        elif expert_map is not None:
            raise ValueError('INT8 ASM received an unexpected non-EP routing map')
        if self._qwen4_packed_int8:
            from hcu_vllm_das.qwen4.low_latency_int8_packed import (
                packed_int8_moe, supports_packed_int8_moe,
            )
            s1, s2 = self.quant_config.w1_scale, self.quant_config.w2_scale
            if supports_packed_int8_moe(
                hidden_states, w1, w2, s1, s2, topk_weights, topk_ids,
            ):
                packed_int8_moe(
                    hidden_states, w1, w2, s1, s2, topk_weights, topk_ids, output,
                )
                return
        from .fused_moe_aiter import apply_aiter_int8_moe
        result = apply_aiter_int8_moe(
            hidden_states=hidden_states, w1=w1, w2=w2, topk_weights=topk_weights,
            topk_ids=topk_ids, moe_config=self.moe_config, quant_config=self.quant_config,
            activation=activation, expert_map=expert_map, output_dtype=output.dtype,
            asm_only=True, allow_ep_global_profile=ep,
            output=output,
        )
        if result is not output:
            output.copy_(result)


def _make_int8_dp2_agrs_prepare_class():
    from vllm.distributed import get_ep_group
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceContiguous,
        TopKWeightAndReduceDelegate,
        TopKWeightAndReduceNoOP,
    )

    class HcuInt8EP2AgrsPrepareAndFinalize(
        MoEPrepareAndFinalizeNaiveDPEPModular
    ):
        """DP2 EP2 INT8 allgather/reducescatter without the all2all manager.

        DeepEP HT owns the target W4A8 layers, so the EP group's generic
        dispatch()/combine() are not available.  The Qwen4 INT8 MTP layers
        need the standard-format contract (global topk ids + canonical
        expert_map); gather tokens with the group's PyNccl all_gatherv and
        sum local-expert outputs with reduce_scatterv.
        """

        def __init__(self, is_sequence_parallel=False, num_dispatchers=1, max_rows=0):
            super().__init__(
                is_sequence_parallel=is_sequence_parallel,
                num_dispatchers=num_dispatchers,
            )
            self._max_rows = int(max_rows or 0)

        @staticmethod
        def _capturing():
            return bool(torch.cuda.is_current_stream_capturing())

        def _sizes(self, group, rows, device):
            local = torch.tensor([int(rows)], device=device, dtype=torch.int32)
            return [int(v) for v in group.all_gather(local, dim=0).tolist()]

        def prepare(
            self,
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant=False,
        ):
            if apply_router_weight_on_input:
                raise ValueError(
                    "INT8 AGRS prepare does not support router-weight-on-input"
                )
            if not defer_input_quant:
                from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
                    _quantize_and_setup_dispatch,
                )

                a1, scales, _ = _quantize_and_setup_dispatch(
                    a1, quant_config, defer_input_quant=False
                )
                if scales:
                    raise ValueError(
                        "INT8 AGRS prepare expects deferred INT8 activation quant"
                    )
            group = get_ep_group()
            if self._capturing() and 0 < a1.shape[0] <= self._max_rows:
                # CUDA graph capture cannot consult host token counts.
                # Pad both DP ranks to the static max bucket and use
                # fixed-size collectives; padded rows have zero weights.
                rows, dim = self._max_rows, a1.shape[1]
                a1_pad = a1.new_zeros((rows, dim))
                a1_pad[: a1.shape[0]] = a1
                tw_pad = topk_weights.new_zeros((rows, topk_weights.shape[1]))
                tw_pad[: topk_weights.shape[0]] = topk_weights
                ti_pad = topk_ids.new_zeros((rows, topk_ids.shape[1]))
                ti_pad[: topk_ids.shape[0]] = topk_ids
                a1q = group.all_gather(a1_pad, dim=0)
                tw = group.all_gather(tw_pad, dim=0)
                ti = group.all_gather(ti_pad, dim=0)
                return a1q, None, None, ti, tw
            sizes = self._sizes(group, a1.shape[0], a1.device)
            a1q = group.all_gatherv(a1.contiguous(), dim=0, sizes=sizes)
            tw = group.all_gatherv(
                topk_weights.contiguous(), dim=0, sizes=sizes
            )
            ti = group.all_gatherv(topk_ids.contiguous(), dim=0, sizes=sizes)
            return a1q, None, None, ti, tw

        def allocate_fused_expert_output(
            self,
            shape,
            dtype,
            device,
            weight_and_reduce_impl,
        ):
            # The gathered fused output has sum(sizes) rows, not the local
            # output shape.  Let the kernel allocate the full buffer and
            # reduce-scatter it back to the local tokens in finalize().
            return None

        def finalize(
            self,
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
        ):
            if isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
                weight_and_reduce_impl = TopKWeightAndReduceContiguous()
            if isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP):
                out = fused_expert_output
            else:
                out = weight_and_reduce_impl.apply(
                    output=None,
                    fused_expert_output=fused_expert_output,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                )
            group = get_ep_group()
            if (
                self._capturing()
                and 0 < output.shape[0] <= self._max_rows
            ):
                out = out.contiguous()
                combined = group.reduce_scatter(out, dim=0)
                output.copy_(combined[: output.shape[0]])
                return
            sizes = self._sizes(group, output.shape[0], output.device)
            out = out.contiguous()
            if all(size == sizes[0] for size in sizes):
                combined = group.reduce_scatter(out, dim=0)
            else:
                combined = group.reduce_scatterv(out, dim=0, sizes=sizes)
            if combined.shape != output.shape:
                raise RuntimeError(
                    "INT8 AGRS reduce-scatter shape mismatch: "
                    f"{tuple(combined.shape)} vs {tuple(output.shape)}"
                )
            output.copy_(combined)

    return HcuInt8EP2AgrsPrepareAndFinalize


def install_dp2_ep_prepare():
    """Use AGRS standard-format dispatch for Qwen4 INT8 MTP layers on DP2 EP2.

    DeepEP HT/LL prepare emits ``expert_tokens_meta`` and a dispatched token
    layout that the INT8 ASM EP experts do not consume.  The AGRS modular
    prepare/finalize uses the same allgather/reducescatter contract as the
    existing INT8 EP branch (global topk ids + canonical expert_map, deferred
    input quant so BF16 reaches the ASM kernel) and keeps the target W4A8
    layers on their own DeepEP HT/LL path.
    """
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.oracle import int8 as oracle
    from vllm.model_executor.layers.fused_moe.oracle.int8_backend_registry import (
        RegisteredInt8MoeBackend,
        require_current_int8_moe_backend,
    )

    current = oracle.make_int8_moe_kernel
    if getattr(current, "_hcu_dp2_agrs", False):
        return
    original = getattr(current, "_hcu_dp2_agrs_original", current)

    def make_int8_moe_kernel(
        int8_backend,
        moe_quant_config,
        moe_config,
        experts_cls,
        routing_tables=None,
    ):
        if isinstance(int8_backend, RegisteredInt8MoeBackend):
            require_current_int8_moe_backend(int8_backend)
            if experts_cls is not int8_backend.experts_cls:
                raise ValueError(
                    "INT8 backend requires its registered expert class"
                )
        p = moe_config.moe_parallel_config
        if (
            experts_cls is HcuAiterInt8Experts
            and getattr(int8_backend, "value", None) in ("aiter", "deep_gemm")
            and p.use_ep
            and p.ep_size == 2
            and p.dp_size == 2
            and p.tp_size == 1
            and not p.is_sequence_parallel
        ):
            prepare_cls = getattr(
                install_dp2_ep_prepare, "_prepare_cls", None
            )
            if prepare_cls is None:
                prepare_cls = _make_int8_dp2_agrs_prepare_class()
                install_dp2_ep_prepare._prepare_cls = prepare_cls
            prepare = prepare_cls(
                is_sequence_parallel=False,
                num_dispatchers=p.ep_size,
                max_rows=int(getattr(moe_config, "max_num_tokens", 0) or 0),
            )
            experts = experts_cls(
                moe_config=moe_config,
                quant_config=moe_quant_config,
            )
            if isinstance(int8_backend, RegisteredInt8MoeBackend):
                require_current_int8_moe_backend(int8_backend)
            kernel = mk.FusedMoEKernel(prepare, experts)
            if isinstance(int8_backend, RegisteredInt8MoeBackend):
                require_current_int8_moe_backend(int8_backend)
            return kernel
        return original(
            int8_backend=int8_backend,
            moe_quant_config=moe_quant_config,
            moe_config=moe_config,
            experts_cls=experts_cls,
            routing_tables=routing_tables,
        )

    make_int8_moe_kernel._hcu_dp2_agrs = True
    make_int8_moe_kernel._hcu_dp2_agrs_original = original
    oracle.make_int8_moe_kernel = make_int8_moe_kernel
    # The compressed-tensors INT8 method imported this symbol at module load.
    for name in (
        "vllm.model_executor.layers.quantization.compressed_tensors."
        "compressed_tensors_moe.compressed_tensors_moe_w8a8_int8",
    ):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "make_int8_moe_kernel", None) is not None:
            module.make_int8_moe_kernel = make_int8_moe_kernel
