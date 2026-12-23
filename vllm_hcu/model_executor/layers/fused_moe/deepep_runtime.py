# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""vLLM v0.25.1 target DeepEP prepare/finalize behavior plus HCU deltas.

The adapters install these functions only after the corresponding DeepEP
module has loaded.  Keeping all vLLM/DeepEP references behind the ``module``
argument avoids importing optional communication libraries eagerly.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import os

from vllm.platforms import current_platform
from vllm_hcu.platforms import envs as henvs

_step5_ht_runtime_config = None
_step5_ht_runtime_applied = None


def _apply_step5_ht_runtime_config(prepare) -> None:
    """Apply a validated communication budget between benchmark workloads."""
    if not (
        getattr(prepare, "_hcu_step5_runtime_tuning_allowed", False)
        and henvs.custom_ops_enabled()
    ):
        return
    path = os.environ.get("HCU_STEP5_DEEPEP_RUNTIME_CONFIG")
    if not path:
        return
    global _step5_ht_runtime_config, _step5_ht_runtime_applied
    stamp = os.stat(path).st_mtime_ns
    cached = _step5_ht_runtime_config
    if cached is None or cached[:2] != (path, stamp):
        with open(path) as handle:
            config = json.load(handle)
        version, num_sms = config.get("version"), config.get("num_sms")
        dispatch_send = config.get("dispatch_send", 8)
        combine_send = config.get("combine_send", 8)
        recv_tokens = config.get("recv_tokens", 512)
        async_layout = config.get("async_layout", False)
        overlap = config.get("overlap", False)
        if type(version) is not int or version < 1 or type(num_sms) is not int or num_sms not in (12, 16, 18, 24, 30, 36):
            raise ValueError("Step5 DeepEP runtime config requires a positive version and num_sms in12/16/18/24/30/36")
        if type(dispatch_send) is not int or type(combine_send) is not int or dispatch_send not in (8, 16, 32, 64) or combine_send not in (8, 16, 32, 64) or type(async_layout) is not bool:
            raise ValueError("Step5 DeepEP runtime config has invalid NVL chunk or async_layout")
        if type(overlap) is not bool:
            raise ValueError("Step5 DeepEP overlap must be a boolean")
        if type(recv_tokens) is not int or recv_tokens not in (256, 512):
            raise ValueError("Step5 DeepEP NVL receive queue must contain256 or512 tokens")
        cached = (path, stamp, version, num_sms, dispatch_send, combine_send, async_layout, overlap, recv_tokens)
        _step5_ht_runtime_config = cached
    _, _, version, num_sms, dispatch_send, combine_send, async_layout, overlap, recv_tokens = cached
    # The selected profile belongs to this prepare/finalize instance. Do not
    # change DeepEP's class-wide defaults used by unrelated model instances.
    prepare._hcu_step5_num_sms = num_sms
    prepare._hcu_step5_dispatch_send = dispatch_send
    prepare._hcu_step5_combine_send = combine_send
    prepare._hcu_step5_recv_tokens = recv_tokens
    prepare._hcu_step5_async_layout = async_layout
    if overlap and len(getattr(prepare, "_hcu_step5_buffer_pair", ())) != 2:
        raise ValueError("Step5 DeepEP overlap requires two preallocated communication buffers")
    prepare._hcu_step5_overlap = overlap
    applied = (path, version, num_sms, dispatch_send, combine_send, async_layout, overlap, recv_tokens)
    if _step5_ht_runtime_applied != applied:
        from vllm.logger import init_logger

        init_logger("vllm.hcu.step5_deepep").info(
            "Step5 DeepEP runtime config: version=%d num_sms=%d dispatch_send=%d combine_send=%d async_layout=%s overlap=%s recv_tokens=%d",
            version, num_sms, dispatch_send, combine_send, async_layout, overlap, recv_tokens,
        )
        _step5_ht_runtime_applied = applied


def step5_ht_launch_config(prepare, original, *, combine=False):
    if not (
        getattr(prepare, "_hcu_step5_runtime_tuning_allowed", False)
        and henvs.custom_ops_enabled()
    ):
        return original
    send = getattr(prepare, "_hcu_step5_combine_send" if combine else "_hcu_step5_dispatch_send", 8)
    recv_tokens = getattr(prepare, "_hcu_step5_recv_tokens", 512)
    if not hasattr(prepare, "_hcu_step5_num_sms"):
        return original
    if prepare.num_dispatchers_ not in (8, 16) or original is None:
        raise ValueError("Step5 custom NVL chunks require EP8/EP16 high-throughput configuration")
    config = type(original)(prepare._hcu_step5_num_sms, send, recv_tokens, 16, 128)
    # A smaller receive queue lets more channels fit the startup allocation.
    # Enforce the conservative BF16-width hint even for FP8 dispatch.
    hidden_dim = prepare._hcu_step5_hidden_dim
    if not hidden_dim or hidden_dim < 0:
        raise ValueError("Step5 DeepEP runtime tuning requires a positive MoE hidden dimension")
    if config.get_nvl_buffer_size_hint(hidden_dim * 2, prepare.num_dispatchers_) > prepare.buffer.num_nvl_bytes:
        raise ValueError("Step5 DeepEP runtime config exceeds its reserved NVL buffer")
    return config


def configure_step5_ht_kernel(kernel, moe_quant_config, moe_config):
    """Reserve Step5-only DBO storage before profiling and KV planning."""
    if not henvs.optional_custom_op_enabled(
        os.environ.get("HCU_STEP5_DEEPEP_PROFILE_DBO_OUTPUT", "0") == "1"
    ):
        return kernel
    from vllm.config import get_current_vllm_config_or_none
    from vllm_hcu.runtime_compat.step5 import is_step5_owner

    prepare = getattr(kernel, "prepare_finalize", None)
    if type(prepare).__name__ == "DeepEPHTPrepareAndFinalize":
        wrapper = getattr(kernel, "fused_experts", None)
        experts = getattr(wrapper, "experts", wrapper)
        owner = getattr(experts, "_hcu_step5_owner", False) is True or is_step5_owner(moe_config)
        config = get_current_vllm_config_or_none()
        configured_dbo = (
            config is not None and config.parallel_config.enable_dbo
        ) or int(os.environ.get("HCU_DBO_MIN_TOKENS", "0")) > 0
        # Ownership/configuration are construction-time facts. Runtime
        # custom-op threads need not retain the initialization context.
        prepare._hcu_step5_profile_dbo_output_requested = bool(owner and configured_dbo)
        prepare._hcu_step5_runtime_tuning_allowed = bool(owner)
        if owner:
            prepare._hcu_step5_hidden_dim = getattr(moe_config, "hidden_dim", None)
        if owner and configured_dbo and os.environ.get("HCU_STEP5_DEEPEP_DBO_BUFFER_PAIR", "0") == "1":
            single_node_ep8 = (
                prepare.num_dispatchers_ == 8
                and config is not None
                and config.parallel_config.data_parallel_size == 8
                and config.parallel_config.data_parallel_size_local == 8
                and config.parallel_config.tensor_parallel_size == 1
                and os.environ.get("VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE") == "1"
            )
            if prepare.num_dispatchers_ not in (8, 16) or (
                os.environ.get("DEEP_EP_NORMAL_MNVL") != "1" and not single_node_ep8
            ):
                raise ValueError("Step5 DeepEP buffer-pair overlap requires EP8/EP16 NORMAL MNVL or local EP8 intranode")
            fused_scatter_requested = os.environ.get("HCU_STEP5_DEEPEP_FUSED_SCATTER", "0") == "1"
            if fused_scatter_requested:
                if not (
                    type(experts).__name__ == "DeepGemmExperts"
                    and getattr(experts, "_hcu_logical_n", None) == 3072
                    and getattr(experts, "_hcu_logical_k", None) == 4096
                    and moe_quant_config.use_fp8_w8a8
                    and moe_quant_config.per_out_ch_quant
                    and moe_quant_config.per_act_token_quant
                    and moe_quant_config.block_shape is None
                ):
                    raise ValueError("Step5 fused DeepEP scatter requires TP1 channel-FP8 DeepGemmExperts")
                wasp128 = False
                if os.environ.get("HCU_STEP5_WASP128") == "1":
                    from .step5_wasp128 import nightly_weight_packer

                    wasp128 = nightly_weight_packer(moe_config) is not None
                prepare._hcu_step5_wasp128_enabled = wasp128
                experts._hcu_step5_wasp128_enabled = wasp128
            import deep_ep
            from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager

            manager = get_ep_all2all_manager()
            if manager.get_handle({}) is not prepare.buffer:
                raise RuntimeError("Step5 DeepEP buffer pair resolved a different EP manager")
            buffer_kwargs = manager._make_all2all_kwargs().copy()
            # A distinct valid cache key gives each ubatch independent
            # communication storage; the normal manager destroys both.
            buffer_kwargs["num_nvl_bytes"] += 4096
            second = manager.handle_cache.get_or_create(buffer_kwargs, deep_ep.Buffer)
            assert second is not prepare.buffer
            prepare._hcu_step5_buffer_pair = (prepare.buffer, second)
            from vllm.logger import init_logger

            init_logger("vllm.hcu.step5_deepep").info_once(
                "Step5 DeepEP DBO buffer pair preallocated before KV planning",
                scope="all",
            )
            if fused_scatter_requested:
                if not hasattr(manager, "_hcu_step5_scatter_buffers"):
                    manager._hcu_step5_scatter_buffers = {}
                    manager._hcu_step5_scatter_guards = {}
                prepare._hcu_step5_scatter_buffers = manager._hcu_step5_scatter_buffers
                prepare._hcu_step5_scatter_guards = manager._hcu_step5_scatter_guards
                prepare._hcu_step5_fused_scatter_enabled = True
                experts._hcu_step5_fused_scatter_enabled = True
                if prepare.num_dispatchers_ == 8:
                    from .ep8_wasp128 import available, nightly_weight_packer

                    mode1000 = nightly_weight_packer(moe_config) is not None
                    experts._hcu_step5_ep8_pair32_mode1000 = mode1000
                    # The public mode 1000 kernel consumes 256 rows per expert tile.
                    prepare._hcu_step5_wasp128_enabled = not mode1000 and available(moe_config)

    return kernel


@functools.lru_cache(maxsize=1)
def _require_slimquant_w4a8_hipc_runtime() -> None:
    required_ops = {
        "deepgemm": (
            "pack_w4a8_moe_hipc_weight",
            "view_w4a8_moe_hipc_weight_n32_layout",
            "m_grouped_w4a8_gemm_nt_contiguous_hipc",
            "m_grouped_w4a8_gemm_nt_masked_hipc",
        ),
        "lightop.activation": (
            "fuse_silu_mul_quant",
            "fuse_silu_mul_quant_ep",
        ),
        "lightop": (
            "fuse_silu_mul_clamp_quant",
            "fuse_silu_mul_clamp_quant_ep",
        ),
    }
    missing: list[str] = []
    for module_name, op_names in required_ops.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            missing.append(module_name)
            continue
        missing.extend(
            f"{module_name}.{name}"
            for name in op_names
            if not callable(getattr(module, name, None))
        )
    if missing:
        raise RuntimeError(
            "SlimQuant W4A8 deepep_auto requires HIPC DeepGEMM/LightOP "
            f"operators; missing {', '.join(missing)}"
        )


def slimquant_w4a8_uses_deepep_auto(moe_config: object) -> bool:
    """Validate and classify the SlimQuant W4A8 MoE execution route.

    Pure TP and all-gather/reduce-scatter DP+EP remain owned by the
    quantization method's AITER/Triton expert path.  ``deepep_auto`` selects
    the synchronized HIPC DeepGEMM contract; fixed DeepEP layouts must not
    fall through to the standard expert kernel.
    """

    parallel_config = getattr(moe_config, "moe_parallel_config", None)
    if parallel_config is None:
        return False

    dp_size = getattr(parallel_config, "dp_size", 1)
    pcp_size = getattr(parallel_config, "pcp_size", 1)
    use_ep = bool(getattr(parallel_config, "use_ep", False))
    all2all_backend = getattr(parallel_config, "all2all_backend", None)
    auto_kernels = getattr(
        parallel_config,
        "use_deepep_auto_kernels",
        None,
    )
    is_dp_ep = dp_size > 1 and use_ep

    fixed_deepep_backends = {
        "deepep_high_throughput",
        "deepep_low_latency",
    }
    supported_dp_ep_backends = {
        "allgather_reducescatter",
        "deepep_auto",
    }
    if all2all_backend in fixed_deepep_backends or (
        is_dp_ep and all2all_backend not in supported_dp_ep_backends
    ):
        if slimquant_w4a8_fixed_deepep_use_low_latency(moe_config) is not None:
            # A supported fixed HT/LL layout is built by the caller from its
            # fixed role; it is not a deepep_auto route.
            return False
        raise ValueError(
            "SlimQuant W4A8 DP+EP requires all2all_backend='deepep_auto' "
            "or 'allgather_reducescatter'; fixed or "
            "incompatible all-to-all "
            f"backend {all2all_backend!r} is unsupported "
            "(fixed deepep_high_throughput/deepep_low_latency are "
            "supported only for Qwen4Exp or the HYV4 CT adapter)"
        )

    if all2all_backend != "deepep_auto":
        if auto_kernels is True:
            raise ValueError(
                "SlimQuant W4A8 has incompatible use_deepep_auto_kernels "
                f"metadata for all2all_backend={all2all_backend!r}"
            )
        return False

    if not (use_ep and (dp_size > 1 or pcp_size > 1)):
        raise ValueError(
            "SlimQuant W4A8 deepep_auto requires dp_size > 1 or "
            "pcp_size > 1, with expert parallelism enabled"
        )
    if auto_kernels is False:
        raise ValueError(
            "SlimQuant W4A8 deepep_auto has incompatible "
            "use_deepep_auto_kernels metadata"
        )
    moe_backend = getattr(moe_config, "moe_backend", "auto")
    if moe_backend not in ("auto", "deep_gemm"):
        raise ValueError(
            "SlimQuant W4A8 deepep_auto requires moe_backend='auto' or "
            f"'deep_gemm', got {moe_backend!r}"
        )
    architectures = _slimquant_w4a8_deepep_architectures(moe_config)
    supported_architectures = {
        "DeepseekV4ForCausalLM",
        "DeepSeekV4MTPModel",
        # GLM's DSA model is implemented by vLLM as a direct
        # DeepseekV2ForCausalLM subclass and uses the same SiLU routed-expert
        # contract.  Channel SlimQuant checkpoints therefore share the
        # DeepEP W4A8 packing and DeepGEMM execution path.
        "GlmMoeDsaForCausalLM",
        # Qwen4Exp uses the same SiLU routed-expert contract. Both entry
        # points are needed because --language-model-only selects the causal
        # LM wrapper while the checkpoint advertises the conditional wrapper.
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    }
    if supported_architectures.isdisjoint(architectures):
        raise ValueError(
            "SlimQuant W4A8 deepep_auto is validated only for DeepSeek-V4 "
            "and its native MTP draft, GLM MoE DSA, or Qwen4Exp; "
            f"got architectures={architectures!r}"
        )
    _require_slimquant_w4a8_silu_hcu_runtime(moe_config, "deepep_auto")
    return True


def _slimquant_w4a8_deepep_architectures(moe_config: object) -> tuple:
    from vllm.config import get_current_vllm_config_or_none
    from vllm_hcu.deepseek_v4_runtime import model_architectures

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        vllm_config = getattr(moe_config, "_hcu_vllm_config", None)
    architectures = model_architectures(vllm_config)
    if not architectures:
        architectures = tuple(
            getattr(moe_config, "_hcu_model_architectures", ())
        )
    return architectures


def _require_slimquant_w4a8_silu_hcu_runtime(
    moe_config: object, route: str
) -> None:
    activation = getattr(moe_config, "activation", None)
    activation_name = getattr(activation, "value", activation)
    if activation_name != "silu":
        raise ValueError(
            f"SlimQuant W4A8 {route} supports only SiLU activation; "
            f"got {activation_name!r}"
        )
    if not current_platform.is_rocm():
        raise RuntimeError(
            f"SlimQuant W4A8 {route} requires the HCU ROCm runtime"
        )
    _require_slimquant_w4a8_hipc_runtime()


_FIXED_DEEPEP_W4A8_ARCHITECTURES = frozenset(
    {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    }
)


def slimquant_w4a8_fixed_deepep_use_low_latency(
    moe_config: object,
) -> bool | None:
    """Classify SlimQuant W4A8 on a fixed DeepEP backend.

    Returns ``False`` for ``deepep_high_throughput`` and ``True`` for
    ``deepep_low_latency`` when the model is a supported SiLU architecture
    (Qwen4Exp or CT HYV4), and ``None`` for every other combination so the caller keeps
    its existing routing.  Both fixed layouts reuse the role-fixed SiLU
    HIPC experts of ``deepep_auto``, which already pad Qwen's 640-wide
    intermediate dimension to the HIPC contract.
    """

    parallel_config = getattr(moe_config, "moe_parallel_config", None)
    all2all_backend = getattr(parallel_config, "all2all_backend", None)
    if all2all_backend not in ("deepep_high_throughput", "deepep_low_latency"):
        return None
    architectures = _slimquant_w4a8_deepep_architectures(moe_config)
    is_hyv4_ct = (
        getattr(moe_config, "_hcu_ct_w4a8", False)
        and not {"HYV4ForCausalLM", "HYV4MTPModel"}.isdisjoint(architectures)
    )
    if (
        _FIXED_DEEPEP_W4A8_ARCHITECTURES.isdisjoint(architectures)
        and not is_hyv4_ct
    ):
        return None

    route = f"fixed {all2all_backend}"
    if is_hyv4_ct and (
        getattr(parallel_config, "tp_size", 1) != 1
        or (
            all2all_backend == "deepep_low_latency"
            and getattr(parallel_config, "pcp_size", 1) != 1
        )
    ):
        raise ValueError("HYV4 CT W4A8 fixed DeepEP requires TP1 and LL requires PCP1")
    if not (
        (getattr(parallel_config, "dp_size", 1) > 1 or (
            is_hyv4_ct and getattr(parallel_config, "pcp_size", 1) > 1
        ))
        and getattr(parallel_config, "use_ep", False)
    ):
        raise ValueError(
            f"SlimQuant W4A8 {route} requires dp_size > 1 with expert "
            "parallelism enabled"
        )
    if getattr(parallel_config, "use_deepep_auto_kernels", False) is True:
        raise ValueError(
            "SlimQuant W4A8 has incompatible use_deepep_auto_kernels "
            f"metadata for all2all_backend={all2all_backend!r}"
        )
    if getattr(parallel_config, "enable_eplb", False):
        raise ValueError(f"SlimQuant W4A8 {route} does not support EPLB")
    moe_backend = getattr(moe_config, "moe_backend", "auto")
    if moe_backend not in ("auto", "deep_gemm"):
        raise ValueError(
            f"SlimQuant W4A8 {route} requires moe_backend='auto' or "
            f"'deep_gemm', got {moe_backend!r}"
        )
    _require_slimquant_w4a8_silu_hcu_runtime(moe_config, route)
    return all2all_backend == "deepep_low_latency"


def _has_hcu_low_latency_dispatch_abi(buffer) -> bool:
    dispatch = getattr(buffer, "low_latency_dispatch", None)
    if dispatch is None:
        return False
    try:
        parameters = inspect.signature(dispatch).parameters
    except (TypeError, ValueError):
        return False
    names = tuple(parameters)
    return (
        names[:5]
        == (
            "x",
            "topk_idx",
            "topk_weight",
            "num_max_dispatch_tokens_per_rank",
            "num_experts",
        )
        and {
            "quant_type",
            "quant_group_size",
            "fp8_round_scale",
            "async_finish",
            "return_recv_hook",
        }.issubset(parameters)
        and "use_fp8" not in parameters
    )


def _has_topk_low_latency_cleanup_abi(buffer) -> bool:
    cleanup = getattr(buffer, "clean_low_latency_buffer", None)
    if not callable(cleanup):
        return False
    try:
        return "num_topk" in inspect.signature(cleanup).parameters
    except (TypeError, ValueError):
        return False


def _claim_ll_buffer_cleanup(buffer) -> bool:
    """Return True for the first LL dispatch on ``buffer`` in this forward.

    DeepEP auto latches one mode per forward, and LL kernels re-zero their
    next buffer themselves, so only HT traffic from an earlier forward can
    leave the shared buffer dirty.  One clean per forward (captured into the
    FULL graph when capturing) is enough; repeating it per MoE layer only adds
    two EP-wide barriers per layer.
    """
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return True
    context = get_forward_context()
    cleaned = getattr(context, "_vllm_hcu_ll_cleaned_buffers", None)
    if cleaned is None:
        cleaned = set()
        context._vllm_hcu_ll_cleaned_buffers = cleaned
    key = id(buffer)
    if key in cleaned:
        return False
    cleaned.add(key)
    return True


def _uses_post_dispatch_channel_fp8_quant(quant_config) -> bool:
    """Whether HCU DeepGEMM quantizes Channel-FP8 after routing."""

    return bool(
        getattr(
            quant_config,
            "_vllm_hcu_channel_fp8_deepgemm",
            False,
        )
        and quant_config.use_fp8_w8a8
        and quant_config.is_per_act_token
        and not quant_config.is_block_quantized
    )


def _step5_fused_scatter_alignment(prepare, num_experts):
    if num_experts in (352, 368) and getattr(prepare, "_hcu_step5_wasp128_enabled", False):
        return 128
    return 256


def ht_do_dispatch(
    module,
    self,
    tokens,
    token_scales,
    rank_topk_ids,
    rank_topk_weights,
    num_experts,
    a1_scale,
    quant_config,
    defer_input_quant,
):
    _apply_step5_ht_runtime_config(self)
    ubatch_id = module.dbo_current_ubatch_id()
    pair_active = bool(module.dbo_enabled() and getattr(self, "_hcu_step5_overlap", False))
    buffer = self._hcu_step5_buffer_pair[ubatch_id] if pair_active else self.buffer
    if not hasattr(self, "_hcu_step5_pair_active"):
        self._hcu_step5_pair_active = {}
        self._hcu_step5_inflight = {}
    self._hcu_step5_pair_active[ubatch_id] = pair_active
    if pair_active:
        if ubatch_id in self._hcu_step5_inflight:
            raise RuntimeError("DeepEP communication buffer reused before its prior receiver completed")
        self._hcu_step5_inflight[ubatch_id] = [tokens, token_scales, rank_topk_ids, rank_topk_weights]
        from vllm.logger import init_logger

        init_logger("vllm.hcu.step5_deepep").info_once(
            "Step5 DeepEP dual-buffer overlap active: independent storage and event dependencies",
            scope="all",
        )
    # HCU DBO shares compute scratch between microbatches. An HT result must
    # survive a handoff until combine consumes it, so its final output needs
    # separate ownership. Recompute the policy as runtime DBO varies by step.
    reserve_profile_output = bool(
        getattr(self, "_hcu_step5_profile_dbo_output_requested", False)
    )
    # Startup profiling runs unsplit even when DBO is configured. Retain the
    # same private-output allocation there so KV planning sees its live peak.
    self._hcu_dbo_private_output = bool(module.dbo_enabled() or reserve_profile_output)
    if reserve_profile_output:
        from vllm.logger import init_logger

        init_logger("vllm.hcu.step5_deepep").info_once(
            "Step5 DeepEP DBO output reservation: unsplit profiling also owns private output",
            scope="all",
        )
    has_scales = token_scales is not None
    async_layout = bool(getattr(self, "_hcu_step5_async_layout", False))
    previous_event = module.dbo_get_previous_event(buffer.capture)
    module.dbo_yield_and_switch_from_compute_to_comm()
    (
        num_tokens_per_rank,
        num_tokens_per_rdma_rank,
        dispatch_expert_num_tokens,
        is_token_in_rank,
        event,
    ) = buffer.get_dispatch_layout(
        topk_idx=rank_topk_ids,
        num_experts=num_experts,
        previous_event=previous_event,
        async_finish=async_layout,
        allocate_on_comm_stream=False,
    )
    dispatch_previous_event = event if async_layout else previous_event
    if pair_active:
        self._hcu_step5_inflight[ubatch_id].extend([
            num_tokens_per_rank, num_tokens_per_rdma_rank, dispatch_expert_num_tokens,
            is_token_in_rank, previous_event, event,
        ])
    token_data = (tokens, token_scales) if has_scales else tokens
    post_dispatch_channel_fp8 = _uses_post_dispatch_channel_fp8_quant(
        quant_config
    )
    expert_alignment = (
        1
        if post_dispatch_channel_fp8
        else (
            256
            if (
                (quant_config.use_int8_w8a8 or quant_config.use_fp8_w8a8)
                and quant_config.is_per_act_token
                and not quant_config.is_block_quantized
            )
            else 1
        )
    )
    fused_scatter = bool(getattr(self, "_hcu_step5_fused_scatter_enabled", False))
    scatter_kwargs = {}
    if fused_scatter:
        valid_experts = {8: (352,), 16: (352, 368)}.get(self.num_dispatchers_, ())
        if not (has_scales and expert_alignment == 256 and num_experts in valid_experts):
            raise ValueError("Step5 fused scatter requires E44 with EP8 or E22/E23 with EP16 per-token FP8 scales")
        expert_alignment = _step5_fused_scatter_alignment(self, num_experts)
        data, scales = token_data
        if data.dtype != module.torch.float8_e4m3fn or scales.shape != (data.size(0), 1):
            raise ValueError("Step5 fused scatter requires FP8 [M,4096] and float32 [M,1]")
        key = (id(self.buffer), ubatch_id)
        cache = self._hcu_step5_scatter_buffers
        if key not in cache:
            cache[key] = [
                module.torch.empty((0, data.size(1)), device=data.device, dtype=data.dtype),
                module.torch.empty((0, 1), device=data.device, dtype=scales.dtype),
                module.torch.empty((0, rank_topk_ids.size(1)), device=data.device, dtype=module.torch.int32),
                module.torch.empty((0,), device=data.device, dtype=module.torch.int32),
            ]
        sx, ss, si, sm = cache[key]
        guard = self._hcu_step5_scatter_guards.setdefault(key, {})
        if guard.get("last_use") is not None:
            # A different layer can share this ubatch's buffers. Chain its
            # final Gather use into DeepEP's own stream before any overwrite.
            module.torch.cuda.current_stream().wait_event(guard["last_use"])
            dispatch_previous_event = buffer.capture()
        intranode_ep8 = (
            self.num_dispatchers_ == 8
            and os.environ.get("VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE") == "1"
            and os.environ.get("DEEP_EP_NORMAL_MNVL") != "1"
        )
        scatter_kwargs = dict(scatter_x=sx, scatter_x_scales=ss,
                              scatter_output_index=si,
                              scatter_m_indices=None if intranode_ep8 else sm)
    dispatch = buffer.dispatch_scatter if fused_scatter else buffer.dispatch
    (
        token_data,
        expert_topk_ids,
        expert_topk_weights,
        expert_num_tokens_per_expert_list,
        handle,
        event,
    ) = dispatch(
        x=token_data,
        **scatter_kwargs,
        handle=None,
        num_tokens_per_rank=num_tokens_per_rank,
        num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
        is_token_in_rank=is_token_in_rank,
        num_tokens_per_expert=dispatch_expert_num_tokens,
        topk_idx=rank_topk_ids,
        topk_weights=rank_topk_weights,
        # Channel-FP8 DeepGEMM performs its own expert permutation below.
        # Preserve the aligned tuple-dispatch contract for Channel-INT8 and
        # every other per-token quantization path.
        expert_alignment=expert_alignment,
        config=self._get_dispatch_config(),
        previous_event=dispatch_previous_event,
        async_finish=self.async_prepare and (pair_active or not module.dbo_enabled()),
        allocate_on_comm_stream=False,
    )
    if fused_scatter and reserve_profile_output and not module.dbo_enabled():
        # Share a pair across layers, and expose both ubatch input buffers to
        # startup's peak-memory measurement before KV capacity is selected.
        partner_key = (id(self.buffer), 1)
        partner = cache.get(partner_key)
        if partner is None or any(p.numel() < t.numel() for p, t in zip(partner, cache[key])):
            cache[partner_key] = [module.torch.empty_like(t) for t in cache[key]]
    # Preserve the stock ROCm fence: the next microbatch must not reuse the
    # Buffer-owned communication workspace before this dispatch completes.
    if pair_active:
        self._hcu_step5_inflight[ubatch_id].extend([
            token_data, expert_topk_ids, expert_topk_weights, event,
        ])
    else:
        self._sync_dbo_comm_if_needed()
    self.handles[module.dbo_current_ubatch_id()] = handle
    module.dbo_switch_to_compute_sync()
    return lambda: self._receiver(
        event,
        has_scales,
        token_data,
        expert_topk_ids,
        num_experts,
        expert_num_tokens_per_expert_list,
        expert_topk_weights,
        a1_scale,
        quant_config,
        defer_input_quant=defer_input_quant,
    )


def _bind_ht_exact_layout(meta, rows, top_k, counts):
    """Bind actual physical counts to a full unpadded received HT batch."""
    counts = tuple(int(c) for c in counts)
    total = sum(counts)
    if not counts or not all(0 <= c <= rows for c in counts):
        return False
    # With expert_alignment=1, every received row has at least one local
    # expert and at most top_k. Reject padded/stale/corrupt count metadata.
    if not rows <= total <= rows * top_k:
        return False
    exact_m = sum(((c + 255) // 256) * 256 for c in counts)
    meta._hcu_deepep_ht_layout = (rows, top_k, len(counts), exact_m)
    return True


def ht_receiver(
    module,
    self,
    event,
    has_scales,
    token_data,
    expert_topk_ids,
    num_experts,
    expert_num_tokens_per_expert_list,
    expert_topk_weights,
    a1_scale,
    quant_config,
    defer_input_quant,
):
    if event.event is not None:
        event.current_stream_wait()
    if has_scales:
        expert_x, expert_x_scale = token_data
    else:
        expert_x, expert_x_scale = token_data, None
    if expert_topk_ids is None:
        raise RuntimeError("DeepEP HT dispatch did not return expert_topk_ids")
    expert_topk_ids = module.torch.where(
        expert_topk_ids == -1,
        num_experts - 1 if self.rank_expert_offset == 0 else 0,
        expert_topk_ids + self.rank_expert_offset,
    )
    expert_tokens_meta = module.mk.ExpertTokensMetadata.make_from_list(
        expert_num_tokens_per_expert_list,
        device=expert_x.device,
    )
    # Counts were produced by this dispatch, after physical expert routing.
    # Consumers must still explicitly opt in before using them to shrink work.
    expert_tokens_meta._hcu_deepep_ht_local_counts = True
    ubatch_id = module.dbo_current_ubatch_id()
    if getattr(self, "_hcu_step5_fused_scatter_enabled", False):
        counts = tuple(expert_num_tokens_per_expert_list)
        alignment = _step5_fused_scatter_alignment(self, num_experts)
        expert_tokens_meta._hcu_step5_fused_scatter_alignment = alignment
        if len(counts) != num_experts // self.num_dispatchers_ or any(
            type(c) is not int or c < 0 or c % alignment for c in counts
        ):
            raise ValueError("Step5 fused scatter requires aligned counts for every local expert")
        rows = sum(counts)
        sx, ss, si, sm = self._hcu_step5_scatter_buffers[(id(self.buffer), ubatch_id)]
        if (
            self.num_dispatchers_ == 8
            and os.environ.get("VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE") == "1"
            and os.environ.get("DEEP_EP_NORMAL_MNVL") != "1"
        ):
            local_expert_ids = module.torch.arange(len(counts), device=expert_x.device, dtype=module.torch.int32)
            indices = module.torch.repeat_interleave(
                local_expert_ids, expert_tokens_meta.expert_num_tokens, output_size=rows,
            )
            sm.resize_(rows).copy_(indices)
        for tensor in (sx, ss, si, sm):
            tensor.record_stream(module.torch.cuda.current_stream())
        expert_tokens_meta._hcu_step5_fused_scatter = (sx[:rows], ss[:rows], sm[:rows], si)
        # This is the physical, already permuted dispatch layout. Bind it to
        # the received batch independently of optional compact/exact sizing.
        expert_tokens_meta._hcu_step5_fused_scatter_layout = (
            tuple(expert_topk_ids.shape), counts,
        )
        expert_tokens_meta._hcu_step5_fused_scatter_guard = self._hcu_step5_scatter_guards[(id(self.buffer), ubatch_id)]
        from vllm.logger import init_logger

        init_logger("vllm.hcu.step5_deepep").info_once(
            "Step5 DeepEP fused scatter active: communication writes expert-major GEMM input",
            scope="all",
        )
    if getattr(self, "_hcu_step5_pair_active", {}).get(ubatch_id, False):
        self._hcu_step5_inflight[ubatch_id].extend([
            expert_tokens_meta.expert_num_tokens,
            expert_tokens_meta.expert_num_tokens_cpu,
        ])
    post_dispatch_channel_fp8 = _uses_post_dispatch_channel_fp8_quant(
        quant_config
    )
    # DeepEP reports physical per-rank expert counts for exactly these rows.
    # Offset conversion above preserves local expert ownership; EPLB routing
    # to physical slots has already occurred before dispatch. Bind the cache
    # to the full received shape so chunks/remaps cannot reuse it accidentally.
    if post_dispatch_channel_fp8:
        from vllm_hcu.platforms import envs as henvs
        if henvs.optional_custom_op_enabled(henvs.VLLM_HCU_DEEPEP_HT_EXACT_LAYOUT):
            rows, top_k = expert_topk_ids.shape
            local_experts = len(expert_num_tokens_per_expert_list)
            if (
                0 < local_experts < num_experts
                and self.rank_expert_offset >= 0
                and self.rank_expert_offset % local_experts == 0
                and self.rank_expert_offset + local_experts <= num_experts
            ):
                if _bind_ht_exact_layout(
                    expert_tokens_meta, rows, top_k,
                    expert_num_tokens_per_expert_list,
                ):
                    from vllm.logger import init_logger
                    init_logger("vllm.hcu.deepep").info_once(
                        "DeepEP HT exact layout enabled from physical dispatch counts."
                    )
    if (
        not defer_input_quant
        and not quant_config.is_block_quantized
        and (
            not quant_config.is_per_act_token
            or post_dispatch_channel_fp8
        )
    ):
        expert_x_scale = None
        if expert_x.numel() != 0:
            expert_x, expert_x_scale = module.moe_kernel_quantize_input(
                expert_x,
                a1_scale,
                quant_dtype=quant_config.quant_dtype,
                per_act_token_quant=quant_config.per_act_token_quant,
                block_shape=quant_config.block_shape,
                is_scale_swizzled=quant_config.is_scale_swizzled,
            )
    return (
        expert_x,
        expert_x_scale,
        expert_tokens_meta,
        expert_topk_ids,
        expert_topk_weights,
    )


def ht_prepare_async(
    module,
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
        if topk_ids.size(1) != 1:
            raise ValueError("DeepEP HT apply_router_weight_on_input requires topk=1")
        a1 = a1 * topk_weights.to(a1.dtype)
    post_dispatch_channel_fp8 = _uses_post_dispatch_channel_fp8_quant(
        quant_config
    )
    if (
        (
            quant_config.is_block_quantized
            or (
                quant_config.is_per_act_token
                and not post_dispatch_channel_fp8
            )
        )
        and not defer_input_quant
    ):
        a1q, a1q_scale = module.moe_kernel_quantize_input(
            a1,
            quant_config.a1_scale,
            quant_dtype=quant_config.quant_dtype,
            per_act_token_quant=quant_config.per_act_token_quant,
            block_shape=quant_config.block_shape,
        )
        if a1q_scale is not None and a1q_scale.numel() == 1:
            a1q_scale = a1q_scale.view(1, 1)
        a1_post_scale = None
    else:
        a1q = a1
        a1q_scale = None
        a1_post_scale = (
            quant_config.a1_gscale
            if quant_config.quant_dtype == "nvfp4"
            else quant_config.a1_scale
        )
    return self._do_dispatch(
        tokens=a1q,
        token_scales=a1q_scale,
        rank_topk_ids=topk_ids,
        rank_topk_weights=topk_weights,
        num_experts=num_experts,
        a1_scale=a1_post_scale,
        quant_config=quant_config,
        defer_input_quant=defer_input_quant,
    )


def ht_finalize_with_buffer_pair(
    module, self, output, fused_expert_output, topk_weights, topk_ids,
    apply_router_weight_on_input, weight_and_reduce_impl, do_async, original,
):
    uid = module.dbo_current_ubatch_id()
    if not getattr(self, "_hcu_step5_pair_active", {}).get(uid, False):
        return original(
            self, output, fused_expert_output, topk_weights, topk_ids,
            apply_router_weight_on_input, weight_and_reduce_impl, do_async,
        )
    if not do_async or not module.dbo_enabled():
        raise RuntimeError("Step5 buffer-pair overlap requires the asynchronous DBO finalizer")
    buffer = self._hcu_step5_buffer_pair[uid]
    handle = self.handles[uid]
    assert handle is not None
    inflight = self._hcu_step5_inflight[uid]
    inflight.append(fused_expert_output)
    if fused_expert_output.numel():
        if isinstance(weight_and_reduce_impl, module.TopKWeightAndReduceDelegate):
            weight_and_reduce_impl = module.TopKWeightAndReduceContiguous()
        fused_expert_output = weight_and_reduce_impl.apply(
            output=None, fused_expert_output=fused_expert_output,
            topk_weights=topk_weights, topk_ids=topk_ids,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )
    inflight.append(fused_expert_output)
    previous_event = module.dbo_get_previous_event(buffer.capture)
    module.dbo_yield_and_switch_from_compute_to_comm()
    assert fused_expert_output.dtype == module.torch.bfloat16
    combined_x, _, event = buffer.combine(
        x=fused_expert_output, handle=handle, topk_weights=None,
        config=self._get_combine_config(), previous_event=previous_event,
        async_finish=True, allocate_on_comm_stream=False,
    )
    # Each ubatch has independent Buffer-owned scratch. Completion is carried
    # by the event; the shared-buffer CPU stream fence is unnecessary here.
    module.dbo_switch_to_compute()

    def receiver():
        module.dbo_switch_to_comm()
        # The copy is enqueued on the scheduler communication stream, so wait
        # on this stream rather than on the compute stream before switching.
        if event.event is not None:
            event.current_stream_wait()
        output.copy_(combined_x, non_blocking=True)
        stream = module.torch.cuda.current_stream()

        def record(value):
            if isinstance(value, module.torch.Tensor):
                if value.is_cuda:
                    value.record_stream(stream)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    record(item)

        record(inflight)
        record(combined_x)
        self._hcu_step5_inflight.pop(uid)
        self._hcu_step5_pair_active[uid] = False
        module.dbo_yield_and_switch_from_comm_to_compute()

    return receiver


def _check_step5_ll_rdma(buffer, moe, capacity):
    """Core requests the default top-k layout. Check larger layered layouts."""
    hint = getattr(buffer, "get_low_latency_rdma_size_hint", None)
    if not callable(hint):
        return
    try:
        topk = inspect.signature(hint).parameters.get("num_topk")
    except (TypeError, ValueError):
        return  # Older native wheels do not expose the keyword ABI.
    if topk is None or moe.experts_per_token == topk.default:
        return
    needed = hint(
        num_max_dispatch_tokens_per_rank=capacity,
        hidden=moe.hidden_dim,
        num_ranks=buffer.group_size,
        num_experts=moe.num_experts,
        num_topk=moe.experts_per_token,
    )
    if needed <= 0 or needed > buffer.num_rdma_bytes:
        raise ValueError(
            f"Step5 LL requires {needed} RDMA bytes for hidden={moe.hidden_dim}, "
            f"topk={moe.experts_per_token}, allocated {buffer.num_rdma_bytes}"
        )


class _Step5TPTokenBuffer:
    """Send each replicated TP token once; restore full rows after combine."""

    def __init__(self, buffer, max_tokens_per_rank, hidden_size):
        import torch
        from vllm.distributed import get_tp_group
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        self._buffer = buffer
        self._tp = get_tp_group()
        self._size, self._rank = self._tp.world_size, self._tp.rank_in_group
        if self._size != 4 or buffer.group_size != 16:
            raise ValueError("Step5 routed-token partition requires TP4/EP16")
        self._capacity = max_tokens_per_rank
        self._gather_comm = PyNcclCommunicator(
            self._tp.cpu_group, device=torch.device("cuda", torch.cuda.current_device()))
        if not self._gather_comm.available or self._gather_comm.disabled:
            raise RuntimeError("Step5 routed-token partition requires a TP gather communicator")
        self._local_output = torch.empty(
            ((max_tokens_per_rank + 3) // 4, hidden_size),
            dtype=torch.bfloat16, device=torch.cuda.current_device())

    def __getattr__(self, name):
        return getattr(self._buffer, name)

    @staticmethod
    def _complete_receive(event, hook):
        if hook is not None:
            hook()
        if event is not None and event.event is not None:
            event.current_stream_wait()

    def low_latency_dispatch(
        self, x, topk_idx, topk_weight, num_max_dispatch_tokens_per_rank,
        num_experts, quant_type=1, quant_group_size=0, fp8_round_scale=False,
        async_finish=False, return_recv_hook=False, x_scales=None, ll_route_hint=None,
    ):
        import torch

        if async_finish:
            raise ValueError("Step5 TP partition requires synchronous dispatch")
        if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
            raise ValueError("Step5 LL dispatch expects BF16 input before its FP8 quantization")
        n = x.shape[0]
        partition = n > 0 and n % self._size == 0
        if partition:
            if x.shape[-1] != self._local_output.shape[-1]:
                raise ValueError("Step5 LL dispatch width differs from the reserved buffer")
            width = n // self._size
            start = self._rank * width
            x, topk_idx, topk_weight = (
                t[start:start + width] for t in (x, topk_idx, topk_weight))
        received, counts, handle, event, hook = self._buffer.low_latency_dispatch(
            x, topk_idx, topk_weight, num_max_dispatch_tokens_per_rank, num_experts,
            quant_type=quant_type, quant_group_size=quant_group_size,
            fp8_round_scale=fp8_round_scale, async_finish=False,
            return_recv_hook=False, x_scales=x_scales, ll_route_hint=ll_route_hint)
        self._complete_receive(event, hook)
        return received, counts, (handle, n if partition else None), event, (
            (lambda: None) if return_recv_hook else None)

    def low_latency_combine(self, x, topk_idx, topk_weights, handle, **kwargs):
        import torch

        native_handle, n = handle
        if kwargs.get("async_finish", False):
            raise ValueError("Step5 TP partition requires the DBO-disabled synchronous combine")
        requested_hook = kwargs.get("return_recv_hook", False)
        # This route disables DBO. Complete send/receive in one native kernel
        # and preserve the modular caller's callback contract with a no-op.
        kwargs["return_recv_hook"] = False
        if n is None:
            output, event, hook = self._buffer.low_latency_combine(
                x, topk_idx, topk_weights, native_handle, **kwargs)
            self._complete_receive(event, hook)
            return output, event, ((lambda: None) if requested_hook else None)
        output = kwargs.pop("out", None)
        if output is None or output.shape != (n, x.shape[-1]) or not output.is_contiguous():
            raise ValueError("Step5 TP partition requires a contiguous caller-owned full output")
        if x.shape[-1] != self._local_output.shape[-1]:
            raise ValueError("Step5 LL combine width differs from the reserved buffer")
        if output.dtype != self._local_output.dtype or output.device != self._local_output.device:
            raise ValueError("Step5 LL gather requires matching output dtype and device")
        width, start = n // self._size, self._rank * (n // self._size)
        if width > self._local_output.shape[0]:
            raise ValueError("Step5 TP partition exceeds its reserved token capacity")
        local = self._local_output[:width]
        _, event, hook = self._buffer.low_latency_combine(
            x, topk_idx[start:start + width], topk_weights[start:start + width],
            native_handle, out=local, **kwargs)
        self._complete_receive(event, hook)
        # Enqueue at the combine call site, before shared-expert TP reduction.
        # A deferred gather callback could invert collective order between ranks.
        self._gather_comm.all_gather(output, local, stream=torch.cuda.current_stream())
        return output, event, ((lambda: None) if requested_hook else None)

    def get_next_low_latency_combine_buffer(self, handle):
        native_handle, _ = handle
        return self._buffer.get_next_low_latency_combine_buffer(native_handle)


def ll_init(
    original,
    self,
    buffer,
    max_tokens_per_rank,
    num_dispatchers,
    use_fp8_dispatch=False,
    global_to_physical=None,
    physical_to_global=None,
    local_expert_global_ids=None,
    use_int8_dispatch=False,
):
    if use_fp8_dispatch and use_int8_dispatch:
        raise ValueError("DeepEP LL dispatch cannot enable FP8 and INT8 simultaneously")
    original(
        self,
        buffer,
        max_tokens_per_rank,
        num_dispatchers,
        use_fp8_dispatch,
        global_to_physical,
        physical_to_global,
        local_expert_global_ids,
    )
    self.use_int8_dispatch = bool(use_int8_dispatch)
    self._vllm_hcu_clean_low_latency_buffer = False
    self._hcu_low_latency_dispatch_abi = _has_hcu_low_latency_dispatch_abi(buffer)
    self._hcu_low_latency_cleanup_topk = _has_topk_low_latency_cleanup_abi(buffer)
    # The constructor is shared with DeepEP auto and has no MoE geometry.
    self._hcu_step5_ll_transport = False


def configure_step5_ll_tp_tokens(prepare, moe):
    """Install the TP adapter after the HCU FP8 dispatch decision."""
    from vllm_hcu.runtime_compat.step5 import is_step5_tp4_deepep_ll

    if henvs.optional_custom_op_enabled(
        os.environ.get("HCU_STEP5_DEEPEP_TP_TOKENS") == "1"
    ):
        from vllm.config import get_current_vllm_config_or_none
        from vllm_hcu.runtime_compat.step5 import is_step5_config

        config = get_current_vllm_config_or_none()
        if config is None or not is_step5_config(config):
            return
        parallel = config.parallel_config
        if not (
            prepare.num_dispatchers_ == 8
            and parallel.tensor_parallel_size == 4
            and parallel.data_parallel_size == parallel.data_parallel_size_local == 2
            and parallel.all2all_backend == "deepep_low_latency"
            and not parallel.use_ubatching
            and not config.compilation_config.pass_config.enable_sp
            and int(os.environ.get("HCU_DBO_MIN_TOKENS", "0")) == 0
            and not moe.is_sequence_parallel
            and moe.hidden_dim == 4096
            and moe.num_experts == 352
            and prepare.use_fp8_dispatch
            and prepare._hcu_low_latency_dispatch_abi
            and os.environ.get("HCU_STEP5_DEEPEP_SWIGLUSTEP") == "1"
        ):
            raise ValueError(
                "Step5 LL token partition requires single-node TP4/DP2/EP8, "
                "FP8 SwiGLUStep, the HCU DeepEP ABI, and DBO disabled"
            )
        from .step5_ll_tp_tokens import Step5LLTPTokenBuffer

        buffer = prepare.buffer
        proxy = getattr(buffer, "_hcu_step5_tp_tokens_proxy", None)
        if proxy is None:
            proxy = Step5LLTPTokenBuffer(
                buffer, prepare.max_tokens_per_rank, moe.hidden_dim
            )
            buffer._hcu_step5_tp_tokens_proxy = proxy
        prepare.buffer = proxy
        prepare._hcu_step5_tp_tokens = True
    elif (
        henvs.optional_custom_op_enabled(True)
        and is_step5_tp4_deepep_ll()
        and not moe.is_sequence_parallel
        and (
            prepare._hcu_low_latency_dispatch_abi
            or henvs.VLLM_HCU_DPSK_V4_DEEPEP_LL_USE_HCU_DISPATCH_API
        )
    ):
        import weakref

        # Core passes this same (possibly rounded-up) width to get_handle.
        # Allocate before graph capture and share one scratch per LL handle.
        buffer = prepare.buffer
        reference = getattr(buffer, "_hcu_step5_ep16_proxy", None)
        proxy = reference() if reference is not None else None
        if proxy is None:
            _check_step5_ll_rdma(buffer, moe, prepare.max_tokens_per_rank)
            proxy = _Step5TPTokenBuffer(buffer, prepare.max_tokens_per_rank, moe.hidden_dim)
            proxy._routing = (moe.num_experts, moe.experts_per_token)
            buffer._hcu_step5_ep16_proxy = weakref.ref(proxy)
        elif proxy._capacity != prepare.max_tokens_per_rank:
            raise ValueError("Step5 LL shared transport capacity changed after construction")
        elif proxy._local_output.shape[1] != moe.hidden_dim:
            raise ValueError("Step5 LL shared transport width changed after construction")
        elif proxy._routing != (moe.num_experts, moe.experts_per_token):
            raise ValueError("Step5 LL shared transport routing layout changed after construction")
        prepare.buffer = proxy
        prepare._hcu_step5_ll_transport = True
        prepare._vllm_hcu_clean_low_latency_buffer = True


def ll_do_quant(module, self, x, a1_dtype, quant_config, expert_num_tokens=None):
    if self.use_fp8_dispatch:
        block_k = (
            quant_config.block_shape[1]
            if quant_config.block_shape is not None
            else None
        )
        if block_k == module.DEEPEP_QUANT_BLOCK_SIZE or (
            block_k is None and quant_config.per_act_token_quant
        ):
            if not isinstance(x, tuple) or len(x) != 2:
                raise RuntimeError("DeepEP LL FP8 dispatch did not return data and scales")
            x, x_scales = x
            if block_k is None:
                x_scales = module.normalize_batched_scales_shape(x_scales, x.size(0))
            return x, x_scales
        x_fp8, x_scales = x
        x = module.dequant_fp8(x_fp8, x_scales).to(dtype=a1_dtype)
    elif self.use_int8_dispatch:
        if not isinstance(x, tuple) or len(x) != 2:
            raise RuntimeError("DeepEP LL INT8 dispatch did not return data and scales")
        return x

    q_dtype = quant_config.quant_dtype
    if q_dtype == "nvfp4" and module.envs.VLLM_DEEPEPLL_NVFP4_DISPATCH:
        if not isinstance(x, tuple):
            raise RuntimeError("DeepEP LL NVFP4 dispatch did not return data and scales")
        x_scales = x[1]
        x = x[0].permute(2, 0, 1)
        num_experts, _, _ = x.shape
    else:
        if q_dtype == "nvfp4":
            q_dtype = None
        if not isinstance(x, module.torch.Tensor):
            raise RuntimeError("DeepEP LL unquantized dispatch returned a non-tensor")
        num_experts, _, hidden_dim = x.size()
        if (
            q_dtype == module.torch.int8
            and quant_config.per_act_token_quant
            and expert_num_tokens is not None
        ):
            from vllm.model_executor.layers.fused_moe import utils as moe_utils

            try:
                x, x_scales = moe_utils._int8_quantize(
                    x,
                    quant_config.a1_scale,
                    True,
                    quant_config.block_shape,
                    expert_num_tokens=expert_num_tokens,
                )
            except TypeError as exc:
                raise RuntimeError(
                    "HCU DeepEP INT8 requires the atomic MoE utils patch with "
                    "expert_num_tokens support"
                ) from exc
        else:
            x = x.view((-1, hidden_dim))
            x, x_scales = module.moe_kernel_quantize_input(
                x,
                quant_config.a1_scale,
                q_dtype,
                quant_config.per_act_token_quant,
                quant_config.block_shape,
            )
            x = x.view((num_experts, -1, hidden_dim))
    if q_dtype is not None and q_dtype != "nvfp4":
        if x_scales is None:
            raise RuntimeError("DeepEP LL quantization did not return scales")
        x_scales = module.normalize_batched_scales_shape(x_scales, num_experts)
    return x, x_scales


def ll_receiver(
    module,
    self,
    expert_x,
    expert_num_tokens,
    a1_scale,
    a1_dtype,
    quant_config,
):
    expert_x, expert_x_scale = self._do_quant(
        expert_x,
        a1_dtype,
        quant_config,
        expert_num_tokens,
    )
    expert_tokens_meta = module.mk.ExpertTokensMetadata(
        expert_num_tokens=expert_num_tokens,
        expert_num_tokens_cpu=None,
    )
    if getattr(self, "_hcu_step5_tp_tokens", False):
        expert_tokens_meta._hcu_step5_tp_tokens = True
    return expert_x, expert_x_scale, expert_tokens_meta, None, None


def ll_prepare_async(
    module,
    original,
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
    from vllm_hcu.platforms import envs as henvs

    hcu_dispatch_abi = getattr(self, "_hcu_low_latency_dispatch_abi", None)
    if hcu_dispatch_abi is None:
        hcu_dispatch_abi = _has_hcu_low_latency_dispatch_abi(
            getattr(self, "buffer", None)
        )
        self._hcu_low_latency_dispatch_abi = hcu_dispatch_abi
    use_hcu_api = bool(
        hcu_dispatch_abi
        or (
            henvs.VLLM_HCU_USE_CUSTOM_OPS
            and henvs.VLLM_HCU_DPSK_V4_DEEPEP_LL_USE_HCU_DISPATCH_API
        )
    )
    if not self.use_int8_dispatch and not use_hcu_api:
        return original(
            self,
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant,
        )
    if defer_input_quant:
        raise NotImplementedError("HCU DeepEP LL dispatch does not support defer_input_quant")
    hidden_size = a1.size(1)
    if hidden_size not in self.SUPPORTED_HIDDEN_SIZES:
        raise ValueError(f"DeepEP LL unsupported hidden size {hidden_size}")
    if self.use_fp8_dispatch and hidden_size % 128 != 0:
        raise ValueError("DeepEP LL FP8 dispatch requires hidden size divisible by 128")

    use_nvfp4 = bool(
        quant_config.quant_dtype == "nvfp4"
        and module.envs.VLLM_DEEPEPLL_NVFP4_DISPATCH
    )
    qc_scale = quant_config.a1_gscale if use_nvfp4 else quant_config.a1_scale
    has_per_token_scales = (
        qc_scale.numel() != 1
        if qc_scale is not None
        else (
            quant_config.a2_scale.numel() != 1
            if quant_config.a2_scale is not None
            else False
        )
    )
    if not use_nvfp4 and has_per_token_scales:
        raise ValueError("DeepEP LL cannot dispatch externally supplied per-token scales")
    if apply_router_weight_on_input:
        if topk_ids.size(1) != 1:
            raise ValueError("DeepEP LL apply_router_weight_on_input requires topk=1")
        a1 = a1 * topk_weights.to(a1.dtype)

    dispatch_topk_ids = self._map_global_to_physical_ids(topk_ids)
    quant_type = (
        3
        if self.use_ue8m0_dispatch
        else 1
        if self.use_int8_dispatch
        else 2
        if self.use_fp8_dispatch
        else 0
    )
    quant_group_size = 0
    if self.use_fp8_dispatch:
        block_k = quant_config.block_shape[1] if quant_config.block_shape else None
        quant_group_size = (
            0
            if block_k is None and quant_config.per_act_token_quant
            else module.DEEPEP_QUANT_BLOCK_SIZE
        )
    step5_ll = getattr(self, "_hcu_step5_ll_transport", False)
    clean_required = getattr(self, "_vllm_hcu_clean_low_latency_buffer", False) and (
        not getattr(self.buffer, "_hcu_step5_ll_initialized", False)
        if step5_ll else _claim_ll_buffer_cleanup(self.buffer)
    )
    if clean_required:
        if step5_ll and module.torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Step5 LL initialization must finish before graph capture")
        cleanup = getattr(self.buffer, "clean_low_latency_buffer", None)
        if not callable(cleanup):
            raise RuntimeError(
                "HCU DeepEP LL buffer does not expose clean_low_latency_buffer"
            )
        # Layered LL cleanup must use the following dispatch's router width.
        # Older DeepEP wheels have a four-argument cleanup without this layout.
        cleanup_kwargs = (
            {"num_topk": dispatch_topk_ids.size(1)}
            if self._hcu_low_latency_cleanup_topk
            else {}
        )
        cleanup(
            self.max_tokens_per_rank,
            hidden_size,
            num_experts,
            quant_group_size,
            **cleanup_kwargs,
        )
        if step5_ll:
            import torch.distributed as dist
            from vllm.distributed import get_ep_group

            module.torch.cuda.synchronize()
            dist.barrier(group=get_ep_group().cpu_group)
            # Pure LL never hands this buffer to HT. Its kernels reset the
            # next slot themselves; graph warmups must not repeat CPU barriers.
            self.buffer._hcu_step5_ll_initialized = True
    try:
        if use_hcu_api:
            result = self.buffer.low_latency_dispatch(
                a1,
                dispatch_topk_ids,
                topk_weights,
                self.max_tokens_per_rank,
                num_experts,
                quant_type=quant_type,
                quant_group_size=quant_group_size,
                fp8_round_scale=self.use_ue8m0_dispatch,
                async_finish=False,
                return_recv_hook=True,
            )
        else:
            # Compatibility with the HCU DeepEP v0.15-style API used by the
            # legacy INT8 path.  This branch is entered only for explicit INT8.
            result = self.buffer.low_latency_dispatch(
                a1,
                dispatch_topk_ids,
                topk_weights,
                self.max_tokens_per_rank,
                num_experts,
                quant_type=1,
                fp8_round_scale=False,
                async_finish=False,
                return_recv_hook=True,
            )
    except (TypeError, AttributeError) as exc:
        raise RuntimeError(
            "HCU DeepEP LL dispatch was enabled, but the installed DeepEP "
            "buffer does not expose the required HCU dispatch API"
        ) from exc
    expert_x, expert_num_tokens, handle, _, hook = result
    self.handles[module.dbo_current_ubatch_id()] = handle
    return hook, lambda: self._receiver(
        expert_x,
        expert_num_tokens,
        quant_config.a1_scale,
        a1.dtype,
        quant_config,
    )


__all__ = [
    "ht_do_dispatch",
    "ht_prepare_async",
    "ht_receiver",
    "ll_do_quant",
    "ll_init",
    "ll_prepare_async",
    "ll_receiver",
    "slimquant_w4a8_fixed_deepep_use_low_latency",
    "slimquant_w4a8_uses_deepep_auto",
]
