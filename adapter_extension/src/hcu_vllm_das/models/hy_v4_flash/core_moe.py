# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core033 Flash FFN and latent MoE.

The routed factory owns its latent-space TP reduction. Shared experts own a
separate hidden-space TP reduction. Neither replicated up nor the final sum
performs another collective by default. For qualified TP4 W4A8 layers an
opt-in path reduces the sum once, after the bias-free replicated projection.
"""

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.models.hy_v4.nvidia.moe import HYV4FeedForward as CoreHYV4FeedForward
from vllm.models.hy_v4.nvidia.moe import HYV4MoEFused as CoreHYV4MoEFused


def _check_quantization(config, quant_config, *, for_moe=False):
    from hcu_vllm_das.models.hy_v4_flash.quantization import (
        prepare_flash_quant_config,
    )

    return prepare_flash_quant_config(config, quant_config, for_moe=for_moe)


def _late_reduce_policy(layer, config, quant_config, prefix):
    if layer.tp_size != 4 or not config.num_shared_experts:
        return False
    if (config.hidden_size, config.routed_expert_hidden_size) != (3072, 1536):
        return False
    from hcu_vllm_das.models.hy_v4_flash.tp_policy import agree_tp4_fast_path

    current = get_current_vllm_config()
    # Core also accepts an opaque SupportsHash. It cannot carry a TP
    # decision in its cache key, so vote no without replacing the object.
    options = current.additional_config
    eligible = False
    if isinstance(options, dict) and options.get("hyv4_flash_late_moe_reduce") is True:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        from hcu_vllm_das.models.hy_v4_flash.aiter_w4a8_moe import (
            HYV4FlashAiterW4A8Config,
        )

        # A quantized activation or a per-rank bias would change the result
        # even in FP32. A fixed cache directory bypasses Core's config hash.
        proj = layer.routed_expert_up_proj
        eligible = (
            isinstance(quant_config, HYV4FlashAiterW4A8Config)
            and type(proj.quant_method) is UnquantizedLinearMethod
            and proj.bias is None
            and proj.weight.dtype == torch.bfloat16
            and not current.compilation_config.cache_dir
        )
    # All ranks must vote even on a local opt-out. Both normal and AOT
    # compilation need the group decision to invalidate stale graphs.
    decision = agree_tp4_fast_path(layer.tp_size, eligible)
    if isinstance(options, dict):
        current.additional_config = {
            **options,
            f"_hcu_hyv4_late_reduce_v1_{prefix}": decision,
        }
    return decision


def _maybe_fuse_router(layer, config, quant_config, prefix):
    if (
        layer.tp_size != 4
        or (config.num_experts, config.num_experts_per_tok) != (512, 16)
        or (config.hidden_size, config.routed_expert_hidden_size) != (3072, 1536)
    ):
        return
    from hcu_vllm_das.models.hy_v4_flash.tp_policy import agree_tp4_fast_path

    current = get_current_vllm_config()
    options = current.additional_config
    eligible = False
    if isinstance(options, dict) and options.get("hyv4_flash_fused_router") is True:
        from vllm import envs
        from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
            GroupedTopKRouter,
        )

        from hcu_vllm_das.models.hy_v4_flash.aiter_w4a8_moe import (
            HYV4FlashAiterW4A8Config,
        )

        eligible = (
            isinstance(quant_config, HYV4FlashAiterW4A8Config)
            and type(layer.experts.router) is GroupedTopKRouter
            and not current.compilation_config.cache_dir
            and not envs.VLLM_BATCH_INVARIANT
            and hasattr(torch.ops._moe_C, "topk_sigmoid")
        )
    enabled = agree_tp4_fast_path(layer.tp_size, eligible)
    if isinstance(options, dict):
        current.additional_config = {
            **options,
            f"_hcu_hyv4_fused_router_v1_{prefix}": enabled,
        }
    if enabled:
        from hcu_vllm_das.models.hy_v4_flash.router import HYV4FlashFusedRouter

        layer.experts.router = HYV4FlashFusedRouter.from_router(layer.experts.router)


class HYV4FlashFeedForward(CoreHYV4FeedForward):
    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        quant_config = _check_quantization(config, quant_config)
        super().__init__(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.post_fc2_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = super().forward(x)
        return self.post_fc2_norm(result) if self.post_fc2_norm is not None else result


class HYV4FlashMoE(CoreHYV4MoEFused):
    """Keep Core loader identity/names, but compose latent experts explicitly.

    Latent execution currently admits ordinary TP only. EP/DP/PCP/SP and EPLB
    require an independently verified shared/routed ownership contract and are
    rejected rather than silently mixing reduction domains.
    """

    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        enable_eplb: bool = False,
    ) -> None:
        quant_config = _check_quantization(config, quant_config, for_moe=True)
        if quant_config is not None and enable_eplb:
            raise NotImplementedError("Flash quantized MoE does not admit EPLB")
        latent = getattr(config, "routed_expert_hidden_size", None)
        if latent is None:
            super().__init__(
                config,
                quant_config=quant_config,
                prefix=prefix,
                enable_eplb=enable_eplb,
            )
            self.routed_expert_down_proj = None
            self.routed_expert_up_proj = None
        else:
            nn.Module.__init__(self)
            if type(latent) is not int or latent <= 0:
                raise ValueError("routed_expert_hidden_size must be a positive integer")
            parallel = get_current_vllm_config().parallel_config
            if parallel.enable_expert_parallel:
                if quant_config is None:
                    raise NotImplementedError("Flash latent MoE requires ordinary TP without W4A8")
                from hcu_vllm_das.models.hy_v4_flash.quantization import is_ep_w4a8_config

                if not (is_ep_w4a8_config(quant_config)
                        and (config.hidden_size, latent, config.expert_hidden_dim,
                             config.num_experts, config.num_experts_per_tok)
                        == (3072, 1536, 1536, 512, 16)):
                    raise NotImplementedError("Flash latent EP requires AITER W4A8 512x16")
            if (
                parallel.enable_elastic_ep
                or parallel.data_parallel_size != 1
                or parallel.prefill_context_parallel_size != 1
                or parallel.decode_context_parallel_size != 1
                or parallel.use_sequence_parallel_moe
                or parallel.enable_eplb
                or enable_eplb
                or parallel.eplb_config.num_redundant_experts != 0
            ):
                raise NotImplementedError(
                    "Core033 Flash latent MoE currently requires ordinary TP or W4A8 TP4/EP4 "
                    "(no DP/PCP/DCP/SP/EPLB)"
                )
            if config.hidden_act != "silu":
                raise ValueError("Core033 Flash latent experts require silu")
            self.tp_size = get_tensor_model_parallel_world_size()
            if self.tp_size > config.num_experts:
                raise ValueError("Tensor parallel size exceeds the number of experts")
            self.enable_eplb = False
            self.n_routed_experts = config.num_experts
            self.n_logical_experts = self.n_routed_experts
            self.n_redundant_experts = 0
            self.prefix = prefix
            self.gate = GateLinear(
                config.hidden_size,
                config.num_experts,
                bias=False,
                out_dtype=torch.float32,
                params_dtype=torch.float32,
                prefix=f"{prefix}.gate",
            )
            if (config.hidden_size, config.num_experts) == (3072, 512) and quant_config is not None:
                from hcu_vllm_das.models.hy_v4_flash.router_blaslt import bind_flash_gate

                bind_flash_gate(self.gate, quant_config)
            self.expert_bias = nn.Parameter(
                torch.empty(config.num_experts, dtype=torch.float32)
            )
            self.routed_expert_down_proj = ReplicatedLinear(
                config.hidden_size,
                latent,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            self.routed_expert_up_proj = ReplicatedLinear(
                latent,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_up_proj",
            )
            self._late_reduce = (
                not parallel.enable_expert_parallel
                and _late_reduce_policy(self, config, quant_config, prefix)
            )
            self.shared_experts = (
                CoreHYV4FeedForward(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.expert_hidden_dim
                    * config.num_shared_experts,
                    hidden_act=config.hidden_act,
                    quant_config=quant_config,
                    reduce_results=not self._late_reduce,
                    prefix=f"{prefix}.shared_experts",
                )
                if config.num_shared_experts > 0
                else None
            )
            limit = getattr(config, "swiglu_limit", 0)
            self.experts = FusedMoEFactory(
                num_experts=self.n_routed_experts,
                top_k=config.num_experts_per_tok,
                hidden_size=latent,
                intermediate_size=config.expert_hidden_dim,
                renormalize=config.route_norm,
                quant_config=quant_config,
                prefix=f"{prefix}.experts",
                enable_eplb=False,
                num_redundant_experts=0,
                scoring_func="sigmoid",
                use_grouped_topk=True,
                num_expert_group=1,
                topk_group=1,
                routed_scaling_factor=getattr(config, "router_scaling_factor", 1.0),
                e_score_correction_bias=self.expert_bias,
                shared_experts=None,
                reduce_results=not self._late_reduce,
                swiglu_limit=float(limit) if limit and float(limit) > 0 else None,
            )
            # A TP group need not partition experts. Use the same authoritative
            # map as the upstream layer, including uneven EP partitions.
            mapping = self.experts.routed_experts.expert_map_manager
            self.ep_size, self.ep_rank = mapping.ep_size, mapping.ep_rank
            self.n_physical_experts = mapping.global_num_experts
            self.n_local_physical_experts = mapping.local_num_experts
        # W4A8's eager reference combines router slots in deterministic score
        # order. This is an instance-local Core router, not a global patch.
        if getattr(config, "flash_w4a8_backend", "disabled") == "adapter_reference":
            from hcu_vllm_das.models.hy_v4_flash.router import HYV4FlashStableRouter

            self.experts.router = HYV4FlashStableRouter.from_router(self.experts.router)
        elif latent is not None:
            _maybe_fuse_router(self, config, quant_config, prefix)
            router = getattr(self.experts, "router", None)
            if router is not None:
                from hcu_vllm_das.models.hy_v4_flash.single_group import (
                    bind_single_group,
                )

                bind_single_group(router)
        self.combine_output_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.routed_expert_down_proj is None:
            result = super().forward(hidden_states)
        else:
            orig_shape = hidden_states.shape
            flat = hidden_states.reshape(-1, orig_shape[-1])
            router_logits, _ = self.gate(flat)
            latent, _ = self.routed_expert_down_proj(flat)
            routed = self.experts(hidden_states=latent, router_logits=router_logits)
            result, _ = self.routed_expert_up_proj(routed)
            if self.shared_experts is not None:
                result = result + self.shared_experts(flat)
            if self._late_reduce:
                result = tensor_model_parallel_all_reduce(result)
            result = result.reshape(orig_shape)
        return (
            self.combine_output_norm(result)
            if self.combine_output_norm is not None
            else result
        )
