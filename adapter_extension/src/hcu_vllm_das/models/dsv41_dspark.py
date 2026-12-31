# SPDX-License-Identifier: Apache-2.0
"""HCU V4.1 draft construction and context KV insertion.

The native loader and the compressed-tensors scale-alias load view belong to the
adapter (`hcu_adapter.dsv41_draft_weight_alias`): they are the naming bridge the
distinct channel-FP8 route creates, which is an adapter route this plugin does
not own. This plugin owns the AG-RS construction config, the draft compute
path, and admission to checkpoint shard filtering for PCP and DP drafts.
"""
from __future__ import annotations

import torch

from ..adapter_api import adapter_module as _adapter_module

HcuDSV41DraftWeightAliasModel = _adapter_module('dsv41_draft_weight_alias').HcuDSV41DraftWeightAliasModel


class HcuDSparkDeepseekV41ForCausalLM(HcuDSV41DraftWeightAliasModel):
    """Keep native draft construction/loading; own CT DP communication policy."""

    def __init__(self, *, vllm_config, prefix=""):
        from vllm.config import set_current_vllm_config
        from hcu_vllm_das.dspark_agrs import _owned_quant_kind, draft_config
        from hcu_vllm_das.dspark_backend import native_draft_ll_requested
        from hcu_vllm_das.dspark_post import requested, initialize_owned

        native_ll = native_draft_ll_requested(vllm_config)
        filter_draft = native_ll
        constructor_config = vllm_config
        constructor = super().__init__
        if requested(vllm_config):
            constructor = lambda **kwargs: initialize_owned(self, **kwargs)

        target_parallel = getattr(vllm_config.speculative_config, 'target_parallel_config', None)

        # CT W4A8 and Channel-FP8 drafts both take a private AG-RS construction
        # config so they do not allocate a second DeepEP/RocSHMEM LL buffer on
        # top of the target's already-resident weights.
        if (
            _owned_quant_kind(vllm_config) is not None
            and vllm_config.parallel_config.data_parallel_size > 1
            and not native_ll
        ):
            local = draft_config(vllm_config)
            filter_draft = True
            constructor_config = local
            # Native draft decoder construction reads current_config as well as
            # its explicit argument. Keep both references on the same private
            # copy and retain native compiler live tables for layer discovery.
            with set_current_vllm_config(local):
                constructor(vllm_config=local, prefix=prefix)
        elif (
            _owned_quant_kind(vllm_config) is not None
            and getattr(target_parallel, 'prefill_context_parallel_size', 1) > 1
        ):
            from vllm.logger import init_logger
            from ..pcp_dspark_draft import draft_config as pcp_draft_config, moe_pcp_size

            local = pcp_draft_config(vllm_config)
            constructor_config = local
            with set_current_vllm_config(local):
                constructor(vllm_config=local, prefix=prefix)
            filter_draft = True
            init_logger('vllm.hcu_dspark_pcp').info(
                'HCU PCP DSpark drafter ready: attention_PCP=%d expert_PCP=%d speculative_tokens=%d',
                local.parallel_config.prefill_context_parallel_size, moe_pcp_size(local),
                local.speculative_config.num_speculative_tokens,
            )
        else:
            constructor(vllm_config=vllm_config, prefix=prefix)

        # Use the same mapping as Core's load_weights. Its safetensors loader
        # keeps mixed shards and skips files containing only target weights.
        # The default DP low-latency path does not construct an AG/RS copy.
        if (filter_draft and not hasattr(self, "is_unused_checkpoint_weight")
                and _adapter_module("hcu_env").vllm_custom_ops_allowed()):
            self.is_unused_checkpoint_weight = self._is_unused_draft_weight

        # Draft decoder layers use the native constructor, so the target's
        # HcuV41Fp4DecoderLayer activation binding never visits them. Reuse the
        # same guarded consumer contract with the actual construction config;
        # keep CT INT8, heterogeneous/mega MoE and unsupported topology native.
        quant_kind = _owned_quant_kind(constructor_config)
        if quant_kind == "channel_fp8":
            from ..moe.shared_act_quant import bind_dspark_shared_experts_fp8
            from ..quantization.channel_projections import ChannelProjections

            self._hcu_channel_projections = ChannelProjections(
                self, draft=True, dtype=constructor_config.model_config.dtype
            )
            bind_dspark_shared_experts_fp8(constructor_config, self.model)
            from ..qkv_split import bind_dspark_qkv

            bind_dspark_qkv(self.model)
        self._hcu_int8_markov = False
        if quant_kind == "ct_w4a8":
            from ..w4a8_projections import bind_vocab_head, bind_wo_a

            bind_wo_a(self.model.layers, constructor_config.quant_config)
            self._hcu_int8_markov = bind_vocab_head(
                self.model.markov_head.markov_w2, constructor_config.quant_config,
                "model.markov_head.markov_w2",
            )
            if self._hcu_int8_markov and getattr(self.config, "dspark_draft_topk", None):
                raise ValueError("DSV4.1 INT8 Markov Head requires full-vocabulary drafting")
        if native_ll:
            from hcu_vllm_das.dspark_ll import install_model_entry_reset
            install_model_entry_reset(self, vllm_config, 128)
        self._hcu_markov_pointwise = native_ll and not self._hcu_int8_markov
        self._hcu_markov_int8_fused = native_ll and self._hcu_int8_markov

    def load_weights(self, weights):
        convert = getattr(self, "_hcu_channel_projections", None)
        if convert is not None:
            weights = convert(weights)
        return super().load_weights(weights)

    def _is_unused_draft_weight(self, name: str) -> bool:
        return self._remap_dspark_name(name) is None

    def get_pcp_context_projector(self, config):
        from vllm.model_executor.layers.linear import (
            ReplicatedLinear,
            UnquantizedLinearMethod,
        )

        from ..dspark_agrs import _owned_quant_kind
        from ..layer_split_config import layer_split_enabled

        parallel = config.parallel_config
        spec = config.speculative_config
        if (
            (
                parallel.tensor_parallel_size,
                parallel.pipeline_parallel_size,
                parallel.data_parallel_size,
                parallel.decode_context_parallel_size,
                parallel.prefill_context_parallel_size,
            ) != (1, 1, 1, 1, 8)
            or not parallel.enable_expert_parallel
            or parallel.all2all_backend != "deepep_high_throughput"
            or not config.model_config.enforce_eager
            or spec is None
            or spec.method != "dspark"
            or not spec.draft_model_config.enforce_eager
            or getattr(spec, "enable_adaptive_verification", False)
            or not layer_split_enabled(config)
            or _owned_quant_kind(config) != "ct_w4a8"
        ):
            return None
        proj = self.model.main_proj
        if (
            type(proj) is not ReplicatedLinear
            or type(proj.quant_method) is not UnquantizedLinearMethod
            or proj.weight.dtype != torch.bfloat16
        ):
            return None
        return self._project_pcp_context

    def _project_pcp_context(self, aux_hidden_states):
        return self.combine_hidden_states(torch.cat(aux_hidden_states, dim=-1))

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self, context_states, context_positions, context_slot_mappings=None,
    ) -> None:
        """Write the draft's sliding-window context cache without a dummy query."""
        if context_slot_mappings is None:
            # Core profiles the projection and normalization without writing KV.
            return super().precompute_and_store_context_kv(
                context_states, context_positions, context_slot_mappings,
            )

        insert = getattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert", None)
        if insert is None:
            return super().precompute_and_store_context_kv(
                context_states, context_positions, context_slot_mappings,
            )

        for index, layer in enumerate(self.model.layers):
            slots = context_slot_mappings[index]
            attn = layer.attn
            qr_kv, _ = attn.fused_wqa_wkv(context_states)
            kv = attn.kv_norm(qr_kv[..., attn.q_lora_rank :])
            if slots is None:
                continue

            swa = attn.swa_cache_layer
            cache = swa.kv_cache
            fp8_scale = (
                attn._flashinfer_fp8_kv_scale
                if cache.dtype == torch.float8_e4m3fn else None
            )
            # The same KV RoPE, quantization and paged write as the fused Q/KV op.
            # Context tokens have no query, so schedule only the KV branch.
            insert(
                kv.contiguous(),
                cache,
                slots,
                context_positions,
                attn.rotary_emb.cos_sin_cache,
                swa.block_size,
                fp8_scale,
                attn.kv_mxfp8,
            )

    def sample_sequential(self, speculator, num_reqs, head_hidden):
        from hcu_vllm_das.dspark_greedy_admission import sample_sequential
        if sample_sequential(self, speculator, num_reqs, head_hidden):
            return True
        return super().sample_sequential(speculator, num_reqs, head_hidden)
