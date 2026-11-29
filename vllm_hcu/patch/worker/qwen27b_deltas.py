# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Qwen 27B deltas against the DTK vLLM 29071fe and FlashAttention 38948d7 sources.

Each entry pairs a function's AST fingerprint with exact, unique source
anchors. Only the changed portions of the audited functions are carried
here so the untouched vLLM implementations remain the source of truth."""

FUNCTION_DELTAS = {
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": (
        ("QwenGatedDeltaNetAttention.__init__",
         "1ccd82f90bbc1936cc548f8a14d264dbb135ef4f78c147f16fa29b90c8a578bb", (
            ('''
    self.chunk_gated_delta_rule = ChunkGatedDeltaRule()
    self.gdn_prefill_backend = self.chunk_gated_delta_rule.gdn_prefill_backend
    self._prefill_kernels_warmed_up = False
''',
             '''
    self.chunk_gated_delta_rule = ChunkGatedDeltaRule()
    self.use_hcu_decode_o_fp8 = os.environ.get("VLLM_HCU_QWEN27B_DECODE_O_FP8") == "1"
    self.hcu_qwen27b_batch_sweep = (
        os.environ.get("VLLM_HCU_QWEN27B_BATCH_SWEEP") == "1"
    )
    if self.use_hcu_decode_o_fp8:
        import vllm_hcu.ops.qwen27b_o_proj_fp8  # register the custom op

    self.gdn_prefill_backend = self.chunk_gated_delta_rule.gdn_prefill_backend
    self._prefill_kernels_warmed_up = False
'''),
         )),
        ("QwenGatedDeltaNetAttention.rearrange_mixed_qkv",
         "b06cd541c5c96c1194d7672156e85a6f1807f09b128604b41ee23795a07a012c", (
            ('''    v_dim = self.value_dim // self.tp_size

    query, key, value = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)

    fused = torch.cat(
        [query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0
    )

    q_size = seq_len * q_dim
''',
             '''    v_dim = self.value_dim // self.tp_size

    if (
        os.environ.get("VLLM_HCU_QWEN27B_DECODE_GDN_PACK") == "1"
        and not torch.compiler.is_compiling()
        and seq_len in (4, 8, 16, 32)
        and (q_dim, k_dim, v_dim) == (2048, 2048, 6144)
        and mixed_qkv.is_cuda and mixed_qkv.dtype == torch.bfloat16
        and mixed_qkv.ndim == 2 and mixed_qkv.shape[1] == 10240
        and mixed_qkv.stride(1) == 1
    ):
        from vllm_hcu.ops.qwen27b_gdn_pack import pack

        fused = pack(mixed_qkv, 2048)
    else:
        query, key, value = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)
        fused = torch.cat(
            [query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0
        )

    q_size = seq_len * q_dim
'''),
         )),
        ("QwenGatedDeltaNetAttention.forward",
         "15bc850a3deca50bf1a7ce6b95681964d4eb00dc5331a5189d8dc5d1d568a00a", (
            ('''    self,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    return self._forward_method(hidden_states)
''',
             '''    self,
    hidden_states: torch.Tensor,
    projected_qkvz: torch.Tensor | None = None,
) -> torch.Tensor:
    if projected_qkvz is None:
        return self._forward_method(hidden_states)
    return self._forward_method(hidden_states, projected_qkvz=projected_qkvz)
'''),
         )),
        ("QwenGatedDeltaNetAttention._output_projection",
         "aeed89c1da2869f34e8134b8b8cba57f393ae9695c4e9f2e00f928089ecac095", (
            ('''    by the compilation pass when fuse_norm_quant is enabled.
    """
    z_shape_og = z.shape
    core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
''',
             '''    by the compilation pass when fuse_norm_quant is enabled.
    """
    if (
        self.use_hcu_decode_o_fp8
        and core_attn_out.ndim == 3 and core_attn_out.shape == z.shape
        and (
            1 <= core_attn_out.shape[0] <= 256 if self.hcu_qwen27b_batch_sweep
            else core_attn_out.shape[0] in (8, 16, 32)
        )
        and core_attn_out.shape[1:] == (48, 128)
        and core_attn_out.is_cuda and core_attn_out.dtype == z.dtype == torch.bfloat16
        and core_attn_out.stride()[1:] == z.stride()[1:] == (128, 1)
        and self.norm.norm_before_gate and self.norm.group_size is None
        and self.norm.bias is None and self.norm.weight.is_contiguous()
        and self.norm.activation in ("silu", "swish", "sigmoid")
    ):
        from vllm_hcu.ops.qwen27b_fp8_fusions import project, supports_prequantized

        if supports_prequantized(self.out_proj):
            activation = torch.ops.vllm.qwen27b_output_gate_fp8(
                core_attn_out.flatten(-2), z.flatten(-2),
                self.norm.weight, self.norm.eps, self.norm.activation,
            )
            return project(self.out_proj, activation, core_attn_out.dtype)

    z_shape_og = z.shape
    core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
'''),
         )),
        ("QwenGatedDeltaNetAttention.forward_hip",
         "544f6149fefbede5f718a3e43678a4c3e8d6b161b97cb0613a53e0fef5cd8297", (
            ('''    self,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """ROCm forward using AITER Triton fused projection+attention when
''',
             '''    self,
    hidden_states: torch.Tensor,
    projected_qkvz: torch.Tensor | None = None,
) -> torch.Tensor:
    """ROCm forward using AITER Triton fused projection+attention when
'''),
            ('''    if GDN_AITER_TRITON_AVAILABLE:
        num_tokens = hidden_states.size(0)
        projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
        projected_states_ba, _ = self.in_proj_ba(hidden_states)
        projected_states_qkvz = projected_states_qkvz.view(num_tokens, -1)
''',
             '''    if GDN_AITER_TRITON_AVAILABLE:
        num_tokens = hidden_states.size(0)
        projected_states_qkvz = projected_qkvz
        if projected_states_qkvz is None:
            projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
        projected_states_ba, _ = self.in_proj_ba(hidden_states)
        projected_states_qkvz = projected_states_qkvz.view(num_tokens, -1)
'''),
            ('''        return self._output_projection(core_attn_out, z)
    else:
        return self.forward_cuda(hidden_states)
''',
             '''        return self._output_projection(core_attn_out, z)
    else:
        return self.forward_cuda(hidden_states, projected_qkvz=projected_qkvz)
'''),
         )),
        ("QwenGatedDeltaNetAttention.forward_cuda",
         "f4c137b122c420584076de365b3c6bf26fb11184eb17694926f3bf2a6ebef090", (
            ('''    self,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """
''',
             '''    self,
    hidden_states: torch.Tensor,
    projected_qkvz: torch.Tensor | None = None,
) -> torch.Tensor:
    """
'''),
            ('''    # Part 1: Input Projection
    # ============================================================
    mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)

''',
             '''    # Part 1: Input Projection
    # ============================================================
    mixed_qkvz = projected_qkvz
    if mixed_qkvz is None:
        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)

'''),
         )),
        ("QwenGatedDeltaNetAttention._forward_core",
         "a8fc3b534d380b72d2d02c5644633e6fee00aabbbcc382f111133efabf115ea2", (
            ('''    else:
        mixed_qkv_non_spec = None

    query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)
''',
             '''    else:
        mixed_qkv_non_spec = None

    if (
        os.environ.get("VLLM_HCU_QWEN27B_DECODE_GDN_VERIFY") == "1"
        and mixed_qkv_spec is not None
        and attn_metadata.num_prefills == 0
        and attn_metadata.num_decodes == 0
    ):
        from vllm_hcu.ops.qwen27b_gdn_verify import try_packed_update

        if try_packed_update(
            mixed_qkv_spec,
            a_spec,
            b_spec,
            self.A_log,
            self.dt_bias,
            core_attn_out[:num_actual_tokens],
            ssm_state,
            spec_query_start_loc[: attn_metadata.num_spec_decodes + 1],
            spec_state_indices_tensor,
            num_accepted_tokens,
        ):
            return

    query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)
'''),
         )),
    ),
    "vllm.model_executor.models.qwen3_5": (
        ("Qwen3_5DecoderLayer.__init__",
         "7448a8de22d35bf6a59108fc3f72190c334d8e60a6ff56135b30178d00dda1b3", (
            ('''def __init__(
    self,
    vllm_config: VllmConfig,
    layer_type: str,
    prefix: str = "",
) -> None:
    super(Qwen3NextDecoderLayer, self).__init__()

    config = vllm_config.model_config.hf_text_config
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config
    quant_config = vllm_config.quant_config
''',
             '''def __init__(
    self,
    vllm_config: VllmConfig,
    layer_type: str,
    prefix: str = "",
) -> None:
    import os

    super(Qwen3NextDecoderLayer, self).__init__()

    config = vllm_config.model_config.hf_text_config
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config
    quant_config = vllm_config.quant_config
'''),
            ('''        self.ffn_layer_scale = torch.nn.Parameter(
            torch.zeros(
                1,
                1,
                config.hidden_size,
            ),
        )
''',
             '''        self.ffn_layer_scale = torch.nn.Parameter(
            torch.zeros(
                1,
                1,
                config.hidden_size,
            ),
        )

    if (
        os.environ.get("VLLM_HCU_QWEN27B_FP8_FUSIONS") == "1"
        and config.model_type == "qwen3_5_text"
        and config.hidden_size == 5120 and config.intermediate_size == 17408
        and parallel_config.tensor_parallel_size == 1
        and vllm_config.lora_config is None
    ):
        from vllm.platforms import current_platform

        if current_platform.is_rocm():
            from vllm_hcu.ops import qwen27b_fp8_fusions

            self.hcu_qwen27b_fusions = qwen27b_fp8_fusions
'''),
         )),
    ),
    "vllm.model_executor.models.qwen3_next": (
        ("Qwen3NextAttention.__init__",
         "f6a011524cb750b11dc230b6a5ad0a9d4384a78c8492bc3562c758c094b30abb", (
            ('''    prefix: str = "",
) -> None:
    super().__init__()
    self.config = config
''',
             '''    prefix: str = "",
) -> None:
    import os
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

    super().__init__()
    self.config = config
'''),
            ('''        and (text_only or supports_mrope)
    )
''',
             '''        and (text_only or supports_mrope)
    )
    self.use_hcu_decode_qk_rope_gate = (
        os.environ.get("VLLM_HCU_QWEN27B_DECODE_QK_ROPE") == "1"
        and torch.version.hip is not None
        and (self.num_heads, self.num_kv_heads, self.head_dim) == (24, 4, 256)
        and self.attn_output_gate
        and self.dual_chunk_attention_config is None
        and type(self.rotary_emb) in (RotaryEmbedding, MRotaryEmbedding)
        and getattr(self.rotary_emb, "is_neox_style", False)
        and supports_dtype
        and (text_only or supports_mrope)
    )

    self.use_hcu_decode_o_fp8 = os.environ.get("VLLM_HCU_QWEN27B_DECODE_O_FP8") == "1"
    self.hcu_qwen27b_batch_sweep = (
        os.environ.get("VLLM_HCU_QWEN27B_BATCH_SWEEP") == "1"
    )
    if self.use_hcu_decode_o_fp8:
        import vllm_hcu.ops.qwen27b_o_proj_fp8  # register the custom op
'''),
         )),
        ("Qwen3NextAttention._project_qkv_gate",
         "838388a77790da63af5aa7976f7533e7d91d32b4c121419f930eed76d732fc6c", (
            ('''    gating is disabled.
    """
    if self.use_fused_qk_norm_rope_gate:
        q_gate, k, v = qkv.split(
            [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
''',
             '''    gating is disabled.
    """
    if self.use_fused_qk_norm_rope_gate or (
        self.use_hcu_decode_qk_rope_gate
        and qkv.ndim == 2
        and qkv.is_cuda
        and qkv.dtype in (torch.float16, torch.bfloat16)
        and qkv.stride(-1) == 1
        and self.rotary_emb.cos_sin_cache.device == positions.device == qkv.device
        and self.rotary_emb.cos_sin_cache.dtype == qkv.dtype
        and positions.shape[-1] == qkv.shape[0]
        and (
            1 <= qkv.shape[0] <= 256 if self.hcu_qwen27b_batch_sweep
            else qkv.shape[0] in (8, 16, 32)
        )
    ):
        q_gate, k, v = qkv.split(
            [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
'''),
         )),
        ("Qwen3NextAttention.forward",
         "6d35e0ea73d01a3f2d85882d102f60a95125a70f2b289771c357c302b949432a", (
            ('''    positions: torch.Tensor,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v, gate = self._project_qkv_gate(qkv, positions)
    attn_output = self.attn(q, k, v)
    if gate is not None:
        attn_output = attn_output * torch.sigmoid(gate)
''',
             '''    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    projected_qkv: torch.Tensor | None = None,
) -> torch.Tensor:
    qkv = projected_qkv
    if qkv is None:
        qkv, _ = self.qkv_proj(hidden_states)
    q, k, v, gate = self._project_qkv_gate(qkv, positions)
    attn_output = self.attn(q, k, v)
    if (
        self.use_hcu_decode_o_fp8
        and gate is not None and attn_output.shape == gate.shape
        and attn_output.ndim == 2 and (
            1 <= attn_output.shape[0] <= 256 if self.hcu_qwen27b_batch_sweep
            else attn_output.shape[0] in (8, 16, 32)
        )
        and attn_output.shape[1] == 6144 and attn_output.is_cuda
        and attn_output.dtype == gate.dtype == torch.bfloat16
        and attn_output.stride(1) == gate.stride(1) == 1
    ):
        from vllm_hcu.ops.qwen27b_fp8_fusions import project, supports_prequantized

        if supports_prequantized(self.o_proj):
            activation = torch.ops.vllm.qwen27b_output_gate_fp8(
                attn_output, gate, None, 0.0, "sigmoid",
            )
            return project(self.o_proj, activation, attn_output.dtype)

    if gate is not None:
        attn_output = attn_output * torch.sigmoid(gate)
'''),
         )),
        ("Qwen3NextDecoderLayer.forward",
         "a10df39e3b0ebd0f784bccc2857140418b89bfaca1fd0a7b7e219ae59e5d8a6e", (
            ('''    full_num_tokens = positions.shape[-1]

    if residual is None:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)
''',
             '''    full_num_tokens = positions.shape[-1]

    fusions = getattr(self, "hcu_qwen27b_fusions", None)
    projected_qkv = None
    if residual is None:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    elif fusions is not None:
        linear_attention = self.layer_type == "linear_attention"
        projection = (
            self.linear_attn.in_proj_qkvz if linear_attention
            else self.self_attn.qkv_proj
        )
        if fusions.supports_prequantized(projection):
            # GDN's separate BA projection consumes the BF16 norm.
            activation = fusions.rms_fp8(
                self.input_layernorm, hidden_states, residual,
                keep_norm=linear_attention,
            )
            projected_qkv = fusions.project(
                projection, activation, hidden_states.dtype,
            )
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)
'''),
            ('''
    if self.layer_type == "linear_attention":
        hidden_states = self.linear_attn(hidden_states=hidden_states)
    elif self.layer_type == "full_attention":
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
        )
    else:
        raise ValueError("Invalid layer_type")
''',
             '''
    if self.layer_type == "linear_attention":
        if projected_qkv is None:
            hidden_states = self.linear_attn(hidden_states=hidden_states)
        else:
            hidden_states = self.linear_attn(
                hidden_states=hidden_states, projected_qkvz=projected_qkv,
            )
    elif self.layer_type == "full_attention":
        if projected_qkv is None:
            hidden_states = self.self_attn(
                hidden_states=hidden_states, positions=positions,
            )
        else:
            hidden_states = self.self_attn(
                hidden_states=hidden_states, positions=positions,
                projected_qkv=projected_qkv,
            )
    else:
        raise ValueError("Invalid layer_type")
'''),
            ('''
    # Fully Connected
    hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
    if self.use_attn_reduce_scatter_for_moe:
        hidden_states = self.mlp(
''',
             '''
    # Fully Connected
    gate_up = None
    if fusions is not None and fusions.supports_prequantized(self.mlp.gate_up_proj):
        activation = fusions.rms_fp8(
            self.post_attention_layernorm, hidden_states, residual, keep_norm=False,
        )
        gate_up = fusions.project(
            self.mlp.gate_up_proj, activation, hidden_states.dtype,
        )
    else:
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
    if self.use_attn_reduce_scatter_for_moe:
        hidden_states = self.mlp(
'''),
            ('''            already_sequence_parallel=True,
        )
    else:
        hidden_states = self.mlp(hidden_states)
''',
             '''            already_sequence_parallel=True,
        )
    elif fusions is not None:
        hidden_states = fusions.mlp_forward(self.mlp, hidden_states, gate_up)
    else:
        hidden_states = self.mlp(hidden_states)
'''),
         )),
    ),
    "vllm.v1.sample.ops.topk_topp_triton": (
        ("apply_top_k_top_p_triton",
         "7f028d9c36921c7853f8596acc4d41651b08034b34536d7781315128297b8527", (
            ('''        The masked logits tensor. It may or may not be modified in-place.
    """
    assert logits.ndim == 2
    assert logits.dtype == torch.float32
''',
             '''        The masked logits tensor. It may or may not be modified in-place.
    """
    import os

    assert logits.ndim == 2
    assert logits.dtype == torch.float32
'''),
            ('''    else:
        block_size, block_size_trunc = 8192, 4096
        # Each program serially sweeps the vocab row in BLOCK_SIZE tiles, so
        # per-tile latency bounds kernel latency, and Triton's default of 4
''',
             '''    else:
        block_size, block_size_trunc = 8192, 4096
        if (
            os.environ.get("VLLM_HCU_QWEN27B_DECODE_SAMPLER_TILE") == "1"
            and logits.is_cuda
            and batch_size in (8, 32) and vocab_size == 248320
            and topk_enabled and topp_enabled
        ):
            block_size = 16384
        # Each program serially sweeps the vocab row in BLOCK_SIZE tiles, so
        # per-tile latency bounds kernel latency, and Triton's default of 4
'''),
         )),
    ),
    "vllm.v1.worker.gpu.spec_decode.mtp.speculator": (
        ("MTPSpeculator.load_draft_model",
         "98fdac34b9f86e057f98f367c78f6b270c950c80a20c2d62a101588a8369915d", (
            ('''    target_attn_layer_names: set[str],
) -> nn.Module:
    draft_model = load_eagle_model(target_model, self.vllm_config)
    spec_config = self.vllm_config.speculative_config
    draft_hf_config = (
''',
             '''    target_attn_layer_names: set[str],
) -> nn.Module:
    import os
    import torch
    from vllm import envs
    from vllm.logger import init_logger
    logger = init_logger(__name__)

    draft_model = load_eagle_model(target_model, self.vllm_config)

    use_fp8_head = os.environ.get("VLLM_HCU_QWEN27B_DECODE_FP8_DRAFT_HEAD") == "1"
    pad_b1_head = os.environ.get("VLLM_HCU_QWEN27B_B1_PAD_DRAFT_HEAD") == "1"
    self._qwen27b_b1_pad_draft_head = False
    self._qwen27b_fp8_draft_head = None
    if (
        (use_fp8_head or pad_b1_head)
        and torch.version.hip is not None
        and self.draft_logits is None
        and not self.use_local_argmax_reduction
        and not envs.VLLM_BATCH_INVARIANT
        and self.vllm_config.lora_config is None
    ):
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )
        from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MTP

        head = getattr(draft_model, "lm_head", None)
        processor = getattr(draft_model, "logits_processor", None)
        weight = getattr(head, "weight", None)
        if (
            type(draft_model) is Qwen3_5MTP
            and weight is not None
            and weight.shape == (248320, 5120)
            and weight.dtype == torch.bfloat16
            and weight.is_cuda
            and weight.is_contiguous()
            and head.tp_size == 1
            and head.shard_indices.num_org_vocab_padding == 0
            and type(head.quant_method)
            in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
            and type(processor) is LogitsProcessor
            and not processor.logits_as_input
            and processor.org_vocab_size == processor.vocab_size == weight.shape[0]
            and processor.head_dtype in (None, torch.bfloat16)
            and processor.soft_cap is None
            and processor.scale == 1.0
            and getattr(draft_model, "draft_id_to_target_id", None) is None
            and torch.cuda.get_device_properties(weight.device)
            .gcnArchName.startswith("gfx938")
        ):
            self._qwen27b_b1_pad_draft_head = pad_b1_head
            if use_fp8_head:
                from vllm_hcu.ops.qwen27b_draft_head import prepare_weight

                self._qwen27b_fp8_draft_head = prepare_weight(weight)
                logger.info(
                    "Prepared Qwen 27B FP8 draft vocabulary with BF16 "
                    "top-16 reranking"
                )
            if self._qwen27b_b1_pad_draft_head:
                logger.info("Enabled BF16 draft vocabulary padding for Qwen 27B B1")

    spec_config = self.vllm_config.speculative_config
    draft_hf_config = (
'''),
         )),
    ),
    "vllm.v1.worker.gpu.spec_decode.speculator": (
        ("DraftModelSpeculator._greedy_sample_draft",
         "2958643f5646039a91d31419534502934e4247ec5ebe8dfa9aa7e96472eb7858", (
            ('''def _greedy_sample_draft(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if self.use_local_argmax_reduction:
        return self.model.get_top_tokens(hidden_states)
''',
             '''def _greedy_sample_draft(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if (
        getattr(self, "_qwen27b_b1_pad_draft_head", False)
        and hidden_states.shape == (1, 5120)
        and hidden_states.dtype == torch.bfloat16
    ):
        # Four rows select a faster BF16 GEMM on HCU. Only row zero is sampled.
        padded = hidden_states.expand(4, -1).contiguous()
        logits = self.model.compute_logits(padded)
        return logits[:1].argmax(dim=-1)
    prepared_head = getattr(self, "_qwen27b_fp8_draft_head", None)
    if (
        prepared_head is not None
        and hidden_states.shape == (8, 5120)
        and hidden_states.dtype == torch.bfloat16
    ):
        from vllm_hcu.ops.qwen27b_draft_head import top_tokens

        return top_tokens(hidden_states, self.model.lm_head.weight, *prepared_head)
    if self.use_local_argmax_reduction:
        return self.model.get_top_tokens(hidden_states)
'''),
         )),
    ),
    "vllm.v1.worker.gpu_worker": (
        ("Worker.finish_weight_update",
         "5784f6734b4877e6dbaf35a1a272e681957094aba1a6aed2ff3d11d4ae2080bf", (
            ('''        self._weight_update_active = False

    # Weight transfer bypasses GPUModelRunner.reload_weights().
    if not self._weight_update_is_draft:
        self.model_runner.reset_lora_state()
''',
             '''        self._weight_update_active = False

        # Weight transfer bypasses GPUModelRunner.reload_weights().
        if not self._weight_update_is_draft:
            self.model_runner.reset_lora_state()
        on_weights_updated = getattr(self.model_runner, "on_weights_updated", None)
        if on_weights_updated is not None:
            on_weights_updated()
'''),
         )),
    ),
    "vllm.model_executor.layers.mamba.ops.causal_conv1d": (
        ("causal_conv1d_fn",
         "718ef047cdc3f7acf87553b77d6509479e9afb5e4aeeab653cf06a69fd0dcd6d", (
            ('''    out: same shape as `x`
    """
    if isinstance(activation, bool) and activation:
        activation = "silu"
''',
             '''    out: same shape as `x`
    """
    import os

    if isinstance(activation, bool) and activation:
        activation = "silu"
'''),
            ('''        token_chunk_offset_ptr = token_chunk_offset_ptr.to(x.device)

    _causal_conv1d_fwd_kernel[grid](
        # Pointers to matrices
''',
             '''        token_chunk_offset_ptr = token_chunk_offset_ptr.to(x.device)

    wide_gdn_prefill = (
        os.environ.get("VLLM_HCU_QWEN27B_PREFILL_CONV_TILE") == "1"
        and x.is_cuda and x.dtype == torch.bfloat16 and is_channel_last
        and dim == 10240 and width == 4 and cu_seqlen >= 4096
        and block_idx_last_scheduled_token is None and activation in ("silu", "swish")
    )
    _causal_conv1d_fwd_kernel[grid](
        # Pointers to matrices
'''),
            ('''        # launch_cooperative_grid=True
        BLOCK_M=BLOCK_M,
        BLOCK_N=256,
        num_stages=2,
        launch_pdl=current_platform.is_arch_support_pdl(),
''',
             '''        # launch_cooperative_grid=True
        BLOCK_M=BLOCK_M,
        BLOCK_N=512 if wide_gdn_prefill else 256,
        num_stages=2,
        launch_pdl=current_platform.is_arch_support_pdl(),
'''),
         )),
    ),
    "flash_attn.flash_attn_interface": (
        ("flash_attn_varlen_func",
         "8a105b0453f08a3148f0de039068c1c7280ea66bfb26f6e8c7b50a9dd7f91d12", (
            ('''                kv_dtype = q.dtype
        q=q.to(kv_dtype)
        total_k = 0
        if not torch.cuda.is_current_stream_capturing():
            total_k = seqused_k.sum()
        if total_k < 256*1024 : #total_k不设置最小值，Qwen2.5 7B 会出现core dump，是崩溃在框架侧，而不是fa中，原因不明
            total_k = 256*1024\x20
        kt = torch.zeros([total_k,nheads_kv,head_dim_qk],device = q.device,dtype=kv_dtype)
        vt = (torch.zeros_like(kt) if head_dim_qk == head_dim_v else
''',
             '''                kv_dtype = q.dtype
        q=q.to(kv_dtype)
        capturing = torch.cuda.is_current_stream_capturing()
        if (
            os.environ.get("VLLM_HCU_QWEN27B_FA_STAGING") == "1"
            and not capturing
            and q.dtype == torch.float8_e4m3fn and k.dtype == q.dtype and v.dtype == q.dtype
            and head_dim_qk == head_dim_v == 256 and block_size == 64
            and nheads_q == 24 and nheads_kv == 4 and layout == "bhsd" and bs > 0
            and max_seqlen_q >= 16 and max_seqlen_k > 0
            and is_gfx938 and causal and dropout_p == 0.0 and not torch.is_grad_enabled()
            and real_window_size == (-1, -1) and alibi_slopes is None and softcap == 0.0
            and not return_attn_probs and not return_softmax_lse
            and bs * ((max_seqlen_k + block_size - 1) // block_size) * block_size <= 256 * 1024
        ):
            # The eager max bounds each request; graph replay can change lengths.
            # Page rounding also covers vector tail reads.
            total_k = max(16384, bs * ((max_seqlen_k + block_size - 1) // block_size) * block_size)
        else:
            total_k = 0
            if not capturing:
                total_k = seqused_k.sum()
            if total_k < 256*1024 : #total_k不设置最小值，Qwen2.5 7B 会出现core dump，是崩溃在框架侧，而不是fa中，原因不明
                total_k = 256*1024
        kt = torch.zeros([total_k,nheads_kv,head_dim_qk],device = q.device,dtype=kv_dtype)
        vt = (torch.zeros_like(kt) if head_dim_qk == head_dim_v else
'''),
         )),
    ),
}
