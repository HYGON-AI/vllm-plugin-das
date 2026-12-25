# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plugin-owned FP8 QSA compatibility for the container's vLLM 0.33.

The FP8 math, prepare and scoring kernels retain the existing 0.35 source.
The 0.33 cache owners, cache specifications and engine remain in use.
Only in-memory Qwen4 class/function bindings are replaced by install().
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import ClassVar, cast
import torch
from torch import nn
from transformers import Qwen4ExpTextConfig
from vllm import _custom_ops as ops
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import set_default_quant_scales
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.qwen3_vl import mrope_positions_factor
from vllm.platforms import current_platform
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides, kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadata, AttentionMetadataBuilder, AttentionImplBase, AttentionType
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.models.qwen4_exp.amd import model, qsa as native
from vllm.models.qwen4_exp.common.qsa_cache import QSAForwardMetadata
from .compat033_qsa_indexer import QSAIndexer
from . import low_latency_qsa_predecoded as predecoded

_QSA_CACHE_DTYPES = ("auto", "bfloat16", "fp8", "fp8_e4m3")
_OCTAVE_CACHE_DTYPES = native._OCTAVE_CACHE_DTYPES

def qsa_kv_cache_dtype(cache_config, prefix):
    return cache_config.cache_dtype

@dataclass
class Qwen4ExpQSAMetadata(AttentionMetadata):
    num_actual_tokens: int
    max_query_len: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor

class Qwen4ExpQSAMetadataBuilder(AttentionMetadataBuilder[Qwen4ExpQSAMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_update_block_table = True
    supports_draft_decode_metadata_update = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen4ExpQSAMetadata:
        """Keep cache addresses shared with the current runner batch."""
        return Qwen4ExpQSAMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            max_query_len=common_attn_metadata.max_query_len,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
        )

    def update_block_table(
        self,
        metadata: Qwen4ExpQSAMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> Qwen4ExpQSAMetadata:
        """Reuse batch bounds while replacing cache-group-specific addresses."""
        return replace(metadata, block_table=blk_table, slot_mapping=slot_mapping)

    def update_draft_decode_metadata(self, metadata: Qwen4ExpQSAMetadata) -> None:
        """Decode batch bounds stay fixed and addresses reference runner buffers."""
        pass

class Qwen4ExpQSABackend(native.Qwen4ExpQSAFlashAttentionBackend):
    supported_kv_cache_dtypes = list(_QSA_CACHE_DTYPES)
    forward_includes_kv_cache_update = False

    @staticmethod
    def get_builder_cls():
        return Qwen4ExpQSAMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return Qwen4ExpQSAImpl


class Qwen4ExpQSAImpl(AttentionImplBase):
    def __init__(self, num_heads, head_size, scale, num_kv_heads, kv_cache_dtype):
        if self.dcp_world_size != 1:
            raise NotImplementedError("Qwen4 QSA does not support DCP")
        if kv_cache_dtype not in _QSA_CACHE_DTYPES:
            raise NotImplementedError("0.33 plugin QSA supports BF16/FP8 main KV")
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.octave_fmt = None

    def do_kv_cache_update(self, layer: torch.nn.Module, key: torch.Tensor, value: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor, *, positions: torch.Tensor | None=None) -> None:
        """Store BF16 K/V directly or use the existing Octave cache writer."""
        key_cache, value_cache = predecoded.native_cache(kv_cache).transpose(1, 2).split(self.head_size, dim=-1)
        ops.reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping, self.kv_cache_dtype, layer._k_scale, layer._v_scale)
        return

    def forward(self, layer: torch.nn.Module, query: torch.Tensor, kv_cache: torch.Tensor, attn_metadata: Qwen4ExpQSAMetadata, output: torch.Tensor, *, token_to_req: torch.Tensor) -> torch.Tensor:
        """Run sparse attention over the owner's indexer-selected K/V rows."""
        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output
        topk_buffer = getattr(layer, 'topk_indices_buffer', None)
        if topk_buffer is None:
            raise RuntimeError('QSA owner did not provide its top-k buffer')
        logical_indices = topk_buffer[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        key_cache, value_cache = predecoded.native_cache(kv_cache).transpose(1, 2).split(self.head_size, dim=-1)
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        if self.kv_cache_dtype in ('fp8', 'fp8_e4m3'):
            assert key_cache.dtype == torch.uint8, "fp8 KV cache must be uint8 storage; a config mismatch would silently double the view's shape"
            fp8_dtype = current_platform.fp8_dtype()
            key_cache = key_cache.view(fp8_dtype)
            value_cache = value_cache.view(fp8_dtype)
        if query.dtype != torch.bfloat16:
            raise NotImplementedError('Qwen4Exp QSA requires BF16 queries')
        if key_cache.dtype != torch.bfloat16 and (layer._k_scale_float != 1.0 or layer._v_scale_float != 1.0):
            raise NotImplementedError("Qwen4Exp QSA with an FP8 KV cache requires unit scales on this platform path (the NVIDIA port's host-side dequant fold is not yet ported here). Use bf16 KV caches or unit scales.")
        mirrors = predecoded.decoded_views(kv_cache)
        if mirrors is not None:
            key_cache, value_cache = mirrors
        from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention
        qsa_sparse_paged_attention(query[:num_tokens], key_cache, value_cache, logical_indices, attn_metadata.block_table, token_to_req, output[:num_tokens])
        return output


class Qwen4ExpQSAAttention(native.Qwen4ExpQSAAttention):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        if model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")
        cache_dtype = qsa_kv_cache_dtype(cache_config, prefix)
        if cache_dtype not in _QSA_CACHE_DTYPES:
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16, FP8-e4m3, or Octave main KV cache"
            )
        if getattr(quant_config, "kv_cache_scheme", None) is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support KV quantization")
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA does not support context parallelism"
            )
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        # Qwen4Exp full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=model.without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            mrope_positions_factor=mrope_positions_factor(vllm_config),
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        mm_config = model_config.multimodal_config
        text_only = mm_config is None or mm_config.language_model_only
        self.use_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and current_platform.is_cuda()
            and text_only
        )

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = cache_dtype
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        if (
            self.kv_cache_dtype not in _QSA_CACHE_DTYPES
            and self.kv_cache_torch_dtype != torch.bfloat16
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16, FP8-e4m3, or Octave main KV cache"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        self.attn_backend = Qwen4ExpQSABackend
        self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            self.kv_cache_dtype,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        # The fused prepare writes bf16 or platform-fp8 K/V; an Octave cache
        # is packed by do_kv_cache_update instead.
        self.use_fused_qsa_prepare = (
            self.attn_output_gate
            and self.indexer.use_fused_pre_indexer
            and self.head_dim & (self.head_dim - 1) == 0
            and self.kv_cache_dtype not in _OCTAVE_CACHE_DTYPES
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.register_buffer(
            "topk_indices_buffer",
            torch.empty(
                max_tokens,
                self.indexer.output_width,
                dtype=torch.int32,
            ),
            persistent=False,
        )

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def get_kv_cache_spec(self, vllm_config):
        return predecoded.cache_spec(self, super().get_kv_cache_spec(vllm_config))

    def process_weights_after_loading(self, act_dtype: torch.dtype | None = None) -> None:
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()

    def _run_qsa(self, hidden_states: torch.Tensor, positions: torch.Tensor, query: torch.Tensor | None, key: torch.Tensor | None, value: torch.Tensor | None, output: torch.Tensor, qkv: torch.Tensor | None=None, gate: torch.Tensor | None=None) -> None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            if gate is not None:
                gate.zero_()
            return
        main_metadata = cast(Qwen4ExpQSAMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError('QSA main K/V cache is not bound')
        num_tokens = main_metadata.num_actual_tokens
        side_metadata = cast(QSAForwardMetadata, metadata[self.indexer.raw_key_cache.prefix])
        if side_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError('QSA main and side metadata token counts disagree')
        selected, main_outputs = self.indexer(hidden_states, positions, self.topk_indices_buffer[:num_tokens], attn=self, qkv=qkv, slot_mapping=main_metadata.slot_mapping, gate_out=gate)
        if selected.shape != (num_tokens, self.indexer.output_width):
            raise RuntimeError('QSA indexer returned an invalid selection shape')
        impl = cast(Qwen4ExpQSAImpl, self.impl)
        if main_outputs is None:
            assert key is not None and value is not None
            if impl.octave_fmt is not None:
                flat = positions[0] if positions.dim() == 2 else positions
                impl._octave_positions = flat.to(torch.int32)
            impl.do_kv_cache_update(self, key, value, self.kv_cache, main_metadata.slot_mapping)
        else:
            query, _ = main_outputs
            assert gate is not None
            gate[num_tokens:].zero_()
        assert query is not None
        predecoded.publish(self.kv_cache, main_metadata.slot_mapping[:num_tokens])
        impl.forward(self, query, self.kv_cache, main_metadata, output, token_to_req=side_metadata.token_to_req)


def install():
    from packaging.version import Version
    import vllm
    if Version(vllm.__version__).release[:2] != (0, 33):
        return
    from .compat033_qsa_metadata import install as install_metadata_update
    install_metadata_update()
    if getattr(native, "_hcu_fp8_compat033", False):
        return
    from vllm.models.qwen4_exp.amd.ops import qsa as native_kernels
    from . import compat033_qsa_kernels as kernels
    for name, value in vars(kernels).items():
        if not name.startswith("__"):
            setattr(native_kernels, name, value)
    native.Qwen4ExpQSAImpl = Qwen4ExpQSAImpl
    native.Qwen4ExpQSAAttention = Qwen4ExpQSAAttention
    model.Qwen4ExpQSAAttention = Qwen4ExpQSAAttention
    native._hcu_fp8_compat033 = True
