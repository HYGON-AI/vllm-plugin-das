# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable, Iterator
from copy import copy, deepcopy
from itertools import chain
from typing import Any, ClassVar

import torch
from compressed_tensors.quantization import QuantizationArgs
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.platforms import current_platform
from .runtime import is_hcu_platform, validate_flash_platform
from vllm.transformers_utils.configs.hy_v4 import HYV4Config
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm.models.hy_v4.nvidia.model import HYV4DecoderLayer
from vllm.models.hy_v4.nvidia.moe import HYV4FeedForward
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from .attention import HYV4FlashAttention
from .configs import SPARSE_ATTENTION
from .swa import FlashSparseBackend


def _slice_sink_for_tp(weight, *, num_heads, tp_size, tp_rank):
    if (type(tp_size) is not int or tp_size < 1 or not 0 <= tp_rank < tp_size
            or num_heads % tp_size or weight.ndim < 1 or weight.shape[0] != num_heads):
        raise ValueError("Invalid DFly sink tensor/TP layout")
    local_heads = num_heads // tp_size
    return weight.narrow(0, tp_rank * local_heads, local_heads).contiguous()


def _sink_weight_for_loader(param, weight, *, num_heads, tp_size, tp_rank):
    local_weight = _slice_sink_for_tp(
        weight, num_heads=num_heads, tp_size=tp_size, tp_rank=tp_rank,
    )
    # Modern Core owns global-to-local sharding and padded-head initialization.
    # Older raw-copy loaders still require the validated TP-local checkpoint view.
    global_loader = getattr(weight_utils, "load_attention_sink", None)
    if (global_loader is not None
            and getattr(param, "weight_loader", None) is global_loader):
        return weight
    return local_weight


from .dfly_rotary import HYV4DFlyRotaryEmbedding

class HYV4DFlyQuantizationConfig(CompressedTensorsConfig):
    """Match draft linears against their checkpoint paths, without rewriting regexes."""

    model_prefix: str

    @classmethod
    def for_model(
        cls, source: CompressedTensorsConfig, model_prefix: str
    ) -> "HYV4DFlyQuantizationConfig":
        if source.config is None:
            raise ValueError("DFly requires serialized compressed-tensors metadata")
        config = cls.from_config(deepcopy(source.config))
        assert isinstance(config, cls)
        config.model_prefix = f"{model_prefix}."
        config.packed_modules_mapping = source.packed_modules_mapping.copy()
        return config

    def get_scheme_dict(self, layer: nn.Module, layer_name: str | None = None):
        if layer_name is not None and layer_name.startswith(self.model_prefix):
            local_name = layer_name.removeprefix(self.model_prefix)
            local_name = local_name.removeprefix("layers.")
            layer_name = f"model.dfly_layers.{local_name}"
        scheme = super().get_scheme_dict(layer, layer_name)
        if scheme is not None:
            weights = scheme["weights"]
            if not isinstance(weights, QuantizationArgs) or weights.num_bits != 8:
                raise ValueError("HYV4 DFly draft layers require BF16 or supported W8A8 FP8/INT8")
        return scheme


# DFly2.1 fusion and logit correction adapted from vLLM #77374 (a8a0566).
class HYV4DFlyFusion(nn.Module):
    def __init__(
        self,
        config: HYV4Config,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        d = config.hidden_size
        self.mode = getattr(config, "mtp_fusion", "slot0")
        self.enorm = RMSNorm(d, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(d, eps=config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * d, d, bias=False, prefix=f"{prefix}.eh_proj", quant_config=quant_config
        )
        self.gate = nn.Parameter(torch.empty(d), requires_grad=False)
        self.gate1: nn.Parameter | None = (
            nn.Parameter(torch.empty(d), requires_grad=False)
            if self.mode == "fuse012"
            else None
        )
        self.gate2: nn.Parameter | None = (
            nn.Parameter(torch.empty(d), requires_grad=False)
            if self.mode == "fuse012"
            else None
        )

    def forward(
        self, blocks: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        if blocks.ndim == 2:
            fused, _ = self.eh_proj(
                torch.cat((self.enorm(blocks), self.hnorm(target_hidden)), -1)
            )
            return blocks + self.gate * fused
        anchors = blocks[:, 0]
        fused, _ = self.eh_proj(
            torch.cat((self.enorm(anchors), self.hnorm(target_hidden)), -1)
        )
        blocks[:, 0] = anchors + self.gate * fused
        if self.gate1 is not None and blocks.shape[1] > 1:
            blocks[:, 1] = blocks[:, 1] + self.gate1 * fused
        if self.gate2 is not None and blocks.shape[1] > 2:
            blocks[:, 2] = blocks[:, 2] + self.gate2 * fused
        return blocks


class HYV4DFlyHiddenCorrection(nn.Module):
    def __init__(
        self,
        config: HYV4Config,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        d = config.hidden_size
        intermediate = config.hidden_correction_intermediate_size
        self.hidden_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.embed_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * d,
            [intermediate, intermediate],
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
            quant_config=quant_config,
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate,
            d,
            bias=False,
            prefix=f"{prefix}.down_proj",
            quant_config=quant_config,
        )

    def forward(
        self, hidden: torch.Tensor, previous_embed: torch.Tensor
    ) -> torch.Tensor:
        combined = torch.cat(
            (self.hidden_norm(hidden), self.embed_norm(previous_embed)), -1
        )
        gate_up, _ = self.gate_up_proj(combined)
        delta, _ = self.down_proj(self.act(gate_up))
        return hidden + delta


class HYV4DFlyLogitCorrection(nn.Module):
    """Low-rank logit correction:
    `logits + out_proj(slot_scale[s] * down_proj(swiglu(norm(h) :: norm(E(prev)))))`.
    """

    def __init__(
        self,
        config: HYV4Config,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        d = config.hidden_size
        intermediate = config.logit_correction_intermediate_size or d
        rank = config.logit_correction_rank
        num_slots = config.logit_correction_num_slots
        self.rank = rank
        self.hidden_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.embed_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * d,
            [intermediate, intermediate],
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
            quant_config=quant_config,
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate,
            rank,
            bias=False,
            prefix=f"{prefix}.down_proj",
            quant_config=quant_config,
        )
        self.out_proj = ColumnParallelLinear(
            rank,
            config.vocab_size,
            bias=False,
            gather_output=True,
            prefix=f"{prefix}.out_proj",
            quant_config=quant_config,
        )
        self.slot_scale: nn.Parameter | None = (
            nn.Parameter(torch.ones(num_slots), requires_grad=False)
            if num_slots is not None
            else None
        )

    def forward(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        previous_embed: torch.Tensor,
        slot: int | None = None,
        *,
        inplace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat(
            (
                self.hidden_norm(hidden),
                self.embed_norm(previous_embed.to(hidden.dtype)),
            ),
            -1,
        )
        gate_up, _ = self.gate_up_proj(combined)
        low, _ = self.down_proj(self.act(gate_up))
        if self.slot_scale is not None:
            if slot is None:
                raise ValueError("LogitCorrection with slot_scale requires slot")
            low = low * self.slot_scale[slot].to(low.dtype)
        delta, _ = self.out_proj(low)
        delta = delta.to(logits.dtype)
        corrected = (
            logits.add_(delta) if inplace and logits.is_contiguous() else logits + delta
        )
        return corrected, low


class HYV4DFlyConfidenceHead(nn.Module):
    """Per-position acceptance predictor: one logit per draft slot."""

    def __init__(self, input_size: int):
        super().__init__()
        self.proj = nn.Linear(input_size, 1)

    def forward(
        self, hidden: torch.Tensor, lc_low: torch.Tensor | None = None
    ) -> torch.Tensor:
        if lc_low is not None:
            hidden = torch.cat((hidden, lc_low.to(hidden.dtype)), dim=-1)
        return self.proj(hidden.to(self.proj.weight.dtype)).squeeze(-1).float()


class HYV4DFlyFeedForward(HYV4FeedForward):
    """Keep the module identity while waiting for the streamed FFN width."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ):
        nn.Module.__init__(self)
        self._kwargs: dict[str, Any] = dict(
            hidden_size=hidden_size,
            hidden_act=hidden_act,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=prefix,
        )
        self.register_buffer("_placement", torch.empty(0), persistent=False)

    def materialize(self, intermediate_size: int) -> None:
        with (
            torch.device(self._placement.device),
            set_default_torch_dtype(self._placement.dtype),
        ):
            mlp = HYV4FeedForward(intermediate_size=intermediate_size, **self._kwargs)
        self.gate_up_proj = mlp.gate_up_proj
        self.down_proj = mlp.down_proj
        self.act_fn = mlp.act_fn


class HYV4DFlyAttention(HYV4FlashAttention):
    """Own projections/MLA construction; inherit the active attention forward.

    No unused compressed indexer is constructed, and no target config is edited.
    """
    def __init__(self, vllm_config, config, layer_idx, topk_indices_buffer, prefix):
        nn.Module.__init__(self)
        self.is_window_layer = False
        if config.enable_ihc or config.layer_types[layer_idx] != SPARSE_ATTENTION:
            raise ValueError("DFly requires a non-iHC sparse draft layer")
        self.config = deepcopy(config)
        self.config.rope_parameters = config.rope_for_layer(layer_idx)
        self.hidden_size = config.hidden_size
        self.layer_idx = self.layer_id = layer_idx
        self.prefix = prefix
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.max_position_embeddings = vllm_config.model_config.max_model_len
        self.num_heads = (
            config.swa_num_attention_heads
            if self.is_window_layer
            else config.num_attention_heads
        )
        self.num_local_heads = self.num_heads // get_tensor_model_parallel_world_size()
        self.qk_nope_head_dim = (
            config.swa_qk_nope_head_dim
            if self.is_window_layer
            else config.qk_nope_head_dim
        )
        self.qk_rope_head_dim = (
            config.swa_qk_rope_head_dim
            if self.is_window_layer
            else config.qk_rope_head_dim
        )
        self.v_head_dim = (
            config.swa_v_head_dim if self.is_window_layer else config.v_head_dim
        )
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        self.is_sparse = True
        self.create_indexer = False
        self.skip_topk = self.external_topk = True
        self.topk_snapshot = None
        self.gated_mla = config.gated_mla
        self.learnable_sink = config.learnable_sink
        self.use_hpc_gated_mla = False
        validate_flash_platform()
        if self.kv_lora_rank != 512 or self.qk_rope_head_dim != 64:
            raise ValueError("Flash sparse MLA requires latent512 + rotary64 KV")
        if (
            not config.learnable_sink
            or not config.gated_mla
            or config.gating_type != "elementwise"
        ):
            raise ValueError("Flash requires learnable sinks and elementwise gated MLA")
        if any(
            getattr(config, name, None) is not None
            for name in ("gate_lora_rank", "o_lora_rank")
        ):
            raise ValueError("Flash requires direct gate/output projections")
        if (
            getattr(config, "gate_groups", 1) != 1
            or getattr(config, "o_groups", 1) != 1
            or getattr(config, "full_nope", False)
            or not getattr(config, "qk_norm", True)
        ):
            raise ValueError("Flash requires normalized ungrouped RoPE MLA")
        quant = vllm_config.quant_config
        self.fused_qkv_a_proj = None
        self.q_a_proj = ReplicatedLinear(
            config.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_a_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.linear_gate = ColumnParallelLinear(
            config.hidden_size,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.linear_gate",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=self.max_position_embeddings,
            rope_parameters=self.config.rope_parameters,
            is_neox_style=False,
        )
        self.indexer_rope_emb = self.rotary_emb
        self.indexer = None  # Draft consumes target logical top-k; no index weights.
        self.learnable_sink_param = make_attention_sink(
            self.num_local_heads, torch.float32
        )
        self._force_sparse_mqa()
        self.mla_attn = MLAAttention(
            num_heads=self.num_local_heads,
            scale=self.scaling,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            cache_config=vllm_config.cache_config,
            quant_config=quant,
            prefix=f"{prefix}.attn",
            kv_b_proj=self.kv_b_proj,
            use_sparse=True,
            indexer=self.indexer,
            topk_indices_buffer=topk_indices_buffer,
            attn_backend=FlashSparseBackend,
            sliding_window=config.sliding_window if self.is_window_layer else None,
            sinks=self.learnable_sink_param,
        )
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps)
            if config.attn_post_proj_norm
            else None
        )
        self._bind_attention_compile_boundary(vllm_config)


class HYV4DFlyDecoderLayer(HYV4DecoderLayer):
    """Initialize the exact Core033 decoder fields and inherit its real forward.

    Core033 has no attention_cls/feed_forward_cls constructor hooks.
    """
    attention_cls = HYV4DFlyAttention

    def __init__(self, config, vllm_config, cache_config=None, quant_config=None,
                 prefix="", topk_indices_buffer=None):
        nn.Module.__init__(self)
        if config.enable_ihc or config.mlp_layer_types[int(prefix.rsplit(".", 1)[1])] != "dense":
            raise ValueError("DFly requires dense non-iHC decoder layers")
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.enable_ihc = False
        local_config = copy(vllm_config)
        local_config.quant_config = quant_config
        self.self_attn = self.attention_cls(local_config, config, self.layer_idx,
                                          topk_indices_buffer, f"{prefix}.self_attn")
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = HYV4DFlyFeedForward(config.hidden_size, config.intermediate_size,
                                     config.hidden_act, quant_config, prefix=f"{prefix}.mlp")
        self.block_type = "feedforward"
        from .flash_ihc_backend import make_flash_hc_layer

        self.hc_attn_layer = make_flash_hc_layer(config, self.layer_idx, prefix=f"{prefix}.hc_attn_layer")
        self.hc_mlp_layer = make_flash_hc_layer(config, self.layer_idx, prefix=f"{prefix}.hc_mlp_layer")


# The pinned Core HYV4 backbone is not compile-decorated. Own this
# token-axis contract here so PIECEWISE is real compilation, not a
# graph-mode flag on an eager model. M-RoPE keeps its channel axis fixed.
@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "inputs_embeds": 0,
    },
)
class HYV4DFlyModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        spec = vllm_config.speculative_config
        assert spec is not None
        config = deepcopy(spec.draft_model_config.hf_config)
        if config.model_type != "hy_v4_dfly":
            raise ValueError("Expected a derived hy_v4_dfly configuration")
        self.config = config
        self._vllm_config = vllm_config
        self.ffn_width: int | None = None
        self.declared_ffn_width = getattr(config, "dfly_intermediate_size", None)
        self.declared_post_proj_norm = config.attn_post_proj_norm
        dummy = vllm_config.load_config.load_format == "dummy"
        config.attn_post_proj_norm = (
            config.attn_post_proj_norm is True
            if dummy
            else config.attn_post_proj_norm is not False
        )
        quant_config = vllm_config.quant_config
        if isinstance(quant_config, CompressedTensorsConfig):
            quant_cls = HYV4DFlyQuantizationConfig
            if getattr(config, "dfly_target_model_type", None) == "hy_v4":
                from ..hy4_dfly import HYV4StandardDFlyQuantizationConfig
                quant_cls = HYV4StandardDFlyQuantizationConfig
            quant_config = quant_cls.for_model(quant_config, prefix)
        elif isinstance(quant_config, Fp8Config):
            quant_config = deepcopy(quant_config)
            quant_config.apply_vllm_mapper(
                WeightsMapper(
                    orig_to_new_prefix={
                        "model.dfly_layers.mtp_fusion.": f"{prefix}.mtp_fusion.",
                        "model.dfly_layers.hidden_correction.": (
                            f"{prefix}.hidden_correction."
                        ),
                        "model.dfly_layers.logit_correction.": f"{prefix}.logit_correction.",
                        "model.dfly_layers.": f"{prefix}.layers.",
                    }
                )
            )
        self.quant_config = quant_config
        self.sample_from_anchor = getattr(config, "sample_from_anchor", False)
        self.query_width = spec.num_speculative_tokens + int(not self.sample_from_anchor)
        config.index_topk = round_up(
            config.target_index_topk
            + (config.context_local_window or 0)
            + self.query_width,
            128,
        )
        config.dfly_external_topk = True
        self.embed_tokens: VocabParallelEmbedding | None = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        max_rows = vllm_config.scheduler_config.max_num_batched_tokens
        self.register_buffer(
            "topk_indices",
            torch.full(
                (config.num_hidden_layers, max_rows, config.index_topk),
                -1,
                dtype=torch.int32,
            ),
            persistent=False,
        )
        decoder_cls = HYV4DFlyDecoderLayer
        if getattr(config, "dfly_target_model_type", None) == "hy_v4":
            from ..hy4_dfly import HYV4StandardDFlyDecoderLayer
            decoder_cls = HYV4StandardDFlyDecoderLayer
        self.layers = nn.ModuleList(
            [
                decoder_cls(
                    config,
                    vllm_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{i}",
                    topk_indices_buffer=self.topk_indices[i],
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        for layer in self.layers:
            attn = layer.self_attn
            if (
                attn.learnable_sink
                and not attn.mla_attn.get_attn_backend().supports_sink()
            ):
                raise ValueError("DFly requires a backend that applies learnable sinks")
            if getattr(config, "dfly_target_model_type", None) != "hy_v4":
                attn.rotary_emb = HYV4DFlyRotaryEmbedding(attn.rotary_emb)
            attn.use_hpc_gated_mla = False
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mtp_fusion = HYV4DFlyFusion(
            config, f"{prefix}.mtp_fusion", quant_config=quant_config
        )
        self.hidden_correction = None
        self.logit_correction = None
        if getattr(config, "enable_logit_correction", False):
            self.logit_correction = HYV4DFlyLogitCorrection(
                config, f"{prefix}.logit_correction", quant_config=quant_config
            )
        else:
            self.hidden_correction = HYV4DFlyHiddenCorrection(
                config, f"{prefix}.hidden_correction", quant_config=quant_config
            )
        self.confidence_head_with_lc = getattr(config, "confidence_head_with_lc", False)
        self.confidence_head = None
        if getattr(config, "enable_confidence_head", False):
            extra = config.logit_correction_rank if self.confidence_head_with_lc else 0
            self.confidence_head = HYV4DFlyConfidenceHead(config.hidden_size + extra)
        if dummy or self.declared_ffn_width is not None:
            self.materialize_ffn(self.declared_ffn_width or config.intermediate_size)

    def materialize_ffn(self, width: int) -> None:
        if width < 1 or width % get_tensor_model_parallel_world_size():
            raise ValueError("DFly FFN width must be positive and divisible by TP")
        if self.declared_ffn_width not in (None, width):
            raise ValueError("dfly_intermediate_size disagrees with checkpoint")
        if self.ffn_width is not None:
            if self.ffn_width != width:
                raise ValueError("Inconsistent DFly FFN widths in checkpoint")
            return
        with set_current_vllm_config(self._vllm_config):
            for layer in self.layers:
                layer.mlp.materialize(width)
        self.ffn_width = width
        self.config.intermediate_size = width

    def resolve_post_proj_norm(self, seen: set[str]) -> set[str]:
        names = {
            f"layers.{i}.self_attn.post_proj_norm.weight"
            for i in range(len(self.layers))
        }
        loaded = names & seen
        if loaded and loaded != names:
            raise ValueError("Inconsistent DFly attention post-projection norms")
        if not loaded and self.declared_post_proj_norm is not True:
            for layer in self.layers:
                layer.self_attn.post_proj_norm = None
            self.config.attn_post_proj_norm = False
            return names
        self.config.attn_post_proj_norm = True
        return set()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert self.embed_tokens is not None, "DFly embedding is not bound"
            inputs_embeds = self.embed_tokens(input_ids)
        hidden = inputs_embeds
        residual = None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, residual)
        return self.norm(hidden + residual)


class HYV4DFlyForCausalLM(nn.Module):
    checkpoint_prefix = "model.dfly_layers."
    fall_back_to_pt_during_load = False
    allow_patterns_overrides = ["*.safetensors"]
    has_own_lm_head = False
    draft_id_to_target_id = None
    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }
    # Flash owns separate q_a/kv_a projections; standard Core MLA fuses them.
    # The instance mapper adds QKVA stacking only for the standard draft.
    _weight_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".gate_proj.": (".gate_up_proj.", 0),
            ".up_proj.": (".gate_up_proj.", 1),
        }
    )
    _ignored_prefixes = ("confidence_head.",)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        from .dfly_compat import validate_dfly_runtime
        validate_dfly_runtime(vllm_config)
        if not (is_hcu_platform() or current_platform.is_cuda()):
            raise NotImplementedError("HYV4 DFly requires the HCU/CUDA runtime")
        self.model = HYV4DFlyModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.config = self.model.config
        if getattr(self.config, "dfly_target_model_type", None) == "hy_v4":
            self._weight_mapper = self._weight_mapper | WeightsMapper(orig_to_new_stacked={
                ".q_a_proj.": (".fused_qkv_a_proj.", 0),
                ".kv_a_proj_with_mqa.": (".fused_qkv_a_proj.", 1),
            })
        self.has_own_embed_tokens = False
        self.lm_head: ParallelLMHead | None = None
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.logits_processor.use_all_gather = True
        if self.model.confidence_head is not None:
            self._ignored_prefixes = ()

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return not name.startswith(self.checkpoint_prefix) or name.removeprefix(
            self.checkpoint_prefix
        ).startswith(self._ignored_prefixes)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.model.embed_tokens is not None, "DFly embedding is not bound"
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def apply_hidden_correction(
        self, hidden: torch.Tensor, previous_ids: torch.Tensor
    ) -> torch.Tensor:
        if self.model.hidden_correction is None:
            raise ValueError("The loaded draft uses logit correction")
        return self.model.hidden_correction(hidden, self.embed_input_ids(previous_ids))

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError(
                "DFly requires the target LM head before computing logits"
            )
        return self.logits_processor(self.lm_head, hidden_states)

    def greedy_draft_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        head = self.lm_head
        processor = self.logits_processor
        reduce_top_tokens = getattr(processor, "get_top_tokens", None)
        if (
            callable(reduce_top_tokens)
            and is_hcu_platform()
            and hidden_states.dtype == torch.bfloat16
            and 8 <= hidden_states.shape[0] <= 16
            and head is not None and head.tp_size > 0
            and head.num_embeddings == head.org_vocab_size == processor.org_vocab_size
            and head.num_embeddings == head.tp_size * head.num_embeddings_per_partition
            and processor.use_all_gather and processor.scale == 1.0
            and processor.soft_cap is None and not processor.logits_as_input
        ):
            return reduce_top_tokens(head, hidden_states)
        return self.compute_logits(hidden_states).argmax(dim=-1)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.mla_attn.layer_name for layer in self.model.layers]

    def _required_weights(self) -> dict[str, torch.dtype]:
        required: dict[str, torch.dtype] = {}
        for name, param in self.model.named_parameters():
            # No checkpoint KV scheme is supported; these backend placeholders
            # retain their initialized unit scales and zero points.
            if ".mla_attn." in name and name.rsplit(".", 1)[-1] in (
                "q_scale",
                "k_scale",
                "v_scale",
                "prob_scale",
                "q_zero_point",
                "k_zero_point",
                "v_zero_point",
            ):
                continue
            dtype = (
                param.dtype
                if param.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
                # CT W8A8 serializes dense/DFly linear weights as INT8.
                # Preserve that storage contract, but do not relax norm,
                # sink or other non-weight checkpoint dtype checks.
                or (param.dtype == torch.int8 and name.endswith(".weight"))
                or name.endswith((".weight_scale", ".weight_scale_inv"))
                else torch.bfloat16
            )
            if ".gate_up_proj." in name:
                required.update(
                    (name.replace(".gate_up_proj.", part), dtype)
                    for part in (".gate_proj.", ".up_proj.")
                )
            elif ".fused_qkv_a_proj." in name:
                required.update(
                    (name.replace(".fused_qkv_a_proj.", part), dtype)
                    for part in (".q_a_proj.", ".kv_a_proj_with_mqa.")
                )
            else:
                required[name] = dtype
        return required

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        required = self._required_weights()
        seen: set[str] = set()
        pending: list[tuple[str, torch.Tensor]] = []

        def checked_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                if not name.startswith(self.checkpoint_prefix):
                    continue
                name = name.removeprefix(self.checkpoint_prefix)
                if name.startswith(self._ignored_prefixes):
                    continue
                if name.split(".", 1)[0].isdigit():
                    name = f"layers.{name}"
                elif name.startswith("final_norm."):
                    name = name.replace("final_norm.", "norm.", 1)
                if name in seen:
                    raise ValueError(f"Duplicate DFly weight {name!r}")
                seen.add(name)
                layer, is_mlp, leaf = name.partition(".mlp.")
                if is_mlp:
                    index = layer.removeprefix("layers.")
                    if not index.isdigit() or not 0 <= int(index) < len(
                        self.model.layers
                    ):
                        raise ValueError(f"Unexpected DFly weight {name!r}")
                    if leaf in (
                        "gate_proj.weight",
                        "up_proj.weight",
                        "down_proj.weight",
                    ):
                        if weight.ndim != 2 or min(weight.shape) < 1:
                            raise ValueError(f"Invalid DFly FFN weight shape: {name}")
                        down = leaf == "down_proj.weight"
                        if weight.shape[0 if down else 1] != self.config.hidden_size:
                            raise ValueError(f"Invalid DFly FFN hidden size: {name}")
                        self.model.materialize_ffn(weight.shape[1 if down else 0])
                        required.update(self._required_weights())
                    elif self.model.ffn_width is None:
                        pending.append((name, weight))
                        continue
                ready = ((name, weight),)
                entries = (
                    chain(pending, ready) if self.model.ffn_width is not None else ready
                )
                for name, weight in entries:
                    if name not in required:
                        raise ValueError(
                            f"Unexpected DFly weight {name!r}, "
                            f"shape={tuple(weight.shape)}"
                        )
                    if (
                        required[name] == torch.float32
                        and weight.dtype == torch.bfloat16
                        and name.endswith((".weight_scale", ".weight_scale_inv"))
                        and isinstance(self.model.quant_config, (CompressedTensorsConfig, Fp8Config))
                        and required.get(name.rsplit(".weight_scale", 1)[0] + ".weight")
                        in (torch.int8, torch.float8_e4m3fn, torch.float8_e4m3fnuz)
                    ):
                        # CT can retain BF16 channel scales for INT8/FP8
                        # linears. Promote losslessly to Core's FP32 scale ABI,
                        # without relaxing dtype checks on arbitrary tensors.
                        weight = weight.float()
                    if weight.dtype != required[name]:
                        raise ValueError(
                            f"DFly weight {name} requires {required[name]}, "
                            f"got {weight.dtype}"
                        )
                    if name.endswith(".learnable_sink_param"):
                        weight = _sink_weight_for_loader(
                            self.model.get_parameter(name), weight,
                            num_heads=self.config.num_attention_heads,
                            tp_size=get_tensor_model_parallel_world_size(),
                            tp_rank=get_tensor_model_parallel_rank(),
                        )
                    yield f"model.{name}", weight
                if self.model.ffn_width is not None:
                    pending.clear()
            if self.model.ffn_width is None:
                raise ValueError("Missing required DFly FFN weights")
            optional = self.model.resolve_post_proj_norm(seen)
            missing = required.keys() - seen - {"embed_tokens.weight"} - optional
            if missing:
                raise ValueError(f"Missing required DFly weights: {sorted(missing)}")

        loaded = AutoWeightsLoader(self).load_weights(
            checked_weights(), mapper=self._weight_mapper
        )
        self.has_own_embed_tokens = "embed_tokens.weight" in seen
        if not self.has_own_embed_tokens:
            self.model.embed_tokens = None
        return loaded
