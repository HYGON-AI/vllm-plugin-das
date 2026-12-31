# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer MLA projections with Flash's SWA/IndexPool selection."""

import os
from copy import deepcopy
from weakref import ref

import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import (
    eager_break_during_capture,
    is_breakable_cudagraph_enabled,
)
from vllm.config import CompilationMode
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.models.hy_v4.nvidia.attention import HYV4MLAAttention
from .configs import SLIDING_ATTENTION
from . import hy41_ops, dispatch8, correction
from .mixed_channel import FP8Channel
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from .runtime import validate_flash_platform

from .compressed_indexer import FlashCompressedIndexer
from .swa import (
    FlashSparseBackend,
    FlashSWABackend,
    FlashWindowIndexer,
    FlashWindowIndexGroupBuilder,
)


_FLASH_ATTENTION_OP = "vllm::hcu_hyv4_flash_indexer_and_attn"
_FLASH_RETURN_OP = "vllm::hcu_hyv4_flash_indexer_and_attn_return"


def _use_mla_return(config):
    # Breakable replay needs an output address allocated by the caller.
    opts = getattr(config, "additional_config", None) or {}
    requested = opts.get("hyv4_flash_attn_return", False)
    if type(requested) is not bool:
        raise ValueError("hyv4_flash_attn_return must be boolean")
    if not requested or is_breakable_cudagraph_enabled():
        return False
    # In PIECEWISE mode the attention leaf runs outside the captured graph.
    # A fresh return tensor cannot guarantee the address recorded by the
    # captured gate in the following partition. Use the caller's graph-owned
    # allocation for every shape; the split op is bound once per layer.
    compilation = getattr(config, "compilation_config", None)
    graph_mode = getattr(compilation, "cudagraph_mode", None)
    if graph_mode is not None and graph_mode.has_piecewise_cudagraphs():
        return False
    p = config.parallel_config
    return (
        opts.get("hy4_flash_supernode16") is True
        and getattr(config.kv_transfer_config, "kv_role", None) == "kv_producer"
        and p.enable_expert_parallel
        and p.prefill_context_parallel_size == 16
        and p.tensor_parallel_size == p.pipeline_parallel_size == 1
        and p.data_parallel_size == p.decode_context_parallel_size == 1
    )


def _flash_attention_owner(layer_name):
    # Resolve the actual per-engine layer at execution time, not while Dynamo
    # profiles with attn_metadata=None.
    layer = get_forward_context().no_compile_layers[layer_name]
    owner_ref = getattr(layer, "_hcu_flash_attention_owner", None)
    owner = owner_ref() if owner_ref is not None else None
    if owner is None or owner.mla_attn is not layer:
        raise RuntimeError("Flash attention leaf has no live matching owner")
    return owner


def _flash_indexer_and_attn_impl(
    hidden_states: torch.Tensor,
    q_c: torch.Tensor,
    positions: torch.Tensor,
    q: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    out: torch.Tensor,
    layer_name: str,
) -> None:
    owner = _flash_attention_owner(layer_name)
    owner._indexer_and_attn(
        hidden_states, q_c, positions, q, kv_c_normed, k_pe, out
    )


def _flash_indexer_and_attn_fake(
    hidden_states: torch.Tensor,
    q_c: torch.Tensor,
    positions: torch.Tensor,
    q: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    out: torch.Tensor,
    layer_name: str,
) -> None:
    # The caller owns the output allocation. No metadata/events may be read
    # during fake propagation; the real leaf writes that same output in place.
    return None


def _flash_return_impl(
    hidden_states: torch.Tensor,
    q_c: torch.Tensor,
    positions: torch.Tensor,
    q: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    width: int,
    layer_name: str,
) -> torch.Tensor:
    # Core 0.33 allocates a fresh dense tensor in both MLA forward paths.
    # Preserve all padded rows and the old copy_'s destination dtype.
    owner = _flash_attention_owner(layer_name)
    result = owner._compute_indexed_attention(
        hidden_states, q_c, positions, q, kv_c_normed, k_pe,
        (hidden_states.shape[0], width),
    )
    return result.to(hidden_states)


def _flash_return_fake(
    hidden_states: torch.Tensor,
    q_c: torch.Tensor,
    positions: torch.Tensor,
    q: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    width: int,
    layer_name: str,
) -> torch.Tensor:
    return hidden_states.new_empty((hidden_states.shape[0], width))


class HYV4FlashAttention(HYV4MLAAttention):
    # DFly uses its own constructor and always keeps the in-place boundary.
    _return_mla_output = False
    q_a_layernorm: RMSNorm
    q_b_proj: ColumnParallelLinear
    kv_a_proj_with_mqa: ReplicatedLinear
    linear_gate: ColumnParallelLinear

    def __init__(self, vllm_config, config, layer_idx, topk_indices_buffer, prefix):
        nn.Module.__init__(self)
        self.is_window_layer = config.layer_types[layer_idx] == SLIDING_ATTENTION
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
        self.is_sparse = self.create_indexer = True
        self.skip_topk = self.external_topk = False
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
        self._token_gate = dispatch8.qual(self.o_proj)
        self._token_q = (dispatch8.qual(self.q_b_proj) and dispatch8.NORM_OK
            and getattr(getattr(self.q_a_layernorm, "_forward_method", None), "__name__", "") == "forward_native"
            and self.q_a_layernorm.pass_weight and self.q_a_layernorm.variance_size_override is None)
        if layer_idx == 1:
            impl = getattr(getattr(self.o_proj, "scheme", None), "fp8_linear", None)
            print("DP8_TOKEN_ROUTE", self._token_gate, self._token_q,
                  type(impl).__name__,getattr(getattr(getattr(impl,"quant_fp8",None),"_forward_method",None),"__name__","?"),
                  getattr(getattr(self.q_a_layernorm,"_forward_method",None),"__name__","?"),flush=True)
        if layer_idx in (0,1,2):
            print("D8_PROJECTIONS", layer_idx, type(self.q_a_layernorm).__name__,
                  type(self.q_b_proj).__name__, type(self.q_b_proj.quant_method).__name__,
                  type(self.o_proj).__name__, type(self.o_proj.quant_method).__name__,
                  type(self.rotary_emb).__name__, flush=True)
        pc = vllm_config.parallel_config
        self._d8_kernels = (
            os.getenv("HY41_D8_KERNELS") == "1" and pc.data_parallel_size == 8
            and pc.tensor_parallel_size == 1 and pc.enable_expert_parallel
            and pc.prefill_context_parallel_size == 1
            and getattr(vllm_config.speculative_config, "method", None) == "dfly"
            and not vllm_config.lora_config and torch.cuda.is_available()
            and torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0] == "gfx938"
        )
        self.indexer = (
            FlashWindowIndexer(
                config.sliding_window, topk_indices_buffer, f"{prefix}.attn"
            )
            if self.is_window_layer
            else FlashCompressedIndexer(
                vllm_config, self.config, topk_indices_buffer, f"{prefix}.indexer"
            )
        )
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
            index_group_builder=(
                FlashWindowIndexGroupBuilder(topk_indices_buffer)
                if self.is_window_layer else None
            ),
            attn_backend=FlashSWABackend
            if self.is_window_layer
            else FlashSparseBackend,
            sliding_window=config.sliding_window if self.is_window_layer else None,
            sinks=self.learnable_sink_param,
        )
        if os.getenv("HCU_HY4_FLASH_P_KV_GATHER_656") == "1":
            from .pcp_kv_exchange import install
            install(self.mla_attn, vllm_config)
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps)
            if config.sandwich_norm
            and (self.is_window_layer or not config.dsa_skip_attn_post_norm)
            else None
        )
        self._return_mla_output = _use_mla_return(vllm_config)
        self._bind_attention_compile_boundary(vllm_config)

    def _bind_attention_compile_boundary(self, vllm_config):
        # A weak owner avoids a module/parameter registration cycle. Core's
        # no_compile_layers registry owns the MLA child for this engine.
        self.mla_attn._hcu_flash_attention_owner = ref(self)
        compilation = vllm_config.compilation_config
        if compilation.mode != CompilationMode.VLLM_COMPILE:
            return
        if compilation.splitting_ops is None:
            parallel = vllm_config.parallel_config
            compilation.set_splitting_ops_for_v1(
                all2all_backend=parallel.all2all_backend,
                data_parallel_size=parallel.data_parallel_size,
            )
        splitting_ops = list(compilation.splitting_ops)
        op = (_FLASH_RETURN_OP if getattr(self, "_return_mla_output", False)
              else _FLASH_ATTENTION_OP)
        if op not in splitting_ops:
            compilation.splitting_ops = [*splitting_ops, op]

    @eager_break_during_capture
    def _indexer_and_attn(self, hidden_states, q_c, positions, q, kv_c_normed,
                          k_pe, out):
        out.copy_(self._compute_indexed_attention(
            hidden_states, q_c, positions, q, kv_c_normed, k_pe, out.shape
        ))

    def _compute_indexed_attention(self, hidden_states, q_c, positions, q,
                                   kv_c_normed, k_pe, output_shape):
        # Core's sparse index group remaps on a side stream. Publish this
        # stream's logical indices before that consumer can read the shared
        # buffer, including when externally supplied top-k skips the indexer.
        if self.indexer is not None and self.is_sparse and not self.skip_topk:
            self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)
            if self.topk_snapshot is not None:
                # DFly reuses logical indices from this target layer. Snapshot
                # before attention can remap/overwrite the shared top-k buffer.
                assert self.topk_indices_buffer is not None
                num_rows = hidden_states.shape[0]
                self.topk_snapshot[:num_rows].copy_(
                    self.topk_indices_buffer[:num_rows]
                )
        if self.is_sparse:
            self.mla_attn.impl.record_logical_topk_ready()
        return self.mla_attn(q, kv_c_normed, k_pe, output_shape=output_shape)

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        if (getattr(self,"_use_d80",False) and getattr(self,"_d8_qkv",None) is not None
                and getattr(self,"_d8_kernels",False) and getattr(self,"_token_q",False)
                and hidden_states.ndim==2 and hidden_states.shape[-1]==3072 and hidden_states.is_cuda
                and hidden_states.dtype==torch.bfloat16 and not torch.is_grad_enabled()
                and self.q_a_layernorm.weight.dtype==self.kv_a_layernorm.weight.dtype==torch.bfloat16
                and self.kv_a_layernorm.pass_weight and self.kv_a_layernorm.variance_size_override is None
                and getattr(getattr(self.kv_a_layernorm,'_forward_method',None),'__name__','')=='forward_native'
                and self.q_b_proj.weight.shape[0]==1024 and self.q_b_proj.weight.dtype==torch.float8_e4m3fn
                and self.q_b_proj.weight_scale.dtype==torch.float32 and getattr(self.q_b_proj,'input_scale',None) is None
                and getattr(self.q_b_proj,'input_scale_ub',None) is None):
            from .qkv103 import input103
            q_c,quantized,scales,kv_c,k_pe=input103(hidden_states,self._d8_qkv,
                self.q_a_layernorm.weight,self.kv_a_layernorm.weight,
                self.q_a_layernorm.variance_epsilon,self.kv_a_layernorm.variance_epsilon)
            expanded=dispatch8.apply(self.q_b_proj,quantized,scales)
            q=expanded.reshape(-1,self.num_local_heads,self.qk_head_dim)
        else:
            kv = None
            if (getattr(self,'_d8_qkv',None) is not None and hidden_states.dtype==torch.bfloat16
                    and hidden_states.ndim==2 and hidden_states.shape[-1]==3072 and not torch.is_grad_enabled()):
                if getattr(self,'_use_d80',False):
                    from .bind80 import qkv80
                    latent,kv=qkv80(hidden_states,self._d8_qkv).split((1024,576),dim=-1)
                else:
                    latent,kv=correction.qkv(hidden_states,self._d8_qkv).split((1024,576),dim=-1)
            else:
                latent=self.q_a_proj(hidden_states)[0]
            if (getattr(self,"_d8_kernels",False) and getattr(self,"_token_q",False)
                    and latent.shape[1] == 1024 and self.q_a_layernorm.weight.dtype==torch.bfloat16
                    and dispatch8.ready(self.q_b_proj,latent,True)):
                q_c,quantized,scales=dispatch8.norm_token(latent,self.q_a_layernorm.weight,self.q_a_layernorm.variance_epsilon)
                expanded=dispatch8.apply(self.q_b_proj,quantized,scales)
            elif (getattr(self, "_d8_kernels", False) and type(self.q_a_layernorm) is RMSNorm
                    and type(self.q_b_proj) is ColumnParallelLinear
                    and type(self.q_b_proj.quant_method) is FP8Channel
                    and hy41_ops.can_qnorm(self.q_a_layernorm, self.q_b_proj, latent)):
                # The sparse indexer needs the unquantized normalized latent.
                q_c, q_quant = hy41_ops.qnorm(latent, self.q_a_layernorm.weight,
                                              self.q_a_layernorm.variance_epsilon)
                expanded = torch.nn.functional.linear(q_quant, self.q_b_proj.weight)
            else:
                q_c = self.q_a_layernorm(latent)
                expanded = self.q_b_proj(q_c)[0]
            q = expanded.reshape(-1, self.num_local_heads, self.qk_head_dim)
            if kv is None:
                kv = self.kv_a_proj_with_mqa(hidden_states)[0]
            kv_c, k_pe = kv.split((self.kv_lora_rank, self.qk_rope_head_dim), -1)
            kv_c = self.kv_a_layernorm(kv_c)
        if (getattr(self, "_d8_kernels", False) and type(self.rotary_emb) is MRotaryEmbedding
                and hy41_ops.can_rotate(self.rotary_emb,positions,q,k_pe)):
            cache = self.rotary_emb._match_cos_sin_cache_dtype(q)
            new_k = torch.empty_like(k_pe, memory_format=torch.contiguous_format)
            hy41_ops.rotary(positions, q, k_pe, cache, new_k)
            k_pe = new_k.unsqueeze(1)
        elif positions.ndim == 2:
            q_pe, k_pe = self.rotary_emb(
                positions,
                q[..., self.qk_nope_head_dim :].reshape(q.shape[0], -1),
                k_pe,
            )
            q[..., self.qk_nope_head_dim :] = q_pe.reshape(
                -1, self.num_local_heads, self.qk_rope_head_dim
            )
            k_pe = k_pe.reshape(-1, 1, self.qk_rope_head_dim)
        else:
            k_pe = k_pe.unsqueeze(1)
            q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
                positions,
                q[..., self.qk_nope_head_dim :],
                k_pe,
            )
        if llama_4_scaling is not None:
            q *= llama_4_scaling
        width = self.num_local_heads * self.v_head_dim
        if self._return_mla_output:
            out = torch.ops.vllm.hcu_hyv4_flash_indexer_and_attn_return(
                hidden_states, q_c, positions, q, kv_c, k_pe, width,
                self.mla_attn.layer_name,
            )
        else:
            out = torch.empty(
                (hidden_states.shape[0], width),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            torch.ops.vllm.hcu_hyv4_flash_indexer_and_attn(
                hidden_states, q_c, positions, q, kv_c, k_pe, out,
                self.mla_attn.layer_name,
            )
        gate_logits = self.linear_gate(hidden_states)[0]
        if (getattr(self,"_d8_kernels",False) and getattr(self,"_token_gate",False)
                and out.shape[1] in dispatch8.GATE and out.shape==gate_logits.shape
                and gate_logits.is_contiguous() and gate_logits.dtype==torch.bfloat16
                and dispatch8.ready(self.o_proj,out)):
            data,scales=dispatch8.gate_token(out,gate_logits)
            out=dispatch8.apply(self.o_proj,data,scales)
        elif (getattr(self, "_d8_kernels", False) and type(self.o_proj) is RowParallelLinear
                and type(self.o_proj.quant_method) is FP8Channel
                and self.o_proj.tp_size == 1 and self.o_proj.return_bias
                and hy41_ops.can_gate(self.o_proj, out, gate_logits)):
            # TP1 has no reduction. FP8Channel.apply is QDQ followed by F.linear.
            out = torch.nn.functional.linear(hy41_ops.gate(out, gate_logits), self.o_proj.weight)
        else:
            out = self.o_proj(out * torch.sigmoid(gate_logits))[0]
        return self.post_proj_norm(out) if self.post_proj_norm is not None else out


# Ordinary kernel leaves, not an eager model fallback: projections/norms/gates
# stay compiled and Graph mode remains FULL_AND_PIECEWISE. PIECEWISE excludes
# this metadata-dependent leaf; FULL capture executes it on the capture stream.
direct_register_custom_op(
    op_name="hcu_hyv4_flash_indexer_and_attn",
    op_func=_flash_indexer_and_attn_impl,
    mutates_args=["out"],
    fake_impl=_flash_indexer_and_attn_fake,
)
direct_register_custom_op(
    op_name="hcu_hyv4_flash_indexer_and_attn_return",
    op_func=_flash_return_impl,
    mutates_args=[],
    fake_impl=_flash_return_fake,
)
