# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer MLA projections with Flash's SWA/IndexPool selection."""

import os
from functools import lru_cache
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
from . import dense_v2
from .runtime import validate_flash_platform

from .compressed_indexer import FlashCompressedIndexer
from .rope_inplace import rope_inplace, rope_inplace_supported
from .swa import (
    FlashSparseBackend,
    FlashSWABackend,
    FlashWindowIndexer,
    FlashWindowIndexGroupBuilder,
)


_FLASH_ATTENTION_OP = "vllm::hcu_hyv4_flash_indexer_and_attn"
_FLASH_RETURN_OP = "vllm::hcu_hyv4_flash_indexer_and_attn_return"


_GATE_OP = "vllm::hcu_hyv4_flash_gate_attention"
_GATED_PROJ_OP = "vllm::hcu_hyv4_flash_gated_projection"


def _gate_overlap_enabled(config):
    if os.environ.get("HCU_FLASH_P_GATE_OVERLAP") != "1":
        return False
    p = config.parallel_config
    return (
        (config.additional_config or {}).get("hy4_flash_pcp") is True
        and p.enable_expert_parallel and p.prefill_context_parallel_size in (4, 8, 16)
        and p.tensor_parallel_size == p.pipeline_parallel_size == 1
        and p.data_parallel_size == p.decode_context_parallel_size == 1
        and config.compilation_config.cudagraph_mode.has_piecewise_cudagraphs()
        and not is_breakable_cudagraph_enabled()
    )


@lru_cache(maxsize=None)
def _gate_stream(device):
    return torch.cuda.Stream(device=device, priority=-1)


_GATE_OUT_LOGGED = False


def _try_triton_lightop_gate_into(layer, kernel, hidden_states, gate):
    """Write the gate GEMM directly into ``gate`` on the active LightOp path.

    HY4-Flash uses ``CompressedTensorsW8A8Int8`` with the stock Triton INT8
    kernel.  hcu_adapter swaps that kernel's quantizer to LightOp and rebinds
    ``triton_scaled_mm`` to the LightOp channelwise GEMM.  Reproduce exactly
    that quantize-then-GEMM contract while targeting the caller's gate buffer,
    avoiding the temporary output allocation and DtoD copy.  Any metadata or
    bridge mismatch returns ``False`` so the original path runs unchanged.
    """
    if type(kernel).__name__ != "TritonInt8ScaledMMLinearKernel":
        return False
    config = getattr(kernel, "config", None)
    if (
        config is None
        or getattr(config, "is_static_input_scheme", True)
        or not getattr(config, "input_symmetric", False)
        or not getattr(config, "is_channelwise", False)
    ):
        return False
    if getattr(layer, "bias", None) is not None:
        return False
    # The native kernel patch may be either the LightOp quantizer binding
    # (HcuLightopInt8LinearMethod) or the stock Triton apply_weights with the
    # vLLM quantizer; match whichever binding is active, and require the
    # adapter bridge to route the shared scaled-MM global to LightOp.
    apply_weights = getattr(kernel, "apply_weights", None)
    func = getattr(apply_weights, "__func__", None)
    globs = getattr(func, "__globals__", None)
    ops_impl = globs.get("ops") if isinstance(globs, dict) else None
    if ops_impl is None:
        return False
    if type(ops_impl).__name__ == "_QuantOps":
        quantizer = "lightop"
    elif hasattr(ops_impl, "scaled_int8_quant"):
        quantizer = "vllm"
    else:
        return False
    import sys

    module = sys.modules.get(type(kernel).__module__)
    marker = getattr(module, "_hcu_lightop_scaled_mm", None) if module else None
    if not (
        isinstance(marker, tuple)
        and marker
        and getattr(module, "triton_scaled_mm", None) is marker[0]
    ):
        return False
    try:
        w_q, w_s, i_s, i_zp, azp_adj = kernel._get_layer_params(layer)
    except Exception:
        return False
    if i_s is not None or i_zp is not None or azp_adj is not None:
        return False
    if not (
        isinstance(hidden_states, torch.Tensor)
        and isinstance(gate, torch.Tensor)
        and isinstance(w_q, torch.Tensor)
        and isinstance(w_s, torch.Tensor)
        and hidden_states.is_cuda
        and gate.is_cuda
        and w_q.is_cuda
        and w_s.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and w_q.dtype == torch.int8
        and w_s.dtype == torch.float32
        and hidden_states.ndim == 2
        and gate.ndim == 2
        and w_q.ndim == 2
        and hidden_states.is_contiguous()
        and gate.is_contiguous()
        and hidden_states.device == gate.device == w_q.device == w_s.device
    ):
        return False
    k, n = w_q.shape
    m, xk = hidden_states.shape
    if xk != k or gate.shape != (m, n) or not m or not n or not k:
        return False
    if k % 16 or n % 16:
        return False
    if m in (112, 128) and n == 6144 and k in (3072, 6144, 8192, 12288):
        return False
    if max(m, k, n, m * k, m * n, k * n) >= 2**31:
        return False
    if not w_q.t().is_contiguous():
        return False
    if w_s.shape == (n,):
        ws = w_s.reshape(n, 1)
    elif w_s.shape == (n, 1):
        ws = w_s
    else:
        return False
    if not ws.is_contiguous():
        return False
    try:
        from lightop._lmslim_native.quantize import quant_ops as _quant_ops  # noqa: F401
    except ImportError:
        return False
    if not hasattr(torch.ops.lmslim, "blaslt_w8a8_bf16_gemm"):
        return False
    if quantizer == "lightop":
        try:
            from lightop.quant import per_token_quant_int8
        except ImportError:
            return False
        q, qs = per_token_quant_int8(hidden_states)
        quantizer_name = "lightop.per_token_quant_int8"
    else:
        try:
            q, qs, zp = ops_impl.scaled_int8_quant(
                hidden_states, None, None, symmetric=True
            )
        except Exception:
            return False
        if zp is not None:
            return False
        quantizer_name = "vllm._custom_ops.scaled_int8_quant"
    if not (
        isinstance(q, torch.Tensor)
        and isinstance(qs, torch.Tensor)
        and q.shape == hidden_states.shape
        and q.dtype == torch.int8
        and q.device == hidden_states.device
        and q.is_contiguous()
        and qs.shape == (m, 1)
        and qs.dtype == torch.float32
        and qs.device == hidden_states.device
        and qs.is_contiguous()
    ):
        return False
    b = w_q.t()
    if not b.is_contiguous() or b.data_ptr() != w_q.data_ptr():
        return False
    torch.ops.lmslim.blaslt_w8a8_bf16_gemm(
        b, q, ws, qs, gate, m, n, k, 1, "TN", None
    )
    global _GATE_OUT_LOGGED
    if not _GATE_OUT_LOGGED:
        print(
            f"HY4_FLASH_GATE_OUT_BUFFER m={m} n={n} k={k} "
            f"quantizer={quantizer_name}",
            flush=True,
        )
        _GATE_OUT_LOGGED = True
    return True


def _write_linear_gate(owner, hidden_states: torch.Tensor,
                       gate: torch.Tensor) -> None:
    layer = owner.linear_gate
    scheme = getattr(layer, "scheme", None)
    kernel = getattr(scheme, "kernel", None) if scheme is not None else None
    if kernel is not None:
        apply_into = getattr(kernel, "apply_weights_into", None)
        if apply_into is not None and apply_into(layer, hidden_states, gate):
            return
        if _try_triton_lightop_gate_into(layer, kernel, hidden_states, gate):
            return
    gate.copy_(layer(hidden_states)[0])


def _gate_attention_impl(
    hidden_states: torch.Tensor, q_c: torch.Tensor, positions: torch.Tensor,
    q: torch.Tensor, kv_c_normed: torch.Tensor, k_pe: torch.Tensor,
    out: torch.Tensor, gate: torch.Tensor, layer_name: str,
) -> None:
    owner = _flash_attention_owner(layer_name)
    args = (hidden_states, q_c, positions, q, kv_c_normed, k_pe, out)
    if hidden_states.shape[0] < 1024 or torch.cuda.is_current_stream_capturing():
        owner._indexer_and_attn(*args)
        _write_linear_gate(owner, hidden_states, gate)
        return
    # Allocate both destinations in the caller so replay sees stable addresses.
    main = torch.cuda.current_stream(hidden_states.device)
    aux = _gate_stream(hidden_states.device)
    aux.wait_stream(main)
    try:
        with torch.cuda.stream(aux):
            hidden_states.record_stream(aux)
            gate.record_stream(aux)
            _write_linear_gate(owner, hidden_states, gate)
        owner._indexer_and_attn(*args)
    finally:
        main.wait_stream(aux)


def _gate_attention_fake(
    hidden_states: torch.Tensor, q_c: torch.Tensor, positions: torch.Tensor,
    q: torch.Tensor, kv_c_normed: torch.Tensor, k_pe: torch.Tensor,
    out: torch.Tensor, gate: torch.Tensor, layer_name: str,
) -> None:
    return None


_GATED_PROJ_LOGGED = False


def _gated_projection_impl(
    attention: torch.Tensor, gate: torch.Tensor, layer_name: str,
) -> torch.Tensor:
    owner = _flash_attention_owner(layer_name)
    from .flash_gate_quant import gated_projection
    projected = gated_projection(owner.o_proj, attention, gate)
    global _GATED_PROJ_LOGGED
    if not _GATED_PROJ_LOGGED:
        print(
            "HY4_GATE_QUANT hit=%s rows=%s width=%s"
            % (projected is not None, tuple(attention.shape)[0], tuple(attention.shape)[-1]),
            flush=True,
        )
        _GATED_PROJ_LOGGED = True
    if projected is None:
        # Layer 0 keeps BF16 o_proj. Never return an empty tensor here:
        # the previous empty fallback VMFaulted during compile/runtime.
        return owner.o_proj(attention * torch.sigmoid(gate))[0]
    return projected


def _gated_projection_fake(
    attention: torch.Tensor, gate: torch.Tensor, layer_name: str,
) -> torch.Tensor:
    return attention.new_empty((attention.shape[0], 3072))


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
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps)
            if config.sandwich_norm
            and (self.is_window_layer or not config.dsa_skip_attn_post_norm)
            else None
        )
        self._return_mla_output = _use_mla_return(vllm_config)
        kv_cfg = vllm_config.kv_transfer_config
        # Live 256K P serving always carries Mooncake kv_producer.
        kv_ok = kv_cfg is None or getattr(kv_cfg, "kv_role", None) == "kv_producer"
        self._gate_quant = (
            os.getenv("HCU_FLASH_P_GATE_QUANT") == "1"
            and (vllm_config.additional_config or {}).get("hy4_flash_pcp") is True
            and vllm_config.parallel_config.tensor_parallel_size == 1
            and vllm_config.lora_config is None
            and kv_ok
            and vllm_config.speculative_config is None
        )
        self._gate_overlap = _gate_overlap_enabled(vllm_config) and not self._return_mla_output
        self._rope_inplace = (
            os.getenv("HCU_HY4_FLASH_ROPE_INPLACE") == "1"
            and rope_inplace_supported(self)
        )
        self._dense_v2 = dense_v2.enabled(vllm_config)
        self._bind_attention_compile_boundary(vllm_config)
        from .query_workspace import configure as configure_query_workspace
        configure_query_workspace(self, vllm_config)
        from .mla_caller_out import configure as configure_mla_out
        self._hcu_mla_caller_out = configure_mla_out(self, vllm_config)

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
        if getattr(self, "_gate_overlap", False):
            op = _GATE_OP
        extra = [op]
        # Keep gated INT8 projection outside the compiled sigmoid fallback.
        if getattr(self, "_gate_quant", False):
            extra.append(_GATED_PROJ_OP)
        for item in extra:
            if item not in splitting_ops:
                splitting_ops.append(item)
        compilation.splitting_ops = splitting_ops

    @eager_break_during_capture
    def _indexer_and_attn(self, hidden_states, q_c, positions, q, kv_c_normed,
                          k_pe, out):
        if getattr(self, "_hcu_mla_caller_out", False):
            from .mla_caller_out import try_into
            if try_into(self, hidden_states, q_c, positions, q, kv_c_normed, k_pe, out):
                return
        out.copy_(self._compute_indexed_attention(
            hidden_states, q_c, positions, q, kv_c_normed, k_pe, out.shape
        ))

    def _compute_indexed_attention(self, hidden_states, q_c, positions, q,
                                   kv_c_normed, k_pe, output_shape, **output_kw):
        if getattr(self, "_rope_inplace", False) and positions.ndim == 2:
            rope_inplace(self, positions, q, k_pe)
            k_pe = k_pe.contiguous()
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
        return self.mla_attn(q, kv_c_normed, k_pe, output_shape=output_shape, **output_kw)

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        q_c = self.q_a_layernorm(self.q_a_proj(hidden_states)[0])
        q_flat = (dense_v2._linear(self.q_b_proj, q_c)
                  if self._dense_v2 and torch.compiler.is_compiling()
                  else self.q_b_proj(q_c)[0])
        q = q_flat.reshape(-1, self.num_local_heads, self.qk_head_dim)
        kv = self.kv_a_proj_with_mqa(hidden_states)[0]
        kv_c, k_pe = kv.split((self.kv_lora_rank, self.qk_rope_head_dim), -1)
        kv_c = self.kv_a_layernorm(kv_c)
        if positions.ndim == 2:
            if getattr(self, "_rope_inplace", False):
                if llama_4_scaling is not None:
                    raise RuntimeError(
                        "HCU_HY4_FLASH_ROPE_INPLACE requires llama_4_scaling=None"
                    )
                k_pe = k_pe.reshape(-1, 1, self.qk_rope_head_dim)
            else:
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
        gate = None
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
            if getattr(self, "_gate_overlap", False):
                gate = torch.empty_like(out)
                torch.ops.vllm.hcu_hyv4_flash_gate_attention(
                    hidden_states, q_c, positions, q, kv_c, k_pe, out, gate,
                    self.mla_attn.layer_name,
                )
            else:
                torch.ops.vllm.hcu_hyv4_flash_indexer_and_attn(
                    hidden_states, q_c, positions, q, kv_c, k_pe, out,
                    self.mla_attn.layer_name,
                )
        if gate is None:
            gate = self.linear_gate(hidden_states)[0]
        projected = None
        if getattr(self, "_gate_quant", False):
            projected = torch.ops.vllm.hcu_hyv4_flash_gated_projection(
                out, gate, self.mla_attn.layer_name
            )
        out = self.o_proj(out * torch.sigmoid(gate))[0] if projected is None else projected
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

direct_register_custom_op(
    op_name="hcu_hyv4_flash_gate_attention",
    op_func=_gate_attention_impl,
    mutates_args=["out", "gate"],
    fake_impl=_gate_attention_fake,
)
direct_register_custom_op(
    op_name="hcu_hyv4_flash_gated_projection",
    op_func=_gated_projection_impl,
    mutates_args=[],
    fake_impl=_gated_projection_fake,
)
