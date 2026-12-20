# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B DMTP (DFlash2 + HyperConnection + MTP prefix) plugin adaptation.

Zero-core-edit plugin support for `/models/Qwen4_35B_A3B_dmtp` (DFlash2DraftModel
with HyperConnections, output-gated Q/K GemmaRMSNorm attention, grouped conv,
candidate selector, and Qwen4Exp aux hidden state extraction).
"""

from __future__ import annotations

from collections.abc import Iterable
import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.logger import init_logger

from .environment import qwen4_optional_ops_enabled

logger = init_logger(__name__)

_INSTALLED = False


def _allow_private_ring(cache_config):
    # Core restores prefix pages by block identity, not by request-state index.
    # A recycled private ring has no valid copy of a skipped prefix. Even an
    # explicit ring opt-in cannot make that storage safe for prefix reuse.
    return (
        getattr(cache_config, "enable_prefix_caching", None) is False
        and os.environ.get("VLLM_HCU_DMTP_SELF_MANAGED_KV", "1") != "0"
    )


def _draft_windows(windows):
    # Truncating full attention is an explicit approximation, independent
    # of prefix reuse and the physical owner of each layer's KV.
    limit = int(os.environ.get("VLLM_HCU_DMTP_FULL_LAYER_RING_WIN", "0"))
    return [limit if w is None and limit > 0 else w for w in windows]


def _ring_blocks_per_req(windows, block_size):
    # One shared page table requires the same physical stride for every layer.
    largest = max((w for w in windows if w is not None), default=0)
    return (max(0, largest) + block_size - 1) // block_size + 2


def _ring_page_table(num_reqs, width, stride, device):
    # Block zero is reserved. Every layer owns the same span per request.
    states = torch.arange(num_reqs, dtype=torch.int32, device=device)
    pages = torch.arange(width, dtype=torch.int32, device=device)
    return 1 + states[:, None] * stride + pages % stride


def _mask_ring_overwrites(slots, query_start_loc, rejected, capacity, pad):
    """Keep the last valid ring of contiguous context rows per request."""
    if slots.numel() <= capacity or query_start_loc.numel() < 2:
        return
    # Use Core's device offsets: scheduled counts can be upper bounds during
    # adaptive verification. No row in the last capacity entries can wrap.
    ends = query_start_loc[1:]
    valid_ends = ends - rejected[:ends.numel()]
    old = slots[:-capacity]
    rows = torch.arange(old.numel(), device=slots.device, dtype=ends.dtype)
    req = torch.bucketize(rows, ends[:-1], right=True)
    old.masked_fill_(rows + capacity < valid_ends.index_select(0, req), pad)


def _is_qwen4_dmtp_draft_config(hf_config: Any) -> bool:
    dc = getattr(hf_config, "dflash_config", None) or {}
    return bool(dc.get("use_hc", False) and dc.get("mtp_prefix", False))


def _has_native_mtp_prefix(spec):
    if spec.method != "dflash":
        return False
    target = getattr(spec.target_model_config, "hf_config", None)
    draft = getattr(spec.draft_model_config, "hf_config", None)
    return (
        getattr(target, "model_type", None) in (
            "qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text",
        )
        and _is_qwen4_dmtp_draft_config(draft)
    )


def _patch_dmtp_prefix_dependency():
    from functools import wraps

    from vllm.config.speculative import SpeculativeConfig

    original = SpeculativeConfig.needs_eagle_block_drop
    if getattr(original, "_hcu_dmtp_prefix", False):
        return

    @wraps(original)
    def needs_eagle_block_drop(self):
        # Stage 1 shifts IDs left. Let Core hash token p+1 or drop the
        # trailing match when lookahead hashes are unavailable.
        return _has_native_mtp_prefix(self) or original(self)

    needs_eagle_block_drop._hcu_dmtp_prefix = True
    SpeculativeConfig.needs_eagle_block_drop = needs_eagle_block_drop


def _patch_qwen4_config_verification() -> None:
    from vllm.model_executor.models.config import (
        Qwen4ExpForConditionalGenerationConfig,
    )

    orig = Qwen4ExpForConditionalGenerationConfig.verify_and_update_config
    if getattr(orig, "_hcu_qwen4_dmtp_patched", False):
        return

    @staticmethod
    def wrapped_verify_and_update_config(vllm_config) -> None:
        spec_config = vllm_config.speculative_config
        if (
            spec_config is not None
            and spec_config.method == "dflash"
            and spec_config.draft_model_config is not None
            and _is_qwen4_dmtp_draft_config(spec_config.draft_model_config.hf_config)
        ):
            if (
                vllm_config.cache_config.enable_prefix_caching
                and spec_config.disable_eagle_block_drop
            ):
                raise ValueError(
                    "Qwen4 DMTP prefix caching requires disable_eagle_block_drop=False "
                    "to protect Native MTP's next-token dependency"
                )
            # Temporarily hide speculative_config while running the rest of
            # Qwen4Exp's verification (PP/PLE/MRoPE checks), then restore.
            vllm_config.speculative_config = None
            try:
                orig(vllm_config)
            finally:
                vllm_config.speculative_config = spec_config
            return
        orig(vllm_config)

    wrapped_verify_and_update_config._hcu_qwen4_dmtp_patched = True  # type: ignore[attr-defined]
    Qwen4ExpForConditionalGenerationConfig.verify_and_update_config = (
        wrapped_verify_and_update_config
    )


def _patch_qwen4_target_aux_hidden_states() -> None:
    """Expose SupportsEagle3 aux_hidden_states (post_next_hc_mix) on Qwen4Exp."""
    from itertools import islice
    from vllm.distributed import get_pp_group
    from vllm.model_executor.models.interfaces import SupportsEagle3
    from vllm.models.qwen4_exp.amd.model import (
        Qwen4ExpDecoderLayer,
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpModel,
        sp_all_gather,
        sp_shard,
    )
    from vllm.sequence import IntermediateTensors

    if getattr(Qwen4ExpModel, "_hcu_qwen4_dmtp_aux_patched", False):
        return

    # Patch Qwen4ExpDecoderLayer.forward to optionally record block_input
    # right after attn_hyper_connection.combine_and_mix (post_next_hc_mix).
    orig_layer_forward = Qwen4ExpDecoderLayer.forward

    def wrapped_layer_forward(self, *args, **kwargs):
        capture_list = getattr(self, "_hcu_dmtp_capture_sink", None)
        if capture_list is None:
            return orig_layer_forward(self, *args, **kwargs)

        # Hook attn_hyper_connection once per call to record block_input.
        attn_hc = self.attn_hyper_connection
        orig_cam = attn_hc.combine_and_mix
        orig_mix = attn_hc.mix

        def _cap_cam(*a, **kw):
            hs, bi, inj = orig_cam(*a, **kw)
            capture_list.append(bi)
            return hs, bi, inj

        def _cap_mix(*a, **kw):
            hs, bi, inj = orig_mix(*a, **kw)
            capture_list.append(bi)
            return hs, bi, inj

        attn_hc.combine_and_mix = _cap_cam
        attn_hc.mix = _cap_mix
        try:
            return orig_layer_forward(self, *args, **kwargs)
        finally:
            attn_hc.combine_and_mix = orig_cam
            attn_hc.mix = orig_mix

    Qwen4ExpDecoderLayer.forward = wrapped_layer_forward  # type: ignore[method-assign]

    # Patch Qwen4ExpModel.forward to collect aux hidden states when configured.
    # AOT pickles the forward closure. The displaced method no longer
    # resolves by its original qualified name, so bind it on the class.
    Qwen4ExpModel._hcu_pre_dmtp_forward = Qwen4ExpModel.forward

    def wrapped_model_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ):
        aux_layers: tuple[int, ...] = getattr(self, "_aux_hidden_state_layers", ())
        if not aux_layers:
            return self._hcu_pre_dmtp_forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )

        num_layers = len(self.layers)
        # vLLM's get_eagle3_aux_layers_from_config converts 0-indexed
        # target_layer_ids [0, 10, 20, 30, 39] to 1-indexed (1, 11, 21, 31, 40).
        # For 1-indexed lid < num_layers, post_next_hc_mix after layer (lid - 1)
        # is the block_input produced by layers[lid].attn_hyper_connection.
        # For lid == num_layers, it is sample_hidden_states from final_mixer.
        sinks: dict[int, list[torch.Tensor]] = {}
        for lid in aux_layers:
            if 1 <= lid < num_layers:
                sink: list[torch.Tensor] = []
                sinks[lid] = sink
                self.layers[lid]._hcu_dmtp_capture_sink = sink

        try:
            out = self._hcu_pre_dmtp_forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )
        finally:
            for lid in sinks:
                self.layers[lid]._hcu_dmtp_capture_sink = None

        if isinstance(out, IntermediateTensors):
            return out

        aux_outputs: list[torch.Tensor] = []
        for lid in aux_layers:
            if lid >= num_layers:
                aux_outputs.append(out)
            elif lid in sinks and sinks[lid]:
                feat = sinks[lid][-1]
                if self.use_hc_sequence_parallel:
                    feat = sp_all_gather(feat)[: positions.shape[-1]]
                aux_outputs.append(feat)
            else:
                aux_outputs.append(out)
        return out, aux_outputs

    Qwen4ExpModel.forward = wrapped_model_forward  # type: ignore[method-assign]
    Qwen4ExpModel._hcu_qwen4_dmtp_aux_patched = True

    def _set_aux_layers(self, layers: tuple[int, ...]) -> None:
        inner = (
            self.language_model.model
            if hasattr(self, "language_model")
            else self.model
        )
        inner._aux_hidden_state_layers = tuple(int(x) for x in layers)

    def _get_aux_layers(self) -> tuple[int, ...]:
        inner = (
            self.language_model.model
            if hasattr(self, "language_model")
            else self.model
        )
        return getattr(inner, "_aux_hidden_state_layers", ())

    def _get_default_aux_layers(self) -> tuple[int, ...]:
        inner = (
            self.language_model.model
            if hasattr(self, "language_model")
            else self.model
        )
        n = len(inner.layers)
        return (0, n // 4, n // 2, (3 * n) // 4, n - 1)

    for cls in (Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration):
        cls.supports_eagle3 = True
        cls.set_aux_hidden_state_layers = _set_aux_layers
        cls.get_eagle3_aux_hidden_state_layers = _get_aux_layers
        cls.get_eagle3_default_aux_hidden_state_layers = _get_default_aux_layers


def _build_qwen4_dmtp_draft_classes():
    """Build Qwen4 DMTP DFlash2 draft model classes lazily on demand."""
    from vllm.model_executor.layers.attention import Attention
    from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        QKVParallelLinear,
        ReplicatedLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.models.qwen2 import Qwen2MLP as Qwen3MLP
    from vllm.model_executor.models.qwen3_dflash import (
        DFlashQwen3ForCausalLM,
        DFlashQwen3Model,
        _dflash_layer_causal,
        _get_dflash_fc_input_size,
        _resolve_layer_attention,
    )
    from vllm.model_executor.models.qwen3_dflash2 import (
        CandidateSelector,
        DFlashGroupedConv,
    )
    from vllm.model_executor.models.utils import (
        AutoWeightsLoader,
        WeightsMapper,
        get_draft_quant_config,
        maybe_prefix,
    )
    from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
    from vllm.compilation.backends import set_model_tag
    from vllm.forward_context import get_forward_context
    from vllm import _custom_ops as ops

    _FP8_ATTN_MOD = None
    _FP8_ATTN_TRIED = False
    _FP8_ATTN_WS_CACHE: dict[int, object] = {}

    def _get_dmtp_fp8_attn():
        nonlocal _FP8_ATTN_MOD, _FP8_ATTN_TRIED
        if _FP8_ATTN_TRIED:
            return _FP8_ATTN_MOD
        _FP8_ATTN_TRIED = True
        if os.environ.get("VLLM_HCU_DMTP_FP8_ATTN", "1") == "0":
            return None
        kdir = os.environ.get("VLLM_HCU_DMTP_FP8_ATTN_DIR")
        if not kdir:
            from .qwen4_dmtp_ops import flash_attn_provider

            _FP8_ATTN_MOD = flash_attn_provider()
            if _FP8_ATTN_MOD is not None:
                logger.info("Qwen4 DMTP using FlashAttention E5M2 paged attention.")
                return _FP8_ATTN_MOD
        if kdir and os.path.isdir(kdir):
            import sys as _sys
            if kdir not in _sys.path:
                _sys.path.insert(0, kdir)
        try:
            import dmtp_paged_attn_fp8_e5m2 as _mod
            _FP8_ATTN_MOD = _mod
            logger.info(
                "Qwen4 DMTP enabled custom HIP fp8_e5m2 paged attention (%s).",
                getattr(_mod, "__file__", kdir),
            )
        except Exception as exc:
            logger.warning(
                "Qwen4 DMTP custom HIP fp8_e5m2 attention unavailable (%s); "
                "falling back to standard Attention.",
                exc,
            )
            _FP8_ATTN_MOD = None
        return _FP8_ATTN_MOD

    def _get_dmtp_fp8_ws(mod, device: torch.device):
        # FlashAttention allocates split scratch on the current stream; only
        # the standalone HIP library requires a persistent workspace.
        if not hasattr(mod, "DMTPAttnWorkspace"):
            return None
        idx = device.index if device.index is not None else torch.cuda.current_device()
        ws = _FP8_ATTN_WS_CACHE.get(idx)
        if ws is None:
            ws = mod.DMTPAttnWorkspace.for_max_ctas(
                max_ctas=512, max_q_len=8, device=device
            )
            _FP8_ATTN_WS_CACHE[idx] = ws
        return ws

    def _unpack_kv_cache_fp8_e5m2(
        kv_cache: torch.Tensor, head_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if kv_cache.ndim == 5:
            k_cache, v_cache = kv_cache[0], kv_cache[1]
        elif kv_cache.ndim == 4:
            # BLHNC / TritonAttentionImpl: [B, H, N, 2*hs] -> ([B, N, H, hs], [B, N, H, hs])
            k_cache, v_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
        else:
            raise ValueError(f"Unsupported KV cache ndim={kv_cache.ndim}, shape={kv_cache.shape}")
        if k_cache.dtype != torch.float8_e5m2:
            k_cache = k_cache.view(torch.float8_e5m2)
            v_cache = v_cache.view(torch.float8_e5m2)
        return k_cache, v_cache

    _RING_BLOCK_SIZE = 256

    class _SelfManagedKVImpl:
        def __init__(self, fp8_mod, k_cache: torch.Tensor, v_cache: torch.Tensor):
            self._fp8_mod = fp8_mod
            self._k_cache = k_cache
            self._v_cache = v_cache

        def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
            if slot_mapping is None:
                return
            self._fp8_mod.store_kv_fp8_e5m2(
                key, value, self._k_cache, self._v_cache, slot_mapping, kv_layout="NHD"
            )

    class _SelfManagedAttnStub:
        def __init__(
            self,
            layer_name: str,
            fp8_mod,
            k_cache: torch.Tensor,
            v_cache: torch.Tensor,
        ):
            self.layer_name = layer_name
            self.kv_cache = (k_cache, v_cache)
            self.impl = _SelfManagedKVImpl(fp8_mod, k_cache, v_cache)

    class Qwen4DMTPAttention(nn.Module):
        def __init__(
            self,
            *,
            hidden_size: int,
            num_heads: int,
            num_kv_heads: int,
            rope_parameters: dict,
            max_position: int,
            head_dim: int,
            rms_norm_eps: float,
            sliding_window: int | None,
            ring_blocks_per_req: int,
            causal: bool,
            is_neox_style: bool,
            use_output_gate: bool,
            zero_centered_qk_norm: bool,
            cache_config: CacheConfig | None,
            quant_config: QuantizationConfig | None,
            q_len: int = 8,
            max_num_seqs: int = 64,
            prefix: str,
        ) -> None:
            super().__init__()
            self.layer_name = prefix
            self.hidden_size = hidden_size
            tp_size = get_tensor_model_parallel_world_size()
            self.total_num_heads = num_heads
            self.num_heads = num_heads // tp_size
            self.total_num_kv_heads = num_kv_heads
            self.num_kv_heads = max(1, num_kv_heads // tp_size)
            self.head_dim = head_dim
            self.q_size = self.num_heads * self.head_dim
            self.kv_size = self.num_kv_heads * self.head_dim
            self.scaling = self.head_dim**-0.5
            self.causal = causal
            self.sliding_window = sliding_window
            self.use_output_gate = use_output_gate
            self.zero_centered_qk_norm = zero_centered_qk_norm

            self.qkv_proj = QKVParallelLinear(
                hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
            if use_output_gate:
                self.output_gate_proj = ColumnParallelLinear(
                    hidden_size,
                    self.total_num_heads * self.head_dim,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.output_gate_proj",
                    return_bias=False,
                )
            else:
                self.output_gate_proj = None

            self.o_proj = RowParallelLinear(
                self.total_num_heads * self.head_dim,
                hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.o_proj",
            )
            self.rotary_emb = get_rope(
                self.head_dim,
                max_position=max_position,
                is_neox_style=is_neox_style,
                rope_parameters=rope_parameters,
            )
            self.sliding_window = sliding_window
            self._q_len = int(q_len)
            self._fp8_attn_mod = None
            self._use_fp8_e5m2_attn = False
            draft_cache_config = cache_config
            if (
                cache_config is not None
                and getattr(cache_config, "cache_dtype", "auto") == "fp8_e4m3"
                and os.environ.get("VLLM_HCU_QWEN4_DMTP_KV_DTYPE") == "fp8_e5m2"
            ):
                # Keep the target QSA main cache on fp8_e4m3 while giving
                # the DMTp draft FP8 attention its own fp8_e5m2 KV pages.
                import copy as _copy
                cache_config = _copy.copy(cache_config)
                cache_config.cache_dtype = "fp8_e5m2"
                draft_cache_config = cache_config
            if (
                cache_config is not None
                and getattr(cache_config, "cache_dtype", "auto") == "fp8_e5m2"
            ):
                fp8_mod = (
                    _get_dmtp_fp8_attn()
                    if (
                        self.num_heads == 16
                        and self.num_kv_heads == 2
                        and self.head_dim == 256
                        and not self.causal
                    )
                    else None
                )
                if fp8_mod is not None:
                    self._fp8_attn_mod = fp8_mod
                    self._use_fp8_e5m2_attn = True
                else:
                    import copy as _copy

                    draft_cache_config = _copy.copy(cache_config)
                    draft_cache_config.cache_dtype = os.environ.get(
                        "VLLM_HCU_QWEN4_DMTP_KV_DTYPE", "auto"
                    )
            self._use_self_managed_kv = (
                self._use_fp8_e5m2_attn
                and self._fp8_attn_mod is not None
                and sliding_window is not None
                and _allow_private_ring(cache_config)
            )
            self._ring_block_size = _RING_BLOCK_SIZE
            self._ring_blocks_per_req = ring_blocks_per_req
            self._self_k_cache: torch.Tensor | None = None
            self._self_v_cache: torch.Tensor | None = None
            self._bound_ring_bt: torch.Tensor | None = None
            self._bound_seq_lens: torch.Tensor | None = None
            self._bound_query_sm: torch.Tensor | None = None

            if self._use_self_managed_kv:
                # The allocation stride is shared, the attention window is per layer.
                dev = torch.device(f"cuda:{torch.cuda.current_device()}")
                num_ring_blocks = 1 + int(max_num_seqs) * self._ring_blocks_per_req
                self._self_k_cache = torch.zeros(
                    (num_ring_blocks, self._ring_block_size, self.num_kv_heads, self.head_dim),
                    dtype=torch.float8_e5m2,
                    device=dev,
                )
                self._self_v_cache = torch.zeros(
                    (num_ring_blocks, self._ring_block_size, self.num_kv_heads, self.head_dim),
                    dtype=torch.float8_e5m2,
                    device=dev,
                )
                self.attn = _SelfManagedAttnStub(
                    f"{prefix}.attn",
                    self._fp8_attn_mod,
                    self._self_k_cache,
                    self._self_v_cache,
                )
            else:
                use_full_attn_spec = (
                    self._use_fp8_e5m2_attn
                    and os.environ.get("VLLM_HCU_DMTP_FULL_ATTN_SPEC", "1") != "0"
                )
                attn_kv_sliding_window = (
                    None if use_full_attn_spec else sliding_window
                )
                self.attn = Attention(
                    self.num_heads,
                    self.head_dim,
                    self.scaling,
                    num_kv_heads=self.num_kv_heads,
                    cache_config=draft_cache_config,
                    quant_config=quant_config,
                    per_layer_sliding_window=attn_kv_sliding_window,
                    prefix=f"{prefix}.attn",
                )
                if self._use_fp8_e5m2_attn and self._fp8_attn_mod is not None:
                    _fp8_m = self._fp8_attn_mod
                    _hd = self.head_dim

                    def _fp8_e5m2_do_kv_cache_update(
                        layer, key, value, kv_cache, slot_mapping
                    ):
                        if kv_cache is None or kv_cache.numel() == 0:
                            return
                        kc, vc = _unpack_kv_cache_fp8_e5m2(kv_cache, _hd)
                        _fp8_m.store_kv_fp8_e5m2(
                            key, value, kc, vc, slot_mapping, kv_layout="NHD"
                        )

                    self.attn.impl.do_kv_cache_update = _fp8_e5m2_do_kv_cache_update
            norm_cls = GemmaRMSNorm if zero_centered_qk_norm else RMSNorm
            self.q_norm = norm_cls(self.head_dim, eps=rms_norm_eps)
            self.k_norm = norm_cls(self.head_dim, eps=rms_norm_eps)

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
        ) -> torch.Tensor:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q_shape, k_shape = q.shape, k.shape
            q = self.q_norm(
                q.view(*q_shape[:-1], q_shape[-1] // self.head_dim, self.head_dim)
            ).view(q_shape)
            k = self.k_norm(
                k.view(*k_shape[:-1], k_shape[-1] // self.head_dim, self.head_dim)
            ).view(k_shape)
            q, k = self.rotary_emb(positions, q, k)
            if self._use_self_managed_kv and self._fp8_attn_mod is not None:
                if (
                    self._bound_ring_bt is None
                    or self._bound_seq_lens is None
                    or self._bound_query_sm is None
                    or self._self_k_cache is None
                    or self._self_v_cache is None
                ):
                    attn_output = torch.zeros_like(q)
                else:
                    q_3d = q.view(-1, self.num_heads, self.head_dim)
                    k_3d = k.view(-1, self.num_kv_heads, self.head_dim)
                    v_3d = v.view(-1, self.num_kv_heads, self.head_dim)
                    n_tok = q_3d.shape[0]
                    n_req = n_tok // self._q_len
                    self._fp8_attn_mod.store_kv_fp8_e5m2(
                        k_3d,
                        v_3d,
                        self._self_k_cache,
                        self._self_v_cache,
                        self._bound_query_sm[:n_tok],
                        kv_layout="NHD",
                    )
                    ws = _get_dmtp_fp8_ws(self._fp8_attn_mod, q.device)
                    win = (
                        int(self.sliding_window)
                        if self.sliding_window is not None
                        else -1
                    )
                    attn_out_3d = self._fp8_attn_mod.dmtp_paged_attn_fp8_e5m2(
                        q_3d,
                        self._self_k_cache,
                        self._self_v_cache,
                        self._bound_ring_bt[:n_req],
                        self._bound_seq_lens[:n_req],
                        q_len=self._q_len,
                        window_size=win,
                        softmax_scale=self.scaling,
                        kv_layout="NHD",
                        workspace=ws,
                    )
                    attn_output = attn_out_3d.view(q_shape)
            elif self._use_fp8_e5m2_attn and self._fp8_attn_mod is not None:
                fc = get_forward_context()
                am = fc.attn_metadata
                if am is None:
                    attn_output = torch.zeros_like(q)
                else:
                    meta = am[self.attn.layer_name] if isinstance(am, dict) else am
                    kv_cache = self.attn.kv_cache
                    if isinstance(kv_cache, (list, tuple)):
                        kv_cache = kv_cache[fc.virtual_engine]
                    if kv_cache is None or kv_cache.numel() == 0:
                        attn_output = torch.zeros_like(q)
                    else:
                        kc, vc = _unpack_kv_cache_fp8_e5m2(kv_cache, self.head_dim)
                        sm = fc.slot_mapping
                        layer_sm = (
                            sm[self.attn.layer_name] if isinstance(sm, dict) else sm
                        )
                        q_3d = q.view(-1, self.num_heads, self.head_dim)
                        k_3d = k.view(-1, self.num_kv_heads, self.head_dim)
                        v_3d = v.view(-1, self.num_kv_heads, self.head_dim)
                        n_tok = q_3d.shape[0]
                        n_req = n_tok // self._q_len
                        if layer_sm is not None:
                            self._fp8_attn_mod.store_kv_fp8_e5m2(
                                k_3d,
                                v_3d,
                                kc,
                                vc,
                                layer_sm[:n_tok],
                                kv_layout="NHD",
                            )
                        ws = _get_dmtp_fp8_ws(self._fp8_attn_mod, q.device)
                        win = (
                            int(self.sliding_window)
                            if self.sliding_window is not None
                            else -1
                        )
                        attn_out_3d = self._fp8_attn_mod.dmtp_paged_attn_fp8_e5m2(
                            q_3d,
                            kc,
                            vc,
                            meta.block_table[:n_req],
                            meta.seq_lens[:n_req],
                            q_len=self._q_len,
                            window_size=win,
                            softmax_scale=self.scaling,
                            kv_layout="NHD",
                            workspace=ws,
                        )
                        attn_output = attn_out_3d.view(q_shape)
            else:
                attn_output = self.attn(q, k, v)
            if self.output_gate_proj is not None:
                gate = self.output_gate_proj(hidden_states)
                attn_output = attn_output * torch.sigmoid(gate)
            output, _ = self.o_proj(attn_output)
            return output

    class Qwen4DMTPDecoderLayer(nn.Module):
        def __init__(
            self,
            vllm_config: VllmConfig,
            *,
            config,
            layer_idx: int,
            sliding_window: int | None,
            ring_blocks_per_req: int,
            cache_config: CacheConfig | None = None,
            quant_config: QuantizationConfig | None = None,
            prefix: str = "",
        ) -> None:
            super().__init__()
            dc = config.dflash_config
            speculative_config = vllm_config.speculative_config
            assert speculative_config is not None

            hc_cfg = HyperConnectionConfig(
                hc_count=int(dc.get("hc_count", 4)),
                hidden_size=config.hidden_size,
                params_dtype=vllm_config.model_config.dtype,
                hc_lowrank=int(dc.get("hc_lowrank", 256)),
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=bool(dc.get("hc_per_branch_norm", True)),
            )
            self.attn_hc = GatedResidual(
                hc_cfg, use_combine=True, prefix=maybe_prefix(prefix, "attn_hc")
            )
            self.mlp_hc = GatedResidual(
                hc_cfg, use_combine=True, prefix=maybe_prefix(prefix, "mlp_hc")
            )

            conv_args = dict(
                hidden_size=config.hidden_size,
                taps=int(dc["conv_kernel_size"]),
                group_size=int(dc["conv_group_size"]),
                block_size=1 + speculative_config.num_speculative_tokens,
                params_dtype=vllm_config.model_config.dtype,
                quant_config=quant_config,
            )
            self.attention_conv = DFlashGroupedConv(
                **conv_args, prefix=maybe_prefix(prefix, "attention_conv")
            )
            self.mlp_conv = DFlashGroupedConv(
                **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")
            )

            causal = _dflash_layer_causal(config, layer_idx)

            rope_params = dict(getattr(config, "rope_parameters", None) or {})
            if not rope_params:
                rope_params = {
                    "rope_type": "default",
                    "rope_theta": getattr(config, "rope_theta", 10000000.0),
                    "partial_rotary_factor": float(
                        dc.get(
                            "partial_rotary_factor",
                            getattr(config, "partial_rotary_factor", 0.25),
                        )
                    ),
                }
                rs = getattr(config, "rope_scaling", None) or {}
                if "mrope_section" in rs:
                    rope_params["mrope_section"] = rs["mrope_section"]
                if "mrope_interleaved" in rs:
                    rope_params["mrope_interleaved"] = rs["mrope_interleaved"]

            zcg = dc.get("zero_centered_gamma", {}) or {}
            self.self_attn = Qwen4DMTPAttention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                rope_parameters=rope_params,
                max_position=config.max_position_embeddings,
                head_dim=config.head_dim,
                rms_norm_eps=config.rms_norm_eps,
                sliding_window=sliding_window,
                ring_blocks_per_req=ring_blocks_per_req,
                causal=causal,
                is_neox_style=bool(dc.get("rope_is_neox_style", True)),
                use_output_gate=bool(dc.get("use_attn_output_gate", True)),
                zero_centered_qk_norm=bool(zcg.get("block_norms", True)),
                cache_config=cache_config,
                quant_config=quant_config,
                q_len=1 + speculative_config.num_speculative_tokens,
                max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
                prefix=maybe_prefix(prefix, "self_attn"),
            )
            self.mlp = Qwen3MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "mlp"),
            )
            self.clip_mlp_output = dc.get("clip_mlp_output", None)

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor | None,
            prev_injection: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if prev_block_output is not None and prev_injection is not None:
                hidden_states, block_input, injection = self.attn_hc.combine_and_mix(
                    hidden_states, prev_block_output, prev_injection
                )
            else:
                hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)

            x, coeffs = self.attention_conv.prepare(block_input)
            x = self.self_attn(positions=positions, hidden_states=x)
            attn_out = self.attention_conv.finish(x, coeffs)

            hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
                hidden_states, attn_out, injection
            )
            x, coeffs = self.mlp_conv.prepare(block_input)
            x = self.mlp(x)
            mlp_out = self.mlp_conv.finish(x, coeffs)
            if self.clip_mlp_output is not None:
                lim = float(self.clip_mlp_output)
                mlp_out = mlp_out.clamp(min=-lim, max=lim)
            return hidden_states, mlp_out, injection

    class MTPPrefixConditioner(nn.Module):
        def __init__(
            self,
            hidden_size: int,
            rank: int,
            eps: float,
            zero_centered: bool,
            params_dtype: torch.dtype,
            prefix: str,
        ) -> None:
            super().__init__()
            norm_cls = GemmaRMSNorm if zero_centered else RMSNorm
            self.norm = norm_cls(hidden_size, eps=eps)
            self.down_proj = ReplicatedLinear(
                hidden_size,
                rank,
                bias=False,
                params_dtype=params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "down_proj"),
                return_bias=False,
            )
            self.proj = ReplicatedLinear(
                rank,
                hidden_size,
                bias=False,
                params_dtype=params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "proj"),
                return_bias=False,
            )

        def forward(self, h_mtp: torch.Tensor) -> torch.Tensor:
            return self.proj(self.down_proj(self.norm(h_mtp)))

    class Qwen4DMTPDFlash2Model(DFlashQwen3Model):
        def __init__(
            self,
            *,
            vllm_config: VllmConfig,
            start_layer_id: int = 0,
            prefix: str = "",
        ) -> None:
            nn.Module.__init__(self)
            self.do_not_compile = True
            speculative_config = vllm_config.speculative_config
            assert speculative_config is not None
            self.config = speculative_config.draft_model_config.hf_config
            self.vocab_size = self.config.vocab_size
            self.quant_config = get_draft_quant_config(vllm_config)
            dc = self.config.dflash_config
            self.use_aux_hidden_state = True
            self.hc_count = int(dc.get("hc_count", 4))
            self.input_embedding_scale = float(dc.get("input_embedding_scale", 1.0))

            current_vllm_config = get_current_vllm_config()

            self.embed_tokens = VocabParallelEmbedding(
                self.config.vocab_size,
                self.config.hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )
            self.mask_token_id = dc.get("mask_token_id", None)
            self.mask_embedding = nn.Parameter(
                torch.zeros(
                    self.config.hidden_size, dtype=vllm_config.model_config.dtype
                ),
                requires_grad=False,
            )
            self.has_separate_mask_embedding = False

            # Shift DFlash2 layer names by +1 (41..45) so Native MTP can own
            # layer 40 (model.layers.40.self_attn.attn) without static_forward_context collision.
            dflash_start_id = start_layer_id + 1
            full_ids = set(dc.get("full_attention_layer_ids", []))
            windows = _draft_windows([
                None if i in full_ids else _resolve_layer_attention(self.config, i)[0]
                for i in range(self.config.num_hidden_layers)
            ])
            ring_blocks = _ring_blocks_per_req(windows, _RING_BLOCK_SIZE)
            self.layers = nn.ModuleList(
                [
                    Qwen4DMTPDecoderLayer(
                        current_vllm_config,
                        config=self.config,
                        layer_idx=layer_idx,
                        sliding_window=windows[layer_idx],
                        ring_blocks_per_req=ring_blocks,
                        cache_config=current_vllm_config.cache_config,
                        quant_config=self.quant_config,
                        prefix=maybe_prefix(
                            prefix, f"layers.{layer_idx + dflash_start_id}"
                        ),
                    )
                    for layer_idx in range(self.config.num_hidden_layers)
                ]
            )
            self.fc = ReplicatedLinear(
                input_size=int(dc.get("fc_in_features", _get_dflash_fc_input_size(vllm_config))),
                output_size=self.config.hidden_size,
                bias=False,
                params_dtype=vllm_config.model_config.dtype,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "fc"),
                return_bias=False,
            )
            zcg = dc.get("zero_centered_gamma", {}) or {}
            self._hidden_norm_zero_centered = bool(zcg.get("hidden_norm", True))
            self._qk_norm_zero_centered = bool(zcg.get("block_norms", True))
            self.hidden_norm = (
                GemmaRMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
                if self._hidden_norm_zero_centered
                else RMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
            )
            hc_cfg = HyperConnectionConfig(
                hc_count=self.hc_count,
                hidden_size=self.config.hidden_size,
                params_dtype=vllm_config.model_config.dtype,
                hc_lowrank=int(dc.get("hc_lowrank", 256)),
                rms_norm_eps=self.config.rms_norm_eps,
                hc_per_branch_norm=bool(dc.get("hc_per_branch_norm", True)),
            )
            self.hc_mixer = GatedResidual(
                hc_cfg, use_combine=False, prefix=maybe_prefix(prefix, "hc_mixer")
            )
            with set_model_tag("dflash2_candidate_selector"):
                self.candidate_selector = CandidateSelector(
                    hidden_size=self.config.hidden_size,
                    vocab_size=self.config.vocab_size,
                    rank=int(dc["selector_rank"]),
                    top_k=int(dc["selector_top_k"]),
                    params_dtype=vllm_config.model_config.dtype,
                    prefix=maybe_prefix(prefix, "candidate_selector"),
                )
            self.mtp_prefix_conditioner = MTPPrefixConditioner(
                hidden_size=self.config.hidden_size,
                rank=int(dc.get("mtp_t1_residual_rank", 256)),
                eps=float(dc.get("mtp_t1_residual_eps", 1e-6)),
                zero_centered=bool(dc.get("mtp_t1_residual_norm_zero_centered_gamma", False)),
                params_dtype=vllm_config.model_config.dtype,
                prefix=maybe_prefix(prefix, "mtp_prefix_conditioner"),
            )

        def _build_fused_kv_buffers(self) -> None:
            super()._build_fused_kv_buffers()
            # Account for zero-centered gamma (1 + weight) in ops.rms_norm!
            if self._hidden_norm_zero_centered:
                self._hidden_norm_weight = (
                    self.hidden_norm.weight.detach() + 1.0
                ).contiguous()
            if self._qk_norm_zero_centered:
                self._k_norm_weights = (self._k_norm_weights + 1.0).contiguous()

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            input_embeds: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if input_embeds is None:
                safe_input_ids = input_ids.clamp(0, self.config.vocab_size - 1)
                input_embeds = self.embed_input_ids(safe_input_ids) * self.input_embedding_scale
            hidden_states = input_embeds.repeat(1, self.hc_count)
            block_output = None
            injection = None
            for layer in self.layers:
                hidden_states, block_output, injection = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    prev_block_output=block_output,
                    prev_injection=injection,
                )
            _, sample_hidden_states, _ = self.hc_mixer.combine_and_mix(
                hidden_states, block_output, injection
            )
            return sample_hidden_states

    class Qwen4DMTPDFlash2ForCausalLM(DFlashQwen3ForCausalLM):
        model_cls = Qwen4DMTPDFlash2Model
        packed_modules_mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "gate_up_proj": ["gate_proj", "up_proj"],
            "input_mix_weight_down_block_inject": [
                "input_mix_weight_down",
                "block_inject_weight",
                "_input_mix_padding",
            ],
        }

        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            dc = self.config.dflash_config
            softcap = float(dc.get("final_logit_softcapping") or 0.0)
            self.candidate_logits_processor = LogitsProcessor(
                vllm_config.model_config.get_vocab_size(),
                scale=float(dc.get("output_multiplier", 1.0)),
                soft_cap=softcap if softcap > 0 else None,
            )

        def get_draft_kv_cache_layer_names(self) -> list[str]:
            return [
                layer.self_attn.attn.layer_name
                for layer in self.model.layers
                if not getattr(layer.self_attn, "_use_self_managed_kv", False)
            ]

        def get_draft_attn_causal(self) -> list[bool]:
            return [
                layer.self_attn.causal
                for layer in self.model.layers
                if not getattr(layer.self_attn, "_use_self_managed_kv", False)
            ]

        def compute_candidates(
            self, hidden_states: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return self.candidate_logits_processor.get_top_k_tokens(
                self.lm_head, hidden_states, self.model.candidate_selector.top_k
            )

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
            # Map checkpoint keys to Qwen4DMTPDFlash2ForCausalLM parameter paths.
            # Notice hc_mixer has use_combine=False so it keeps input_mix_weight_down,
            # while attn_hc/mlp_hc use merged input_mix_weight_down_block_inject.
            params_dict = dict(self.named_parameters())
            loaded_params: set[str] = set()

            qkv_shards = {"q_proj": "q", "k_proj": "k", "v_proj": "v"}
            mlp_shards = {"gate_proj": 0, "up_proj": 1}

            for raw_name, loaded_weight in weights:
                name = raw_name if raw_name.startswith("model.") else f"model.{raw_name}"

                # 1) QKV projection
                matched = False
                for src, shard_id in qkv_shards.items():
                    if f".{src}." in name:
                        target_name = name.replace(f".{src}.", ".qkv_proj.")
                        param = params_dict[target_name]
                        param.weight_loader(param, loaded_weight, shard_id)
                        loaded_params.add(target_name)
                        matched = True
                        break
                if matched:
                    continue

                # 2) Gate/Up MLP projection
                for src, shard_id in mlp_shards.items():
                    if f".{src}." in name:
                        target_name = name.replace(f".{src}.", ".gate_up_proj.")
                        param = params_dict[target_name]
                        param.weight_loader(param, loaded_weight, shard_id)
                        loaded_params.add(target_name)
                        matched = True
                        break
                if matched:
                    continue

                # 3) Merged HC down + block_inject on attn_hc / mlp_hc (not hc_mixer)
                if ".hc_mixer." not in name and (
                    ".input_mix_weight_down." in name or ".block_inject_weight." in name
                ):
                    shard_id = 0 if ".input_mix_weight_down." in name else 1
                    target_name = name.replace(
                        ".input_mix_weight_down.",
                        ".input_mix_weight_down_block_inject.",
                    ).replace(
                        ".block_inject_weight.",
                        ".input_mix_weight_down_block_inject.",
                    )
                    param = params_dict[target_name]
                    param.weight_loader(param, loaded_weight, shard_id)
                    loaded_params.add(target_name)
                    continue

                # 4) Direct parameter copy
                if name in params_dict:
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", None)
                    if weight_loader is not None:
                        weight_loader(param, loaded_weight)
                    else:
                        param.data.copy_(loaded_weight)
                    loaded_params.add(name)
                else:
                    logger.warning("Qwen4 DMTP: unexpected weight key %s", raw_name)

            # Zero-fill padding rows on merged HC weights
            for pname, param in params_dict.items():
                if pname.endswith("input_mix_weight_down_block_inject.weight"):
                    # Last pad_size rows (256+4=260 -> padded to 272 => 12 rows)
                    if param.shape[0] > 260:
                        param.data[260:].zero_()

            # Mark shared/optional parameters not stored in draft checkpoint
            for opt_name in (
                "model.mask_embedding",
                "model.embed_tokens.weight",
                "lm_head.weight",
            ):
                if opt_name in params_dict:
                    loaded_params.add(opt_name)

            self.model._build_fused_kv_buffers()
            logger.info(
                "Qwen4 DMTP loaded %d parameter tensors successfully.",
                len(loaded_params),
            )
            return loaded_params

    return Qwen4DMTPDFlash2ForCausalLM


def _patch_dflash2_model_and_speculator() -> None:
    from vllm.model_executor.models import qwen3_dflash2
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_spec

    if getattr(qwen3_dflash2, "_hcu_qwen4_dmtp_patched", False):
        return

    # 1) Dispatch Qwen4DMTPDFlash2ForCausalLM via a real subclass so
    # issubclass(model_class, SupportsQuant) works seamlessly.
    orig_cls = qwen3_dflash2.DFlash2Qwen3ForCausalLM

    class _DFlash2DispatchProxy(orig_cls):
        def __new__(cls, *args, vllm_config=None, prefix="", **kwargs):
            if (
                vllm_config is not None
                and vllm_config.speculative_config is not None
                and vllm_config.speculative_config.draft_model_config is not None
                and _is_qwen4_dmtp_draft_config(
                    vllm_config.speculative_config.draft_model_config.hf_config
                )
            ):
                dmtp_cls = _build_qwen4_dmtp_draft_classes()
                return dmtp_cls(vllm_config=vllm_config, prefix=prefix)
            return super().__new__(orig_cls)

    _DFlash2DispatchProxy.__name__ = orig_cls.__name__
    _DFlash2DispatchProxy.__qualname__ = orig_cls.__qualname__
    qwen3_dflash2.DFlash2Qwen3ForCausalLM = _DFlash2DispatchProxy  # type: ignore[assignment]
    qwen3_dflash2.EntryClass = _DFlash2DispatchProxy  # type: ignore[assignment]
    qwen3_dflash2._hcu_qwen4_dmtp_patched = True

    # 2) Dispatch Qwen4DMTPSpeculator (Stage 1 Native MTP -> T1 + h_MTP ->
    # mtp_prefix_conditioner at slot 1 -> Stage 2 DFlash2 -> T2..T7)
    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as dflash2_spec

    orig_dflash2_cls = dflash2_spec.DFlash2Speculator

    class Qwen4DMTPSpeculator(orig_dflash2_cls):
        _speculator_name = "Qwen4DMTP"

        def __init__(self, vllm_config, device):
            import copy as _copy

            from vllm.config import SpeculativeConfig
            from vllm.v1.worker.gpu import model_runner
            from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
                CandidateSampler,
            )
            from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

            from .qwen4_dmtp_ops import install_bounded_cow

            spec_cfg = vllm_config.speculative_config
            dc = getattr(spec_cfg.draft_model_config.hf_config, "dflash_config", None)
            restored = False
            if isinstance(dc, dict) and dc.get("sample_from_anchor"):
                dc["sample_from_anchor"] = False
                restored = True
            try:
                super().__init__(vllm_config, device)
            finally:
                if restored and isinstance(dc, dict):
                    dc["sample_from_anchor"] = True

            if qwen4_optional_ops_enabled():
                install_bounded_cow(model_runner, Qwen4DMTPSpeculator)
            self._dc = dc or {}
            full_scored_slots = list(
                self._dc.get("scored_query_slots", [1, 2, 3, 4, 5, 6])
            )
            self._mtp_slot = int(self._dc.get("mtp_t1_input_slot", 1))
            # Support flexible num_speculative_tokens k in [2..7]:
            # Stage 1 Native MTP predicts T1 (1 token), Stage 2 DFlash2 predicts
            # the remaining (k - 1) tokens from the first (k - 1) scored slots.
            want_dflash_steps = max(1, self.num_speculative_steps - 1)
            self._scored_slots = full_scored_slots[:want_dflash_steps]
            self._num_dflash_steps = len(self._scored_slots)
            self._slot_idx_tensor = torch.tensor(
                self._scored_slots, dtype=torch.long, device=device
            )
            self.dflash_candidate_sampler = CandidateSampler(
                self.max_num_reqs, self._num_dflash_steps, self.top_k, device
            )
            self._dflash_draft_tokens = torch.zeros(
                self.max_num_reqs,
                self._num_dflash_steps,
                dtype=torch.int32,
                device=device,
            )
            # Fixed-address staging buffers for FULL CUDA Graph capture/replay
            self._stage1_t1_buf = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=device
            )
            self._stage1_h_mtp_buf = torch.zeros(
                self.max_num_reqs,
                self.hidden_size,
                dtype=self.dtype,
                device=device,
            )

            # Build 1-step Native MTP helper using the target checkpoint's MTP layer.
            mtp_vllm_config = _copy.copy(vllm_config)
            mtp_spec_cfg = SpeculativeConfig(
                target_model_config=vllm_config.model_config,
                target_parallel_config=vllm_config.parallel_config,
                method="mtp",
                num_speculative_tokens=1,
            )
            mtp_vllm_config.speculative_config = mtp_spec_cfg
            self.mtp_helper = MTPSpeculator(mtp_vllm_config, device)
            # Capture h_MTP into fixed-address buffer right before MTP samples T1
            # so both eager and FULL CUDA Graph replays populate _stage1_h_mtp_buf.
            orig_sample_draft = self.mtp_helper.sample_draft

            def _capture_sample_draft(sample_hidden_states, *a, **kw):
                n = min(sample_hidden_states.shape[0], self._stage1_h_mtp_buf.shape[0])
                self._stage1_h_mtp_buf[:n].copy_(sample_hidden_states[:n])
                return orig_sample_draft(sample_hidden_states, *a, **kw)

            self.mtp_helper.sample_draft = _capture_sample_draft
            self._target_inner = None

        def load_model(self, target_model: nn.Module) -> None:
            from vllm.distributed.parallel_state import get_pp_group

            target_lm = (
                target_model.get_language_model()
                if hasattr(target_model, "get_language_model")
                else target_model
            )
            target_inner = target_lm.model
            self._target_inner = target_inner

            # Allocate _mtp_hidden_buffer on target Qwen4ExpModel so every target
            # forward retains the pre-final-mixer multi-stream hidden state.
            if (
                getattr(target_inner, "_mtp_hidden_buffer", None) is None
                and get_pp_group().is_last_rank
            ):
                cfg = target_inner.config
                target_inner._mtp_hidden_buffer = torch.empty(
                    self.vllm_config.scheduler_config.max_num_batched_tokens,
                    cfg.hc_count * cfg.hidden_size,
                    dtype=self.vllm_config.model_config.dtype,
                    device=self.device,
                )

            # 1) Load DFlash2 draft model & record ONLY its vLLM-managed attention layers
            super().load_model(target_model)
            dflash_layers = set(self.draft_attn_layer_names)
            self._self_managed_layers = [
                layer.self_attn
                for layer in self.model.model.layers
                if getattr(layer.self_attn, "_use_self_managed_kv", False)
            ]
            self._has_self_managed_kv = len(self._self_managed_layers) > 0
            self._all_self_managed_kv = (
                self._has_self_managed_kv
                and len(self._self_managed_layers) == len(self.model.model.layers)
            )
            if self._all_self_managed_kv:
                dflash_layers = set()

            # 2) Load Native MTP 1-layer draft model & record ONLY its 1 QSA layer
            self.mtp_helper.load_model(target_model)
            self.mtp_helper.draft_attn_layer_names = (
                set(self.mtp_helper.draft_attn_layer_names) - dflash_layers
            )
            self.draft_attn_layer_names = dflash_layers
            logger.info(
                "Qwen4 DMTP Stage 1 (Native MTP: %d attn layers) + "
                "Stage 2 (DFlash2: %d vLLM-KV layers, %d self-managed ring KV layers) loaded.",
                len(self.mtp_helper.draft_attn_layer_names),
                len(self.draft_attn_layer_names),
                len(self._self_managed_layers),
            )

        def set_attn(
            self,
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        ) -> None:
            from vllm.v1.attention.backends.utils import PAD_SLOT_ID

            if not self._all_self_managed_kv:
                super().set_attn(
                    model_state,
                    kv_cache_config,
                    block_tables,
                    target_input_buffers,
                    target_attn_groups,
                )
            else:
                self.model_state = model_state
                self.kv_cache_config = kv_cache_config
                self.block_tables = block_tables
                self.target_input_buffers = target_input_buffers
                self.target_attn_groups = target_attn_groups
                self.attn_groups = [[] for _ in kv_cache_config.kv_cache_groups]
                self.supports_decode_metadata_update = True
                self.draft_kv_cache_group_ids = []
                self.draft_kv_cache_group_id = -1
                self._layer_group_idx = None
                self._group_causal = False
                self._context_slot_mappings = torch.full(
                    (1, self.max_num_tokens),
                    PAD_SLOT_ID,
                    dtype=torch.int64,
                    device=self.device,
                )

            if self._has_self_managed_kv:
                first_attn = self._self_managed_layers[0]
                bs = first_attn._ring_block_size
                bpr = first_attn._ring_blocks_per_req
                if any(
                    (sa._ring_block_size, sa._ring_blocks_per_req) != (bs, bpr)
                    for sa in self._self_managed_layers
                ):
                    raise ValueError("DMTP ring layers must share one page-table stride")
                self._ring_block_size = bs
                self._ring_blocks_per_req = bpr
                self._ring_capacity = bs * bpr * self.dcp_size
                max_ring_blocks = (self.max_model_len + bs - 1) // bs + 2
                self._ring_bt_by_state = _ring_page_table(
                    self.max_num_reqs, max_ring_blocks, bpr, self.device
                )
                self._active_ring_bt = self._ring_bt_by_state.clone()
                self._ring_context_sm = torch.full(
                    (self.max_num_tokens,),
                    PAD_SLOT_ID,
                    dtype=torch.int64,
                    device=self.device,
                )
                self._ring_query_sm = torch.full(
                    (self.max_num_tokens,),
                    PAD_SLOT_ID,
                    dtype=torch.int64,
                    device=self.device,
                )
                for sa in self._self_managed_layers:
                    sa._bound_ring_bt = self._active_ring_bt
                    sa._bound_seq_lens = self.input_buffers.seq_lens
                    sa._bound_query_sm = self._ring_query_sm
                logger.info(
                    "Qwen4 DMTP self-managed ring KV bound: %d layers, block_size=%d, "
                    "blocks/req=%d, max_reqs=%d (total %.2f GiB outside vLLM KV pool).",
                    len(self._self_managed_layers),
                    bs,
                    bpr,
                    self.max_num_reqs,
                    len(self._self_managed_layers)
                    * 2
                    * (1 + self.max_num_reqs * bpr)
                    * bs
                    * first_attn.num_kv_heads
                    * first_attn.head_dim
                    / (1024**3),
                )

            self.mtp_helper.set_attn(
                model_state,
                kv_cache_config,
                block_tables,
                target_input_buffers,
                target_attn_groups,
            )

        def init_cudagraph_manager(self, cudagraph_mode) -> None:
            if self._all_self_managed_kv:
                from vllm.config.compilation import CUDAGraphMode
                from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import (
                    DFlashCudaGraphManager,
                )

                cg_mode = (
                    CUDAGraphMode.FULL_DECODE_ONLY
                    if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
                    else CUDAGraphMode.NONE
                )
                self.query_cudagraph_manager = DFlashCudaGraphManager(
                    self.vllm_config,
                    self.device,
                    cg_mode,
                    decode_query_len=self.num_query_per_req,
                )
            else:
                super().init_cudagraph_manager(cudagraph_mode)
            self.mtp_helper.init_cudagraph_manager(cudagraph_mode)

        def capture(self) -> None:
            self.mtp_helper.capture()
            if self._has_self_managed_kv:
                from vllm.v1.attention.backends.utils import PAD_SLOT_ID

                self._ring_context_sm.fill_(PAD_SLOT_ID)
                self._ring_query_sm.fill_(PAD_SLOT_ID)
                self._active_ring_bt.copy_(self._ring_bt_by_state)
            super().capture()

        def _precompute_context_kv(
            self, start: int, end: int, dummy_run: bool = False
        ) -> None:
            if not self._has_self_managed_kv:
                super()._precompute_context_kv(start, end, dummy_run)
                return
            if dummy_run:
                context_slots = None
            else:
                context_slots = []
                vllm_idx = 0
                for layer in self.model.model.layers:
                    if getattr(layer.self_attn, "_use_self_managed_kv", False):
                        context_slots.append(self._ring_context_sm[start:end])
                    else:
                        gidx = (
                            self._layer_group_idx[vllm_idx]
                            if self._layer_group_idx is not None
                            else 0
                        )
                        context_slots.append(self._context_slot_mappings[gidx][start:end])
                        vllm_idx += 1
            self.model.precompute_and_store_context_kv(
                self.hidden_states[start:end],
                self.context_positions[start:end],
                context_slots,
            )

        def _prepare_graph_replay(
            self,
            input_batch,
            num_graph_reqs: int,
            last_hidden_states,
            aux_hidden_states,
            num_rejected,
            dummy_run: bool,
        ) -> None:
            if self._has_self_managed_kv:
                from vllm.v1.attention.backends.utils import PAD_SLOT_ID

                num_reqs = input_batch.num_reqs
                num_target_tokens = input_batch.num_tokens
                num_context = self._num_graph_context_tokens(num_graph_reqs)
                num_query_tokens = num_reqs * self.num_query_per_req
                num_query_padded = num_graph_reqs * self.num_query_per_req
                if dummy_run:
                    self._ring_context_sm[:num_context].fill_(PAD_SLOT_ID)
                    self._ring_query_sm[:num_query_padded].fill_(PAD_SLOT_ID)
                else:
                    if num_target_tokens < num_context:
                        self._ring_context_sm[num_target_tokens:num_context].fill_(
                            PAD_SLOT_ID
                        )
                    if num_query_tokens < num_query_padded:
                        self._ring_query_sm[num_query_tokens:num_query_padded].fill_(
                            PAD_SLOT_ID
                        )
                if num_reqs < num_graph_reqs:
                    self.input_buffers.seq_lens[num_reqs:num_graph_reqs].fill_(
                        self.num_query_per_req
                    )
            super()._prepare_graph_replay(
                input_batch,
                num_graph_reqs,
                last_hidden_states,
                aux_hidden_states,
                num_rejected,
                dummy_run,
            )

        def propose(
            self,
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state=None,
            dummy_run=False,
            skip_attn_for_dummy_run=False,
            mm_inputs=None,
            is_profile=False,
            num_speculative_tokens=None,
        ) -> torch.Tensor:
            num_reqs = input_batch.num_reqs
            if dummy_run and dp_sync_state is not None:
                num_reqs = min(num_reqs, dp_sync_state.num_reqs)

            # Stage 1: Native MTP (1 step) -> T1 + h_MTP (written into _stage1_h_mtp_buf)
            # Match last_hidden_states.shape[0] (padded token count under CUDA Graph).
            num_mtp_hidden_rows = last_hidden_states.shape[0]
            mtp_target_hidden = (
                self._target_inner._mtp_hidden_buffer[:num_mtp_hidden_rows]
                if self._target_inner is not None
                and getattr(self._target_inner, "_mtp_hidden_buffer", None) is not None
                else last_hidden_states
            )
            mtp_draft = self.mtp_helper.propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                mtp_target_hidden,
                None,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=None,
                is_profile=is_profile,
                num_speculative_tokens=1 if num_speculative_tokens != 0 else 0,
            )
            if num_reqs > 0:
                self._stage1_t1_buf[:num_reqs].copy_(mtp_draft[:num_reqs, 0])
                self._stage1_t1_buf[:num_reqs].clamp_(
                    0, self.model.model.config.vocab_size - 1
                )

            # Prepare self-managed ring KV slots for the 4 sliding-window layers
            if self._has_self_managed_kv and not (dummy_run and skip_attn_for_dummy_run):
                from vllm.v1.attention.backends.utils import PAD_SLOT_ID

                if num_reqs > 0 and not dummy_run:
                    safe_idx = input_batch.idx_mapping[:num_reqs].clamp(
                        0, self.max_num_reqs - 1
                    )
                    torch.index_select(
                        self._ring_bt_by_state,
                        0,
                        safe_idx,
                        out=self._active_ring_bt[:num_reqs],
                    )
                dflash_spec.prepare_dflash_inputs(
                    self.input_buffers,
                    self._ring_query_sm,
                    self.context_positions,
                    self._ring_context_sm,
                    self.sample_indices,
                    self.sample_pos,
                    self.sample_idx_mapping,
                    self.temperature,
                    self.seeds,
                    input_batch,
                    num_sampled,
                    num_rejected,
                    last_sampled,
                    next_prefill_tokens,
                    temperature,
                    seeds,
                    self._active_ring_bt,
                    self._ring_block_size,
                    self.block_tables.cp_rank,
                    self.dcp_size,
                    self.block_tables.cp_interleave,
                    self.parallel_drafting_token_id,
                    self.num_query_per_req,
                    self.num_speculative_steps,
                    self.max_num_reqs,
                    self.max_num_tokens,
                    self.max_model_len,
                    self.sample_from_anchor,
                    num_reqs,
                )
                if dummy_run:
                    self._ring_query_sm[: num_reqs * self.num_query_per_req].fill_(
                        PAD_SLOT_ID
                    )
                    self._ring_context_sm[: input_batch.num_tokens].fill_(PAD_SLOT_ID)
                elif (
                    input_batch.num_tokens > self._ring_capacity
                    and input_batch.num_scheduled_tokens[:num_reqs].max(initial=0)
                    > self._ring_capacity
                ):
                    # FULL stores the tail before replaying the prefix. Remove
                    # stale aliases before either write, including eager batches.
                    _mask_ring_overwrites(
                        self._ring_context_sm[:input_batch.num_tokens],
                        input_batch.query_start_loc[:num_reqs + 1],
                        num_rejected,
                        self._ring_capacity,
                        PAD_SLOT_ID,
                    )

            # Stage 2: DFlash2 conditioned on [A, T1 + cond(h_MTP), MASK x 6]
            if self._all_self_managed_kv:
                from vllm.config.compilation import CUDAGraphMode
                from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp

                num_target_tokens = input_batch.num_tokens
                num_query_tokens = num_reqs * self.num_query_per_req
                max_seq_len = (
                    input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
                )
                self.draft_max_seq_len = min(
                    max_seq_len + self.num_query_per_req, self.max_model_len
                )
                if dummy_run and skip_attn_for_dummy_run:
                    self._store_hidden_states(
                        num_target_tokens, last_hidden_states, aux_hidden_states
                    )
                    self.prepare_context_anchor(
                        num_reqs, input_batch.query_start_loc, num_rejected
                    )
                    self.model.precompute_and_store_context_kv(
                        self.hidden_states[:num_target_tokens],
                        self.context_positions[:num_target_tokens],
                    )
                    self._prepare_eplb_forward(num_query_tokens)
                    self._generate_draft(
                        num_reqs,
                        num_query_tokens,
                        attn_metadata=None,
                        slot_mappings=None,
                        num_tokens_across_dp=None,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    )
                    return self.draft_tokens[:num_reqs]

                if num_speculative_tokens == 0:
                    self._store_hidden_states(
                        num_target_tokens, last_hidden_states, aux_hidden_states
                    )
                    self._precompute_context_kv(0, num_target_tokens, dummy_run)
                    return self.draft_tokens[:num_reqs]

                batch_sync, num_batch_tokens = (
                    self._build_uniform_batch_dp_sync(
                        dp_sync_state, num_reqs, self.num_query_per_req
                    )
                    if dp_sync_state is not None
                    else (None, num_query_tokens)
                )
                batch_desc, batch_sync = dispatch_cg_and_sync_dp(
                    self.query_cudagraph_manager,
                    num_reqs,
                    num_batch_tokens,
                    uniform_token_count=self.num_query_per_req,
                    dp_size=self.dp_size,
                    dp_rank=self.dp_rank,
                    need_eager=is_profile,
                    dp_sync_state=batch_sync,
                )
                num_tokens_padded = batch_desc.num_tokens
                num_tokens_across_dp = (
                    batch_sync.num_tokens_across_dp if batch_sync is not None else None
                )
                if batch_desc.cg_mode == CUDAGraphMode.FULL:
                    assert batch_desc.num_reqs is not None
                    self._prepare_graph_replay(
                        input_batch,
                        batch_desc.num_reqs,
                        last_hidden_states,
                        aux_hidden_states,
                        num_rejected,
                        dummy_run,
                    )
                    self._prepare_eplb_forward(num_query_tokens)
                    assert self.query_cudagraph_manager is not None
                    self.query_cudagraph_manager.run_fullgraph(batch_desc)
                else:
                    self._store_hidden_states(
                        num_target_tokens, last_hidden_states, aux_hidden_states
                    )
                    self.prepare_context_anchor(
                        num_reqs, input_batch.query_start_loc, num_rejected
                    )
                    self._precompute_context_kv(0, num_target_tokens, dummy_run)
                    self._prepare_eplb_forward(num_query_tokens)
                    self._generate_draft(
                        num_reqs,
                        num_tokens_padded,
                        {},
                        None,
                        num_tokens_across_dp=num_tokens_across_dp,
                        cudagraph_runtime_mode=batch_desc.cg_mode,
                    )
                return self.draft_tokens[:num_reqs]

            return super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )

        @torch.inference_mode()
        def _run_model(
            self,
            num_tokens: int,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        ) -> torch.Tensor:
            from vllm.forward_context import set_forward_context

            qpr = self.num_query_per_req
            n_reqs = num_tokens // qpr
            input_ids = self.input_buffers.input_ids[:num_tokens]
            positions = self.input_buffers.positions[:num_tokens]

            # Overwrite slot 1 (mtp_t1_input_slot) with T1 from fixed buffer
            if n_reqs > 0:
                input_ids[self._mtp_slot : n_reqs * qpr : qpr].copy_(
                    self._stage1_t1_buf[:n_reqs]
                )

            # Guard against out-of-range / invalid token IDs (e.g. -1 during
            # DP dummy_run or chunked prefill) before GPU embedding lookup.
            input_ids.clamp_(0, self.model.model.config.vocab_size - 1)

            inputs_embeds = (
                self.model.embed_input_ids(input_ids)
                * self.model.model.input_embedding_scale
            )

            # Inject W_up W_down RMSNorm(h_MTP) into slot 1 embedding ONLY
            if n_reqs > 0:
                cond = self.model.model.mtp_prefix_conditioner(
                    self._stage1_h_mtp_buf[:n_reqs]
                )
                inputs_embeds[self._mtp_slot : n_reqs * qpr : qpr] = (
                    inputs_embeds[self._mtp_slot : n_reqs * qpr : qpr] + cond
                )

            with set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                slot_mapping=slot_mappings,
            ):
                last_hidden_states = self.model(
                    input_ids=None,
                    positions=positions,
                    inputs_embeds=inputs_embeds,
                )
            return last_hidden_states

        def _generate_draft(
            self,
            num_reqs: int,
            num_tokens_padded: int,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode=None,
        ) -> None:
            from vllm.config import CUDAGraphMode

            if cudagraph_runtime_mode is None:
                cudagraph_runtime_mode = CUDAGraphMode.NONE
            last_hidden_states = self._run_model(
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            qpr = self.num_query_per_req
            # Extract scored_query_slots [1, 2, 3, 4, 5, 6] -> predicts T2..T7
            hidden_states = (
                last_hidden_states[: num_reqs * qpr]
                .view(num_reqs, qpr, -1)
                .index_select(1, self._slot_idx_tensor)
            )
            candidate_ids, unary_logits = self.model.compute_candidates(
                hidden_states.flatten(0, 1)
            )
            candidate_ids = candidate_ids.view(
                num_reqs, self._num_dflash_steps, self.top_k
            )
            unary_logits = unary_logits.view_as(candidate_ids)

            # Predecessor anchor for T2..T7 is T1 (slot 1)!
            anchor_ids = self._stage1_t1_buf[:num_reqs]
            scores = self.model.model.candidate_selector(
                candidate_ids, unary_logits, hidden_states, anchor_ids
            )

            # Slice sample_pos & sample_idx_mapping for positions 1..6 (6 steps)
            pos_6 = (
                self.sample_pos[: num_reqs * self.num_speculative_steps]
                .view(num_reqs, self.num_speculative_steps)[:, 1 : 1 + self._num_dflash_steps]
                .reshape(-1)
            )
            idx_6 = (
                self.sample_idx_mapping[: num_reqs * self.num_speculative_steps]
                .view(num_reqs, self.num_speculative_steps)[:, 1 : 1 + self._num_dflash_steps]
                .reshape(-1)
            )
            self.dflash_candidate_sampler.sample(
                candidate_ids,
                scores,
                num_reqs,
                pos_6,
                idx_6,
                self.temperature,
                self.seeds,
                self._dflash_draft_tokens,
                None,
                self.use_fp64_gumbel,
            )

            # Combine Stage 1 T1 + Stage 2 T2..T7 into self.draft_tokens[:num_reqs, 0:7]
            self.draft_tokens[:num_reqs, 0].copy_(self._stage1_t1_buf[:num_reqs])
            self.draft_tokens[:num_reqs, 1 : 1 + self._num_dflash_steps].copy_(
                self._dflash_draft_tokens[:num_reqs]
            )

    class _DFlash2SpeculatorProxy(orig_dflash2_cls):
        def __new__(cls, vllm_config, device):
            spec_cfg = vllm_config.speculative_config
            if (
                spec_cfg is not None
                and spec_cfg.draft_model_config is not None
                and _is_qwen4_dmtp_draft_config(spec_cfg.draft_model_config.hf_config)
            ):
                return Qwen4DMTPSpeculator(vllm_config, device)
            return super().__new__(orig_dflash2_cls)

    dflash2_spec.DFlash2Speculator = _DFlash2SpeculatorProxy  # type: ignore[assignment]


def install_qwen4_dmtp() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    if os.environ.get("VLLM_HCU_QWEN4_DMTP", "1") == "0":
        return
    _patch_dmtp_prefix_dependency()
    _patch_qwen4_config_verification()
    _patch_qwen4_target_aux_hidden_states()
    _patch_dflash2_model_and_speculator()
    _INSTALLED = True
    logger.info("Qwen4 DMTP (DFlash2 + HC) plugin support installed.")
