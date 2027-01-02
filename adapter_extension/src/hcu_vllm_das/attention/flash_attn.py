"""HCU vendor varlen FlashAttention through vLLM's public backend API."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from inspect import signature
import sys
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.v1.attention.backend import AttentionImpl
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionMetadata,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

if TYPE_CHECKING:
    from .prefill_gather import GatherOffsets

_FA4_ONLY_ARGUMENTS = ("dynamic_causal", "mask_mod", "aux_tensors")
_E5M2_KV_CACHE_DTYPE = "fp8_e5m2"
_E4M3_KV_CACHE_DTYPE = "fp8_e4m3"
_ENCODER_KV_ERROR = "encoder attention does not support quantized KV"
_KERNEL_BLOCK_SIZE = 64
_VARLEN_KV_TILE = 256
# DTK FlashAttention fixes the total gathered KV workspace at this size in a graph.
_CAPTURE_GATHER_KV_TOKENS = 16384


def _attn_type_value(attn_type: Any) -> str:
    return getattr(attn_type, "value", attn_type)


def _unsupported_encoder_kv(attn_type: Any, kv_cache_dtype: str | None) -> bool:
    return _attn_type_value(attn_type) in ("encoder", "encoder_only") and kv_cache_dtype in (
        _E5M2_KV_CACHE_DTYPE, _E4M3_KV_CACHE_DTYPE
    )


def _vendor_varlen_func() -> Callable[..., Any]:
    try:
        function = import_module("flash_attn").flash_attn_varlen_func
    except (AttributeError, ImportError) as error:
        raise RuntimeError(
            "HCU FLASH_ATTN requires flash_attn.flash_attn_varlen_func"
        ) from error
    if not callable(function):
        raise TypeError(
            "HCU FLASH_ATTN requires callable flash_attn.flash_attn_varlen_func"
        )
    return function


def _vendor_batch_invariance() -> bool:
    # DTK reads the flag once at import. A later environment change must not
    # advertise a capability that the published function will not execute.
    interface = sys.modules.get("flash_attn.flash_attn_interface")
    if getattr(interface, "FA_BATCH_INVARIANCE_ENABLE", None) is not True:
        return False
    public = getattr(sys.modules.get("flash_attn"), "flash_attn_varlen_func", None)
    return callable(public) and public is getattr(interface, "flash_attn_varlen_func", None)


def _run_vendor_varlen(**kwargs: Any) -> Any:
    from hcu_vllm_das.attention.paged_attention import run_paged_attention

    table = kwargs.get("block_table")
    if table is not None and _vendor_batch_invariance():
        # DTK disables direct PA even for decode. Its graph gather has a
        # fixed capacity and its E4M3 gather casts Q to the cache dtype.
        # Keep the same bounded dense-FA composition for eager and replay.
        if (kwargs["k"].dtype == torch.float8_e4m3fn
                or table.numel() * _KERNEL_BLOCK_SIZE > _CAPTURE_GATHER_KV_TOKENS):
            from hcu_vllm_das.attention.e4m3_attention import _prefill

            if kwargs["k"].dtype == torch.float8_e5m2:
                from hcu_vllm_das.attention.e5m2_gather import select_gather

                return _prefill(_vendor_varlen_func(), kwargs, gather=select_gather(kwargs))
            return _prefill(_vendor_varlen_func(), kwargs)
    return run_paged_attention(_vendor_varlen_func(), kwargs)


def _layout_name(layout: KVCacheLayout) -> str:
    return getattr(layout, "name", str(layout))


def _has_core_tensor_descales(kwargs: dict[str, Any]) -> bool:
    """Recognize scalar storage without reading scale values or synchronizing."""
    query, key = kwargs["q"], kwargs["k"]
    batch = kwargs["cu_seqlens_q"].shape[0] - 1
    kv_heads = key.shape[1] if kwargs["layout"] == "bhsd" else key.shape[2]
    if batch < 1 or query.shape[1] % kv_heads or query.stride(-1) != 1:
        return False
    for name in ("k_descale", "v_descale"):
        scale = kwargs.get(name)
        if (not isinstance(scale, torch.Tensor) or scale.device != query.device
                or scale.dtype != torch.float32):
            return False
        if scale.numel() != 1 and not (
            scale.shape == (batch, kv_heads)
            and all(size <= 1 or stride == 0 for size, stride in zip(scale.shape, scale.stride()))
        ):
            return False
    return True


def _triton_softcap_attention(**kwargs: Any) -> torch.Tensor:
    """Use Core's softcap/window implementation over existing paged views."""
    if kwargs.get("return_softmax_lse") or kwargs.get("return_attn_probs"):
        raise NotImplementedError("Core softcap path does not return attention statistics")
    if kwargs.get("q_descale") is not None:
        raise ValueError("Core softcap path requires unquantized queries")
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    key, value = kwargs["k"], kwargs["v"]
    if kwargs["layout"] == "bhsd":
        key, value = key.transpose(1, 2), value.transpose(1, 2)
    quantization: dict[str, Any] = {}
    if any(kwargs.get(name) is not None for name in ("k_descale", "v_descale")):
        if not _has_core_tensor_descales(kwargs):
            raise ValueError("Core softcap path requires scalar or broadcast layer descales")
        if (kwargs["q"].dtype not in (torch.bfloat16, torch.float16)
                or key.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2)
                or value.dtype != key.dtype):
            raise ValueError("Core scaled softcap requires BF16/FP16 queries and typed FP8 KV")
        from vllm.v1.kv_cache_interface import KVQuantMode

        # Core's per-tensor mode rounds dequantized KV to Q's dtype before QK.
        # Its token/head mode scales scores in FP32 and weights before PV.
        # Zero-stride views reuse the scalar device storage without extra
        # allocation or host reads, including during HIP Graph replay.
        quantization.update(
            kv_quant_mode=KVQuantMode.FP8_PER_TOKEN_HEAD,
            k_scale_cache=kwargs["k_descale"].as_strided(key.shape[:3], (0, 0, 0)),
            v_scale_cache=kwargs["v_descale"].as_strided(value.shape[:3], (0, 0, 0)),
        )
    output = kwargs.get("out")
    if output is None:
        output = torch.empty_like(kwargs["q"])
    scale = kwargs.get("softmax_scale")
    unified_attention(
        q=kwargs["q"],
        k=key,
        v=value,
        out=output,
        cu_seqlens_q=kwargs["cu_seqlens_q"],
        max_seqlen_q=kwargs["max_seqlen_q"],
        seqused_k=kwargs["seqused_k"],
        max_seqlen_k=kwargs["max_seqlen_k"],
        softmax_scale=kwargs["q"].shape[-1] ** -0.5 if scale is None else scale,
        causal=kwargs.get("causal", False),
        window_size=kwargs.get("window_size") or (-1, -1),
        block_table=kwargs["block_table"],
        softcap=kwargs.get("softcap") or 0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        alibi_slopes=kwargs.get("alibi_slopes"),
        **quantization,
    )
    return output


def _e5m2_byte_view(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.element_size() != 1:
        raise ValueError("HCU E5M2 FlashAttention requires one-byte K/V storage")
    if tensor.dtype == torch.float8_e5m2:
        return tensor
    return tensor.view(torch.float8_e5m2)


def _e4m3_cache_view(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.element_size() != 1:
        raise ValueError("HCU E4M3 requires one-byte K/V storage")
    if tensor.dtype == torch.float8_e4m3fn:
        return tensor
    return tensor.view(torch.float8_e4m3fn)


def _capturing_on_device(key: torch.Tensor) -> bool:
    return key.is_cuda and torch.cuda.is_current_stream_capturing()


def _bounded_capture_table(
    kwargs: dict[str, Any], model_config: Any
) -> torch.Tensor | None:
    """Drop only pages unreachable for the entire lifetime of the graph."""
    table = kwargs["block_table"]
    limit = getattr(model_config, "max_model_len", None)
    # A short warmup batch is not a replay bound. Require both Core's
    # resolved model limit and the capture metadata to agree.
    if (
        kwargs["q"].dtype != torch.bfloat16
        or type(limit) is not int or limit <= 0
        or type(kwargs.get("max_seqlen_k")) is not int
        or kwargs["max_seqlen_k"] != limit
        or table.ndim != 2
        or table.shape[0] != kwargs["seqused_k"].numel()
        or table.shape[0] + 1 != kwargs["cu_seqlens_q"].numel()
    ):
        return None
    # Hybrid managers round up to whole state blocks. Count kernel pages
    # for every padded row, including any partial last page and shared pages.
    pages = (limit + _KERNEL_BLOCK_SIZE - 1) // _KERNEL_BLOCK_SIZE
    if table.shape[0] * pages * _KERNEL_BLOCK_SIZE > _CAPTURE_GATHER_KV_TOKENS:
        return None
    return table[:, :pages].contiguous()


def _run_paged_graph(kwargs: dict[str, Any]) -> torch.Tensor:
    """Read the live page table directly, without DTK's fixed capture scratch."""
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from vllm.v1.kv_cache_interface import KVQuantMode

    key, value = kwargs["k"], kwargs["v"]
    if kwargs["layout"] == "bhsd":
        key, value = key.transpose(1, 2), value.transpose(1, 2)
    out = kwargs.get("out")
    if out is None:
        out = torch.empty_like(kwargs["q"])
    unified_attention(
        q=kwargs["q"],
        k=key,
        v=value,
        out=out,
        cu_seqlens_q=kwargs["cu_seqlens_q"],
        max_seqlen_q=kwargs["max_seqlen_q"],
        seqused_k=kwargs["seqused_k"],
        max_seqlen_k=kwargs["max_seqlen_k"],
        softmax_scale=kwargs["softmax_scale"],
        causal=kwargs["causal"],
        window_size=kwargs.get("window_size", (-1, -1)),
        block_table=kwargs["block_table"],
        softcap=kwargs.get("softcap") or 0.0,
        alibi_slopes=kwargs.get("alibi_slopes"),
        q_descale=kwargs.get("q_descale"),
        k_descale=kwargs.get("k_descale"),
        v_descale=kwargs.get("v_descale"),
        kv_quant_mode=(KVQuantMode.FP8_PER_TENSOR if key.dtype == torch.float8_e5m2
                       else KVQuantMode.NONE),
    )
    return out


def _reshape_and_cache_e5m2(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    from hcu_vllm_das.attention.e5m2_cache import reshape_and_cache_e5m2

    reshape_and_cache_e5m2(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        k_scale,
        v_scale,
    )


def _dense_kv_cache_views(
    kv_cache: torch.Tensor,
    head_size: int,
    layout: KVCacheLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    if kv_cache.ndim != 4:
        raise ValueError("HCU FLASH_ATTN requires a 4D KV cache")
    num_blocks, num_heads, block_size, packed_head_size = kv_cache.shape
    if packed_head_size != 2 * head_size:
        raise ValueError("HCU FLASH_ATTN requires KV cache content size 2 * head_size")
    if layout == KVCacheLayout.LBHNC:
        expected_inner_strides = (
            block_size * packed_head_size,
            packed_head_size,
            1,
        )
        shape = (num_blocks, num_heads, block_size, head_size)
        inner_strides = (block_size * head_size, head_size, 1)
    elif layout == KVCacheLayout.LBNHC:
        expected_inner_strides = (
            packed_head_size,
            num_heads * packed_head_size,
            1,
        )
        shape = (num_blocks, block_size, num_heads, head_size)
        inner_strides = (num_heads * head_size, head_size, 1)
    else:
        raise ValueError(
            "HCU FLASH_ATTN received unsupported resolved KV cache layout: "
            f"{_layout_name(layout)}"
        )
    if kv_cache.stride()[1:] != expected_inner_strides:
        raise ValueError(
            "HCU FLASH_ATTN KV cache strides do not match resolved layout "
            f"{_layout_name(layout)}"
        )

    half_page = num_heads * block_size * head_size
    block_stride = kv_cache.stride(0)
    if block_stride < 2 * half_page:
        raise ValueError("HCU FLASH_ATTN KV cache blocks overlap")
    strides = (block_stride, *inner_strides)
    storage_offset = kv_cache.storage_offset()
    key_cache = torch.as_strided(
        kv_cache,
        size=shape,
        stride=strides,
        storage_offset=storage_offset,
    )
    value_cache = torch.as_strided(
        kv_cache,
        size=shape,
        stride=strides,
        storage_offset=storage_offset + half_page,
    )
    return key_cache, value_cache


class HcuFlashAttentionImpl(AttentionImpl[FlashAttentionMetadata]):
    """Own the vendor call and cache ABI without replacing Core internals."""

    supports_dcp = False
    sliding_window: tuple[int, int] = (-1, -1)

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = "decoder",
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        attn_type_value = _attn_type_value(attn_type)
        if attn_type_value not in ("decoder", "encoder", "encoder_only"):
            raise NotImplementedError("HCU Flash supports decoder and encoder-only attention")
        if sinks is not None:
            raise NotImplementedError("HCU Flash does not support attention sinks")
        if sliding_window is not None:
            if attn_type_value != "decoder":
                raise NotImplementedError("HCU Flash sliding window supports decoder attention only")
            if type(sliding_window) is not int or sliding_window <= 0:
                raise ValueError("HCU Flash requires a positive integer sliding window")
        if _unsupported_encoder_kv(attn_type_value, kv_cache_dtype):
            raise NotImplementedError(_ENCODER_KV_ERROR)
        if self.dcp_world_size != 1 or self.pcp_world_size != 1:
            raise NotImplementedError("HCU Flash does not support context parallelism")
        if not HcuFlashAttentionBackend.supports_head_size(head_size):
            raise ValueError(f"unsupported HCU Flash head size: {head_size}")
        if not HcuFlashAttentionBackend.supports_kv_cache_dtype(kv_cache_dtype):
            raise ValueError(f"unsupported HCU Flash KV cache dtype: {kv_cache_dtype}")
        self.num_heads = num_heads
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if self.num_kv_heads <= 0 or num_heads <= 0 or num_heads % self.num_kv_heads:
            raise ValueError("HCU Flash requires positive grouped query heads")
        self.head_size = head_size
        self.scale = scale
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type_value
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.alibi_slopes = (
            torch.tensor(alibi_slopes, dtype=torch.float32, device="cuda")
            if alibi_slopes is not None
            else None
        )
        self.logits_soft_cap = 0.0 if logits_soft_cap is None else logits_soft_cap
        # Match Core's causal convention: the current token counts in the
        # requested window, so a window of one sees no preceding tokens.
        self.sliding_window = (
            (-1, -1) if sliding_window is None else (sliding_window - 1, 0)
        )
        # Both vendor paths consume unquantized BF16/FP16 Q. Keep the public
        # base's fusion support disabled: native fused writers use another ABI.
        self.supports_quant_query_input = False
        self.vllm_flash_attn_version = 2
        from hcu_vllm_das.environment import prefill_gather_enabled

        self._prefill_gather_enabled = prefill_gather_enabled()
        vllm_config = get_current_vllm_config_or_none()
        self.model_config = getattr(vllm_config, "model_config", None)
        self.cache_config = (
            vllm_config.cache_config if vllm_config is not None else None
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "HCU Flash does not support fused output quantization"
            )
        if attn_metadata is None:
            return output.fill_(0)
        if (
            attn_metadata.mm_prefix_query_range_tensor is not None
            or attn_metadata.rswa_prefix_lens is not None
            or attn_metadata.dcp_context_kv_lens is not None
        ):
            raise NotImplementedError("unsupported HCU Flash attention metadata")
        if self.attn_type in ("encoder", "encoder_only"):
            return self._forward_encoder(query, key, value, attn_metadata, output)
        if attn_metadata.causal is not True:
            raise NotImplementedError("unsupported HCU Flash attention metadata")
        tokens = attn_metadata.num_actual_tokens
        if tokens == 0:
            return output
        key_cache, value_cache = self._get_kv_cache_views(kv_cache)
        descale_shape = (attn_metadata.query_start_loc.shape[0] - 1, self.num_kv_heads)
        uses_fp8 = self.kv_cache_dtype in (_E5M2_KV_CACHE_DTYPE, _E4M3_KV_CACHE_DTYPE)
        # Check physical pages here: the manager's block size may be larger.
        split = getattr(attn_metadata, "_hcu_mixed_pd", None)
        if (
            split is not None
            and self.head_size == 256
            and not uses_fp8
            and kv_cache.shape[2] == _KERNEL_BLOCK_SIZE
            and query.dtype == kv_cache.dtype
            and query.dtype in (torch.bfloat16, torch.float16)
            and self.alibi_slopes is None
            and self.logits_soft_cap == 0
            and self.sliding_window == (-1, -1)
        ):
            # Use the same cache views for both segments, including shared KV.
            # The existing dispatcher owns PA remapping and short-prefill guards.
            d, n = split.decodes, split.requests
            batch_max_k = attn_metadata.max_seq_len
            for rows, span, offsets, max_q, max_k in (
                (slice(d), slice(d), attn_metadata.query_start_loc[: d + 1], 1, batch_max_k),
                (slice(d, n), slice(d, tokens), split.prefill_offsets,
                 split.prefill_max, split.prefill_max_k),
            ):
                self._run_flash_attention(
                    q=query[span], k=key_cache, v=value_cache, out=output[span],
                    cu_seqlens_q=offsets, max_seqlen_q=max_q,
                    seqused_k=attn_metadata.seq_lens[rows],
                    max_seqlen_k=max_k if max_k is not None else batch_max_k,
                    allow_gather=max_k is not None,
                    total_k_bound=split.prefill_total_k_bound if max_q > 1 else None,
                    gather_k_offsets=split.prefill_k_offsets if max_q > 1 else None,
                    block_table=attn_metadata.block_table[rows],
                    softmax_scale=self.scale, causal=True, alibi_slopes=None,
                    window_size=(-1, -1), softcap=0.0,
                    q_descale=None, k_descale=None, v_descale=None,
                )
            return output
        self._run_flash_attention(
            q=query[:tokens],
            k=key_cache,
            v=value_cache,
            out=output[:tokens],
            cu_seqlens_q=attn_metadata.query_start_loc,
            max_seqlen_q=attn_metadata.max_query_len,
            seqused_k=attn_metadata.seq_lens,
            max_seqlen_k=attn_metadata.max_seq_len,
            gather_k_offsets=getattr(attn_metadata, "_hcu_gather_k_offsets", None),
            block_table=attn_metadata.block_table,
            softmax_scale=self.scale,
            causal=True,
            alibi_slopes=self.alibi_slopes,
            window_size=self.sliding_window,
            softcap=self.logits_soft_cap,
            q_descale=None,
            k_descale=layer._k_scale.expand(descale_shape) if uses_fp8 else None,
            v_descale=layer._v_scale.expand(descale_shape) if uses_fp8 else None,
        )
        return output

    @property
    def kv_cache_layout(self) -> KVCacheLayout:
        if self.cache_config is None:
            raise RuntimeError(
                "HCU FLASH_ATTN requires an active vLLM cache configuration"
            )
        layout = self.cache_config.get_resolved_kv_cache_layout()
        if layout not in (KVCacheLayout.LBHNC, KVCacheLayout.LBNHC):
            raise ValueError(
                "HCU FLASH_ATTN received unsupported resolved KV cache layout: "
                f"{_layout_name(layout)}"
            )
        return layout

    def _get_kv_cache_views(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _dense_kv_cache_views(
            kv_cache,
            self.head_size,
            self.kv_cache_layout,
        )

    def _get_kv_cache_write_views(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key_cache, value_cache = self._get_kv_cache_views(kv_cache)
        if self.kv_cache_layout == KVCacheLayout.LBHNC:
            return key_cache.transpose(1, 2), value_cache.transpose(1, 2)
        return key_cache, value_cache

    def _forward_encoder(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        tokens = attn_metadata.num_actual_tokens
        if tokens == 0:
            return output
        if not 0 < tokens <= min(x.shape[0] for x in (query, key, value, output)):
            raise ValueError("Invalid encoder token count for Q/K/V or output buffer")
        query_start_loc = attn_metadata.query_start_loc
        max_seqlen = attn_metadata.max_query_len
        # The final tile starts relative to the last sequence, not the batch.
        # Its masked V lanes must be initialized even for a one-token tail.
        # Keep logical lengths on device for changed-length graph replay.
        unused = torch.arange(tokens, device=key.device) >= query_start_loc[-1]

        def padded_kv(source: torch.Tensor) -> torch.Tensor:
            scratch = source.new_empty(
                (tokens + _VARLEN_KV_TILE - 1, *source.shape[1:])
            )
            scratch[:tokens].copy_(source[:tokens])
            scratch[:tokens].masked_fill_(unused[:, None, None], 0)
            scratch[tokens:].zero_()
            return scratch

        out = output[:tokens]
        native_out = out if out.is_contiguous() else torch.empty_like(
            out, memory_format=torch.contiguous_format
        )
        result = _run_vendor_varlen(
            q=query[:tokens].contiguous(),
            k=padded_kv(key),
            v=padded_kv(value),
            out=native_out,
            cu_seqlens_q=query_start_loc,
            cu_seqlens_k=query_start_loc,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=self.scale,
            causal=False,
            alibi_slopes=self.alibi_slopes,
            window_size=(-1, -1),
            softcap=self.logits_soft_cap,
            fa_version=self.vllm_flash_attn_version,
            layout="bshd",
            num_splits=1,
        )
        produced = result[0] if isinstance(result, tuple) else result
        if produced is None:
            produced = native_out
        if produced is not out:
            out.copy_(produced)
        return output

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.attn_type in ("encoder", "encoder_only"):
            return
        key_cache, value_cache = self._get_kv_cache_write_views(kv_cache)
        if self.kv_cache_dtype != _E5M2_KV_CACHE_DTYPE:
            from vllm._custom_ops import reshape_and_cache_flash

            if self.kv_cache_dtype == _E4M3_KV_CACHE_DTYPE and key.dtype == torch.float16:
                # The native half specialization rounds x/scale back to half
                # before converting to FP8. Use its FP32 input specialization
                # to avoid that extra rounding while keeping native scatter.
                key, value = key.float(), value.float()
            reshape_and_cache_flash(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )
            return
        _reshape_and_cache_e5m2(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            layer._k_scale,
            layer._v_scale,
        )

    def _run_flash_attention(
        self,
        *,
        allow_gather: bool = True,
        total_k_bound: int | None = None,
        gather_k_offsets: GatherOffsets | None = None,
        **kwargs: Any,
    ) -> Any:
        for name in _FA4_ONLY_ARGUMENTS:
            value = kwargs.pop(name, None)
            if value is not None:
                raise NotImplementedError(
                    f"HCU FlashAttention FA2 does not support {name}"
                )
        if ((kwargs.get("softcap") or 0.0) > 0
                or kwargs.get("window_size", (-1, -1)) != (-1, -1)):
            # Preserve both softcap and the exact causal window via official
            # Core Triton attention over the same paged cache views.
            kwargs["layout"] = (
                "bhsd" if self.kv_cache_layout == KVCacheLayout.LBHNC else "bshd"
            )
            if self.kv_cache_dtype in (_E5M2_KV_CACHE_DTYPE, _E4M3_KV_CACHE_DTYPE):
                cache_view = (
                    _e4m3_cache_view
                    if self.kv_cache_dtype == _E4M3_KV_CACHE_DTYPE
                    else _e5m2_byte_view
                )
                kwargs["k"] = cache_view(kwargs["k"])
                kwargs["v"] = cache_view(kwargs["v"])
                if _has_core_tensor_descales(kwargs):
                    return _triton_softcap_attention(**kwargs)
                from hcu_vllm_das.attention.e5m2_scales import run_e5m2_attention

                return run_e5m2_attention(_triton_softcap_attention, kwargs)
            return _triton_softcap_attention(**kwargs)
        if (allow_gather and getattr(self, "_prefill_gather_enabled", False)
                and self.kv_cache_dtype != _E5M2_KV_CACHE_DTYPE):
            from hcu_vllm_das.attention import prefill_gather

            layout = _layout_name(self.kv_cache_layout)
            if prefill_gather.can_run(kwargs, layout):
                return prefill_gather.run(
                    _vendor_varlen_func(), kwargs, layout, total_k_bound, gather_k_offsets
                )
        max_query_len = kwargs.get("max_seqlen_q")
        query = kwargs.get("q")
        cu_query_lens = kwargs.get("cu_seqlens_q")
        kwargs["layout"] = (
            "bhsd" if self.kv_cache_layout == KVCacheLayout.LBHNC else "bshd"
        )
        if self.kv_cache_dtype == _E5M2_KV_CACHE_DTYPE:
            kwargs["k"] = _e5m2_byte_view(kwargs["k"])
            kwargs["v"] = _e5m2_byte_view(kwargs["v"])
        # DTK's multi-token path gathers the entire live KV prefix into a
        # fixed 16K-token buffer during capture, also for unquantized KV.
        # A short capture batch does not constrain later graph replays.
        block_table = kwargs.get("block_table")
        key = kwargs.get("k")
        page_axis = 2 if kwargs["layout"] == "bhsd" else 1
        if (
            block_table is not None
            and isinstance(max_query_len, int) and max_query_len > 1
            and isinstance(key, torch.Tensor) and key.ndim == 4
            and key.dtype in (torch.float16, torch.bfloat16, torch.float8_e5m2)
            and key.shape[page_axis] == _KERNEL_BLOCK_SIZE
            and block_table.numel() * _KERNEL_BLOCK_SIZE > _CAPTURE_GATHER_KV_TOKENS
            and not _vendor_batch_invariance()
            and _capturing_on_device(key)
        ):
            table = _bounded_capture_table(kwargs, getattr(self, "model_config", None))
            if table is None:
                if kwargs.get("return_softmax_lse", False):
                    from hcu_vllm_das.attention.e4m3_attention import _prefill

                    if key.dtype == torch.float8_e5m2:
                        from hcu_vllm_das.attention.e5m2_scales import run_e5m2_attention

                        return run_e5m2_attention(
                            lambda **args: _prefill(_vendor_varlen_func(), args), kwargs
                        )
                    return _prefill(_vendor_varlen_func(), kwargs)
                return _run_paged_graph(kwargs)
            kwargs["block_table"] = table
        if (
            kwargs.get("block_table") is not None
            and isinstance(max_query_len, int)
            and 1 < max_query_len < 16
            and isinstance(query, torch.Tensor)
            and isinstance(cu_query_lens, torch.Tensor)
            and max_query_len * (cu_query_lens.shape[0] - 1) == query.shape[0]
        ):
            # The vendor wrapper otherwise classifies rectangular short
            # prefill as MTP and can select an incompatible direct-paged tile.
            # max_seqlen_q is an upper bound, so incrementing it preserves the
            # ragged sequence contract while selecting the regular prefill path.
            kwargs["max_seqlen_q"] = max_query_len + 1
        kwargs["fa_version"] = 2
        if (kwargs.get("block_table") is not None
                and isinstance(key, torch.Tensor) and key.ndim == 4
                and key.dtype == torch.bfloat16 and key.shape[page_axis] == 128):
            # The vendor wrapper only normalizes ordinary 64-token pages.
            # Preserve Core's 128-token mixed-attention pages and gather
            # active contexts through the existing bounded native composition.
            from hcu_vllm_das.attention.e4m3_attention import _prefill

            return _prefill(_vendor_varlen_func(), kwargs)
        if self.kv_cache_dtype == _E4M3_KV_CACHE_DTYPE:
            from hcu_vllm_das.attention.e4m3_attention import run_e4m3_attention

            for name in ("k", "v"):
                kwargs[name] = _e4m3_cache_view(kwargs[name])
            return run_e4m3_attention(_run_vendor_varlen, kwargs)
        if (
            self.kv_cache_dtype == _E5M2_KV_CACHE_DTYPE
            and kwargs.get("block_table") is not None
            and isinstance(max_query_len, int)
            and max_query_len >= 1
        ):
            from hcu_vllm_das.attention.e5m2_scales import run_e5m2_attention

            return run_e5m2_attention(_run_vendor_varlen, kwargs)
        return _run_vendor_varlen(**kwargs)


class HcuFlashAttentionBackend(FlashAttentionBackend):
    """Select dense HND/NHD HCU views through vLLM's backend seam."""

    @classmethod
    def validate_configuration(cls, *args, **kwargs):
        from hcu_vllm_das.flash_activation import require_published

        require_published(cls)
        validate = super().validate_configuration
        reasons = validate(*args, **kwargs)
        # Core's supports_combination does not receive the attention type.
        options = signature(validate).bind(*args, **kwargs).arguments if args else kwargs
        if _unsupported_encoder_kv(options["attn_type"], options["kv_cache_dtype"]):
            reasons.append(_ENCODER_KV_ERROR)
        return reasons

    supported_kv_cache_dtypes: ClassVar[list[str]] = [
        "auto",
        "float16",
        "bfloat16",
        _E5M2_KV_CACHE_DTYPE,
        _E4M3_KV_CACHE_DTYPE,
    ]

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: str | None) -> bool:
        return kv_cache_dtype is None or kv_cache_dtype in cls.supported_kv_cache_dtypes

    @classmethod
    def supports_compute_capability(cls, capability: Any) -> bool:
        # Adapter admission verifies real HCU. NVIDIA SM numbers do not express
        # this provider's capability; do not fabricate an NVIDIA architecture.
        return True

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: str | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: Any,
    ) -> str | None:
        if use_mla or has_sink or use_sparse or use_mm_prefix:
            return "HCU Flash supports ordinary decoder or encoder attention only"
        return None

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (64, 128, 192, 256)

    @classmethod
    def supports_dcp(cls) -> bool:
        return False

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return False

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @classmethod
    def supports_rswa(cls) -> bool:
        return False

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return _attn_type_value(attn_type) in ("decoder", "encoder", "encoder_only")

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_non_causal(cls) -> bool:
        return False

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        from hcu_vllm_das.environment import optional_custom_ops_allowed

        return _vendor_batch_invariance() and optional_custom_ops_allowed()

    @classmethod
    def supports_per_head_quant_scales(cls) -> bool:
        return False

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBHNC, KVCacheLayout.LBNHC)

    @classmethod
    def get_supported_kernel_block_sizes(cls, kv_cache_spec: Any = None) -> list[int]:
        # M3 mixes 128-token sparse pages with ordinary dense BF16 layers.
        # The HCU vendor paged gather supports 32/64/128-token pages; keep
        # the established 64-token contract for other storage dtypes.
        config = get_current_vllm_config_or_none()
        model = getattr(config, "model_config", None)
        hf = getattr(model, "hf_config", None)
        architectures = getattr(hf, "architectures", ()) or ()
        if (getattr(kv_cache_spec, "dtype", None) == torch.bfloat16
                and getattr(hf, "model_type", None) == "minimax_m3_vl"
                and architectures == ["MiniMaxM3SparseForConditionalGeneration"]):
            return [_KERNEL_BLOCK_SIZE, 128]
        return [_KERNEL_BLOCK_SIZE]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        del default_block_size
        return _KERNEL_BLOCK_SIZE

    @staticmethod
    def get_builder_cls():
        from hcu_vllm_das.environment import prefill_gather_enabled, split_pd_enabled

        if not (split_pd_enabled() or prefill_gather_enabled()):
            return FlashAttentionBackend.get_builder_cls()
        from hcu_vllm_das.attention.mixed_pd import HcuMixedPDMetadataBuilder

        return HcuMixedPDMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[HcuFlashAttentionImpl]:
        return HcuFlashAttentionImpl


__all__ = [
    "HcuFlashAttentionBackend",
    "HcuFlashAttentionImpl",
]
