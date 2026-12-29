# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
import functools
import importlib
import inspect
import os
from collections.abc import Callable
from math import prod
from typing import Any

import torch
import flash_attn_2_cuda
from flash_attn import (
    flash_attn_varlen_func as _flash_attn_varlen_func,
    hg_flash_attn_varlen_func as _hg_flash_attn_varlen_func,
    varlen_fwd_unified as _varlen_fwd_unified,
)
from torch import Tensor
from vllm_hcu.platforms import envs as hcu_envs
from vllm_hcu.v1.attention.kv_cache_layout import get_kv_cache_layout
from vllm_hcu.v1.attention._legacy_pa_scale import legacy_k_scale_unit, legacy_pa_requested
from vllm_hcu.v1.attention._flash_attn_compat import (
    require_compatible_flash_attn as _require_compatible_flash_attn,
    supports_legacy_strided_e5m2_pa,
)

_require_compatible_flash_attn()

_BI_PROBE = os.environ.get("HCU_CI_FA_BI_PROBE")


@functools.cache
def _report_public_bi(probe: str, dtype: torch.dtype) -> None:
    """Emit one dispatch receipt per worker and cache dtype for the TP2 test."""
    if len(probe) == 32 and all(c in "0123456789abcdef" for c in probe):
        rank = torch.distributed.get_rank()
        print(f"public FA BI {probe} {dtype} rank={rank}", flush=True)


def _flash_attn_layout() -> str:
    cache_layout = get_kv_cache_layout()
    if cache_layout == "HND":
        return "bhsd"
    if cache_layout == "NHD":
        return "bshd"
    raise ValueError(f"Unknown cache layout format {cache_layout}.")


def _public_fa_bi_enabled() -> bool:
    # FA latches this switch at import time. Older wheels lack the switch.
    from vllm import envs

    if not envs.VLLM_BATCH_INVARIANT:
        return False
    from flash_attn import flash_attn_interface

    from vllm_hcu.platforms.hcu import _get_gcn_arch_name

    return (
        getattr(flash_attn_interface, "FA_BATCH_INVARIANCE_ENABLE", False) in (True, "1")
        and _get_gcn_arch_name() == "gfx936"
    )


def _supports_public_fa_bi(parameters: dict[str, Any]) -> bool:
    """Validated Qwen3-32B TP2 geometry before logical BSHD -> physical BHSD."""
    q, k, v = (parameters.get(name) for name in ("q", "k", "v"))
    out = parameters.get("out")
    return (
        isinstance(q, torch.Tensor)
        and q.ndim == 3
        and q.shape[1:] == (32, 128)
        and q.dtype == torch.bfloat16
        and isinstance(k, torch.Tensor)
        and isinstance(v, torch.Tensor)
        and k.ndim == 4
        and v.ndim == 4
        and k.shape[1:] == (64, 4, 128)
        and k.dtype in (torch.bfloat16, torch.float8_e5m2)
        and v.shape == k.shape
        and v.dtype == k.dtype
        and parameters.get("causal", False)
        and isinstance(parameters.get("block_table"), torch.Tensor)
        and isinstance(parameters.get("seqused_k"), torch.Tensor)
        and isinstance(parameters.get("cu_seqlens_q"), torch.Tensor)
        and parameters.get("cp_world_size", 1) == 1
        and parameters.get("q_v") is None
        and parameters.get("s_aux") is None
        and parameters.get("alibi_slopes") is None
        and not parameters.get("softcap")
        and not parameters.get("dropout_p")
        and not parameters.get("return_attn_probs")
        and not parameters.get("return_softmax_lse")
        and (out is None or out.is_contiguous())
        and _flash_attn_layout() == "bhsd"
    )


def _strided_b16_paged_fwd(parameters: dict[str, Any]):
    """Use the stride-aware D128 prefix kernel without copying the KV cache."""
    q, k, v = (parameters[name] for name in ("q", "k", "v"))
    output = parameters.get("out")
    native_output = (
        torch.empty_like(output, memory_format=torch.contiguous_format)
        if output is not None and not output.is_contiguous()
        else output
    )
    window = parameters.get("window_size") or (-1, -1)
    softmax_scale = parameters.get("softmax_scale")
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    cu = parameters["cu_seqlens_q"].contiguous()
    result = flash_attn_2_cuda.varlen_fwd(
        q.contiguous(), k, v, native_output, cu,
        # The cumulative K lengths are unused for paged attention.
        cu, parameters["seqused_k"].contiguous(), None,
        parameters["block_table"].contiguous(), parameters.get("alibi_slopes"),
        parameters["max_seqlen_q"], parameters["max_seqlen_k"],
        parameters.get("dropout_p", 0.0),
        softmax_scale,
        False, parameters.get("causal", False), window[0], window[1],
        parameters.get("softcap", 0.0), False,
        parameters.get("q_descale"), parameters.get("k_descale"),
        parameters.get("v_descale"), None, parameters.get("s_aux"),
    )
    native_output = result[0]
    if output is not None and native_output is not output:
        output.copy_(native_output)
    else:
        output = native_output
    if parameters.get("return_softmax_lse", False):
        return output, result[5], result[6]
    return output


def _softcap_b16_paged_fwd(parameters: dict[str, Any]):
    """Stride-aware Triton path for softcap and D256 paged attention."""
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    if parameters.get("q_v") is not None:
        raise NotImplementedError("HCU paged B16 softcap fallback does not support q_v")
    if parameters.get("cp_world_size", 1) != 1:
        raise NotImplementedError(
            "HCU paged B16 softcap fallback does not support context parallel attention"
        )
    if (
        parameters.get("dropout_p", 0.0) != 0.0
        or parameters.get("return_softmax_lse", False)
        or parameters.get("return_attn_probs", False)
    ):
        raise NotImplementedError(
            "HCU paged B16 softcap fallback does not support dropout or returning LSE/probabilities"
        )
    window = parameters.get("window_size") or (-1, -1)
    causal = parameters.get("causal", False)
    # Triton derives a symmetric noncausal window from the left bound; it
    # cannot preserve independently specified one-sided FlashAttention bounds.
    # Keep noncausal admission global-only until windowed cases are qualified.
    if not causal and (window[0] >= 0 or window[1] >= 0):
        raise NotImplementedError(
            "HCU paged B16 softcap fallback only supports a global noncausal window; "
            "finite left/right windows are unsupported"
        )
    q = parameters["q"].contiguous()
    output = parameters.get("out")
    contiguous_output = (
        output if output is not None and output.is_contiguous()
        else torch.empty_like(q)
    )
    scale = parameters.get("softmax_scale")
    unified_attention(
        q=q, k=parameters["k"], v=parameters["v"], out=contiguous_output,
        cu_seqlens_q=parameters["cu_seqlens_q"].contiguous(),
        max_seqlen_q=parameters["max_seqlen_q"],
        seqused_k=parameters["seqused_k"].contiguous(),
        max_seqlen_k=parameters["max_seqlen_k"],
        softmax_scale=q.shape[-1] ** -0.5 if scale is None else scale,
        causal=causal, window_size=window,
        block_table=parameters["block_table"].contiguous(),
        softcap=parameters.get("softcap", 0.0),
        q_descale=parameters.get("q_descale"),
        k_descale=parameters.get("k_descale"),
        v_descale=parameters.get("v_descale"),
        alibi_slopes=parameters.get("alibi_slopes"), sinks=parameters.get("s_aux"),
    )
    if output is None:
        return contiguous_output
    if contiguous_output is not output:
        output.copy_(contiguous_output)
    return output


def _with_kv_cache_layout(function: Callable[..., Any], name: str):
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"HCU requires flash_attn.{name} to expose a layout parameter"
        ) from exc
    layout_parameter = signature.parameters.get("layout")
    if layout_parameter is None or layout_parameter.kind not in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        raise RuntimeError(
            f"HCU requires flash_attn.{name} to expose a keyword-compatible "
            "layout parameter"
        )
    parameter_positions = tuple(signature.parameters)
    layout_position = (
        parameter_positions.index("layout")
        if layout_parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        else None
    )
    block_table_position = (
        parameter_positions.index("block_table")
        if "block_table" in signature.parameters
        else None
    )
    max_seqlen_q_position = (
        parameter_positions.index("max_seqlen_q")
        if "max_seqlen_q" in signature.parameters
        else None
    )

    descale_positions = {
        parameter: tuple(signature.parameters).index(parameter)
        for parameter in ("q_descale", "k_descale", "v_descale")
        if parameter in signature.parameters
        and signature.parameters[parameter].kind
        is inspect.Parameter.POSITIONAL_OR_KEYWORD
    }

    def bind_parameters(args, kwargs):
        bound = signature.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        parameters = dict(bound.arguments)
        for parameter in signature.parameters.values():
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                parameters.update(parameters.pop(parameter.name, {}))
        return parameters

    @functools.wraps(function)
    def wrapped(*args: Any, **kwargs: Any):
        # Core expands layer-global scales to [batch, kv_heads]. The vendor
        # paged-attention ABI requires one FP32 value, including for 64-token
        # pages used by decode/MTP. Collapse only genuine scalar broadcasts:
        # taking the first element of per-sequence/head scales is incorrect.
        key_cache = args[1] if len(args) > 1 else kwargs.get("k")
        if isinstance(key_cache, torch.Tensor) and key_cache.ndim == 4:
            positional = list(args)
            for parameter in ("q_descale", "k_descale", "v_descale"):
                position = descale_positions.get(parameter)
                is_positional = position is not None and len(positional) > position
                descale = positional[position] if is_positional else kwargs.get(parameter)
                if (
                    isinstance(descale, torch.Tensor)
                    and descale.numel() > 1
                    and all(
                        size == 1 or stride == 0
                        for size, stride in zip(descale.shape, descale.stride())
                    )
                ):
                    scalar = descale.as_strided((1,), (1,))
                    if is_positional:
                        positional[position] = scalar
                    else:
                        kwargs[parameter] = scalar
            args = tuple(positional)
        # In BI mode FA gathers the original interleaved pages itself. Both
        # the raw BF16 extension and direct-PA scale/page rewrites bypass or
        # change that contract. Keep the common layout conversion below.
        public_bi = False
        parameters = None
        if (
            name == "flash_attn_varlen_func"
            and isinstance(key_cache, torch.Tensor)
            and key_cache.shape[1:] == (64, 4, 128)
            and key_cache.dtype in (torch.bfloat16, torch.float8_e5m2)
            and _public_fa_bi_enabled()
        ):
            parameters = bind_parameters(args, kwargs)
            public_bi = _supports_public_fa_bi(parameters)
        # vLLM's [block, K/V, token, head, channel] allocation interleaves
        # K/V pages. Its unbound caches are strided even in native NHD/HND
        # order. The gfx938 direct PA ABI rejects those views. The B16 D128
        # prefix kernel accepts their strides, so retain the original logical
        # bshd views instead of materializing the entire cache each decode.
        if (
            not public_bi
            and isinstance(key_cache, torch.Tensor)
            and key_cache.ndim == 4
            and key_cache.shape[1] == 64
            and key_cache.shape[-1] in (128, 256)
            and key_cache.dtype in (torch.bfloat16, torch.float16)
        ):
            if parameters is None:
                parameters = bind_parameters(args, kwargs)
            q, v = parameters.get("q"), parameters.get("v")
            cu = parameters.get("cu_seqlens_q")
            max_q = parameters.get("max_seqlen_q", 0)
            if (
                isinstance(q, torch.Tensor) and q.ndim == 3
                and isinstance(v, torch.Tensor) and v.shape == key_cache.shape
                and q.shape[-1] == key_cache.shape[-1]
                and q.dtype == key_cache.dtype == v.dtype
                and isinstance(cu, torch.Tensor)
                and isinstance(parameters.get("block_table"), torch.Tensor)
                and isinstance(parameters.get("seqused_k"), torch.Tensor)
                and (
                    max_q == 1
                    or (
                        1 < max_q < 16
                        and max_q * (cu.shape[0] - 1) == q.shape[0]
                        and max_q * q.shape[1] <= 64 * key_cache.shape[2]
                    )
                )
            ):
                if parameters.get("softcap", 0.0) > 0.0:
                    # The native paged varlen ABI rejects positive softcap,
                    # while direct PA silently ignores it. Triton implements it.
                    return _softcap_b16_paged_fwd(parameters)
                if (
                    parameters.get("q_v") is None
                    and parameters.get("cp_world_size", 1) == 1
                    and not parameters.get("return_attn_probs", False)
                    and (
                        not key_cache.is_contiguous()
                        or not v.is_contiguous()
                        or not q.is_contiguous()
                        or (
                            isinstance(parameters.get("out"), torch.Tensor)
                            and not parameters["out"].is_contiguous()
                        )
                    )
                ):
                    if key_cache.shape[-1] == 256:
                        # Qwen3.5 uses D256. Its strided cache cannot enter PA,
                        # and the native prefix fallback is qualified for D128.
                        return _softcap_b16_paged_fwd(parameters)
                    return _strided_b16_paged_fwd(parameters)
        layout = _flash_attn_layout()
        if layout == "bhsd":
            key_cache = args[1] if len(args) > 1 else kwargs.get("k")
            # The gfx936 vendor varlen_fwd ABI does not receive pa_layout.
            # For 128-token pages it consequently reads dim 1 as the page
            # size. Keep the zero-copy logical bshd view so dim 1 remains the
            # page axis; 64-token pages use the native bhsd paged/gather path.
            use_bshd_compat = (
                isinstance(key_cache, torch.Tensor)
                and key_cache.ndim == 4
                and key_cache.shape[1] == 128
            )
            if use_bshd_compat:
                layout = "bshd"
                # The vendor compatibility path casts BF16 queries directly
                # to the FP8 cache dtype before dispatch. That cast has an
                # implicit unit scale, but the kernel requires all three
                # descale tensors whenever K/V descales are present.
                if (
                    key_cache.dtype == torch.float8_e5m2
                    and kwargs.get("q_descale") is None
                    and isinstance(kwargs.get("k_descale"), torch.Tensor)
                ):
                    kwargs["q_descale"] = torch.ones_like(kwargs["k_descale"])
            # vLLM exposes logical [block, token, head, channel] views even
            # when the backing storage is HND. The vendor bhsd interface
            # also requires the head/token axes in that order in the shape.
            else:
                positional = list(args)
                for position, parameter in ((1, "k"), (2, "v")):
                    cache = (
                        positional[position]
                        if len(positional) > position
                        else kwargs.get(parameter)
                    )
                    if isinstance(cache, torch.Tensor) and cache.ndim == 4:
                        native_view = cache.transpose(1, 2)
                        if len(positional) > position:
                            positional[position] = native_view
                        else:
                            kwargs[parameter] = native_view
                args = tuple(positional)
        if layout_position is not None and len(args) > layout_position:
            positional = list(args)
            positional[layout_position] = layout
            args = tuple(positional)
            kwargs.pop("layout", None)
        else:
            kwargs["layout"] = layout
        if public_bi:
            result = function(*args, **kwargs)
            if _BI_PROBE:
                _report_public_bi(_BI_PROBE, key_cache.dtype)
            return result
        # The HCU paged-attention ABI requires every PA tensor to be
        # contiguous. Keep the layout normalization above zero-copy, then
        # adapt the interleaved K/V pages and the small metadata tensors before
        # entering the vendor wrapper. Non-paged calls retain the original
        # call path and argument behavior.
        block_table = kwargs.get("block_table")
        if block_table is None and block_table_position is not None:
            if len(args) > block_table_position:
                block_table = args[block_table_position]
        max_seqlen_q = kwargs.get("max_seqlen_q")
        if max_seqlen_q is None and max_seqlen_q_position is not None:
            if len(args) > max_seqlen_q_position:
                max_seqlen_q = args[max_seqlen_q_position]
        if block_table is None or max_seqlen_q is None:
            return function(*args, **kwargs)
        bound = signature.bind_partial(*args, **kwargs)
        arguments = dict(bound.arguments)
        for parameter in signature.parameters.values():
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                arguments.update(arguments.pop(parameter.name, {}))
        # Some vendor wheels alias the HG and unified symbols to the same
        # callable. Only the ordinary varlen entry point opts into this ABI.
        if (
            name == "flash_attn_varlen_func"
            and type(max_seqlen_q) is int and max_seqlen_q >= 16
            and hcu_envs.VLLM_HCU_FLASH_ATTN_PREFILL_WORKSPACE
        ):
            from .prefill_workspace import try_prefill_workspace

            result = try_prefill_workspace(arguments)
            if result is not NotImplemented:
                return result
        return run_paged_attention(function, arguments)

    return wrapped


def _uses_direct_paged_attention(arguments: dict[str, Any]) -> bool:
    """Mirror the vendor's equal-head-dimension, 64-token PA dispatch."""
    if arguments.get("block_table") is None:
        return False
    q, k, v = (arguments.get(name) for name in ("q", "k", "v"))
    if not all(isinstance(tensor, torch.Tensor) for tensor in (q, k, v)):
        return False
    if q.ndim != 3 or k.ndim != 4 or v.ndim != 4:
        return False
    layout = arguments.get("layout", "bshd")
    if layout not in ("bhsd", "bshd"):
        return False
    page_axis, head_axis = (2, 1) if layout == "bhsd" else (1, 2)
    if k.shape[page_axis] != 64 or q.shape[-1] != v.shape[-1]:
        return False
    max_q = arguments.get("max_seqlen_q")
    if max_q == 1:
        return True
    cu_seqlens_q = arguments.get("cu_seqlens_q")
    return (
        max_q is not None
        and 1 < max_q < 16
        and isinstance(cu_seqlens_q, torch.Tensor)
        and max_q * (cu_seqlens_q.shape[0] - 1) == q.shape[0]
        and max_q * q.shape[1] <= 64 * k.shape[head_axis]
    )


def _page_view(cache: torch.Tensor) -> tuple[torch.Tensor, int | None]:
    """Expose dense virtual pages for an interleaved K/V cache view.

    vLLM's fused cache stores K and V pages next to each other. The logical
    K/V views therefore have a page stride of two pages even though each page
    is dense internally. The vendor PA ABI only accepts a contiguous page
    tensor, so expose the intervening pages as a zero-copy view and remap the
    block table to the even/odd virtual page IDs. The cache allocation and
    writer views remain unchanged.
    """
    if cache.is_contiguous():
        return cache, 1
    if cache.ndim != 4 or cache.shape[0] == 0 or not cache[0].is_contiguous():
        raise ValueError("HCU PA requires dense contents within each KV page")
    page_elements = prod(cache.shape[1:])
    if cache.stride(0) < page_elements:
        raise ValueError("HCU PA KV pages overlap")
    if cache.stride(0) % page_elements:
        return cache, None
    ratio = cache.stride(0) // page_elements
    # Do not expose the trailing unused half-page after the final real page.
    shape = ((cache.shape[0] - 1) * ratio + 1, *cache.shape[1:])
    view = torch.as_strided(cache, shape, (page_elements, *cache.stride()[1:]))
    return view, ratio


def _native_pa_views_supported(
    key: torch.Tensor, key_ratio: int | None, value: torch.Tensor, value_ratio: int | None,
) -> bool:
    """Dense virtual views include all gaps between physical K/V pages."""
    if key_ratio != value_ratio:
        raise ValueError("HCU PA requires K and V to have the same page stride")
    return key_ratio is not None and max(
        key.numel() * key.element_size(), value.numel() * value.element_size(),
    ) <= torch.iinfo(torch.int32).max


def _native_pa_table(block_table: torch.Tensor, ratio: int | None) -> torch.Tensor:
    if ratio is not None and ratio != 1:
        block_table = block_table * ratio
    return block_table.contiguous()


def prepare_native_pa_pages(
    key_cache: torch.Tensor, value_cache: torch.Tensor, block_table: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Check the full cache span, optionally preparing virtual IDs for PA.

    Pack-only callers pass no table. Their kernel consumes the original cache
    strides and logical page IDs, but must satisfy the same address limit.
    """
    key, key_ratio = _page_view(key_cache)
    value, value_ratio = _page_view(value_cache)
    if not _native_pa_views_supported(key, key_ratio, value, value_ratio):
        return None
    table = None if block_table is None else _native_pa_table(block_table, key_ratio)
    return key, value, table


def _run_stride_aware_paged_attention(arguments: dict[str, Any]) -> Any:
    """Use Core's stride-aware FP8 kernel without copying the allocated cache."""
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from vllm.v1.kv_cache_interface import KVQuantMode

    if (
        arguments.get("dropout_p", 0.0) != 0.0
        or arguments.get("return_softmax_lse", False)
        or arguments.get("return_attn_probs", False)
        or arguments.get("q_v") is not None
        or arguments.get("cp_world_size", 1) != 1
    ):
        raise NotImplementedError(
            "HCU stride-aware PA fallback requires local inference without LSE/probabilities"
        )
    q, k, v = (arguments[name] for name in ("q", "k", "v"))
    if arguments.get("layout", "bshd") == "bhsd":
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    window = arguments.get("window_size") or (-1, -1)
    causal = arguments.get("causal", False)
    if not causal and (window[0] >= 0 or window[1] >= 0):
        raise NotImplementedError("HCU stride-aware PA requires global noncausal attention")
    slopes = arguments.get("alibi_slopes")
    if slopes is not None and slopes.ndim != 1:
        raise NotImplementedError("HCU stride-aware PA requires per-head ALiBi slopes")
    quantized = k.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    scales = {}
    for name in ("q_descale", "k_descale", "v_descale"):
        scale = arguments.get(name)
        if scale is not None and scale.numel() != 1:
            raise NotImplementedError("HCU stride-aware PA requires scalar descales")
        if scale is None and quantized:
            scale = torch.ones(1, device=q.device, dtype=torch.float32)
        scales[name] = scale.reshape(()) if scale is not None else None
    # BF16 Q also avoids the native FP8 probability-rounding error and works
    # for E5M2 queries when Core's platform default FP8 format is E4M3.
    if q.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        q = (q.float() * scales["q_descale"]).to(torch.bfloat16)
        scales["q_descale"] = None
    output = arguments.get("out")
    dtype = torch.bfloat16 if q.dtype in (
        torch.float8_e4m3fn, torch.float8_e5m2,
    ) else q.dtype
    native_output = (
        output if output is not None and output.is_contiguous()
        else torch.empty(q.shape, device=q.device, dtype=dtype)
    )
    scale = arguments.get("softmax_scale")
    unified_attention(
        q=q.contiguous(), k=k, v=v, out=native_output,
        cu_seqlens_q=arguments["cu_seqlens_q"].contiguous(),
        max_seqlen_q=arguments["max_seqlen_q"],
        seqused_k=arguments["seqused_k"].contiguous(),
        max_seqlen_k=arguments["max_seqlen_k"],
        softmax_scale=q.shape[-1] ** -0.5 if scale is None else scale,
        causal=causal, window_size=window,
        block_table=arguments["block_table"].contiguous(),
        softcap=arguments.get("softcap", 0.0), alibi_slopes=slopes,
        sinks=arguments.get("s_aux"),
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR if quantized else KVQuantMode.NONE,
        **scales,
    )
    if output is not None and output is not native_output:
        output.copy_(native_output)
        return output
    return native_output


def _run_gathered_paged_attention_with_lse(
    vendor: Callable[..., Any], arguments: dict[str, Any],
) -> Any:
    """Gather one active context at a time for the native B16 varlen LSE ABI.

    The cache stays quantized and strided. Scratch is bounded by one context,
    not by the allocated cache or batch size. Offsets/lengths remain on device
    so graph replay can change queries, sequence lengths and physical pages.
    """
    if (
        arguments.get("dropout_p", 0.0) != 0.0
        or arguments.get("return_attn_probs", False)
        or arguments.get("q_v") is not None
        or arguments.get("cp_world_size", 1) != 1
    ):
        raise NotImplementedError("HCU gathered PA supports inference LSE only")
    query, key, value = (arguments[name] for name in ("q", "k", "v"))
    if arguments.get("layout", "bshd") == "bhsd":
        key, value = key.transpose(1, 2), value.transpose(1, 2)
    quantized = key.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    scales = {}
    for name in ("q_descale", "k_descale", "v_descale"):
        scale = arguments.get(name)
        if scale is not None and scale.numel() != 1:
            raise NotImplementedError("HCU gathered PA requires scalar descales")
        scales[name] = scale.reshape(()) if scale is not None else None
    if query.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        query = query.float()
        if scales["q_descale"] is not None:
            query = query * scales["q_descale"]
        query = query.to(torch.bfloat16)
    output = arguments.get("out")
    if output is None:
        output = torch.empty_like(query, memory_format=torch.contiguous_format)
    cuq = arguments["cu_seqlens_q"]
    max_k = arguments["max_seqlen_k"]
    # Native varlen V tiles may read masked lanes up to the next 256-token
    # boundary. Initialize them (including the changed-length replay tail).
    padded_k = (max_k + 255) // 256 * 256
    page_size = key.shape[1]
    pages = min(arguments["block_table"].shape[1], (max_k + page_size - 1) // page_size)
    positions = torch.arange(query.shape[0], device=query.device)
    kv_positions = torch.arange(padded_k, device=query.device)
    page_positions = torch.arange(pages, device=query.device)
    lse = torch.empty((query.shape[1], query.shape[0]),
                      dtype=torch.float32, device=query.device)
    auxiliary = ()
    capacity = min(query.shape[0], arguments["max_seqlen_q"])
    compact_positions = torch.arange(capacity, device=query.device)
    for sequence in range(cuq.shape[0] - 1):
        length = arguments["seqused_k"][sequence]
        # Unused table entries need not contain valid page IDs.
        table = arguments["block_table"][sequence, :pages]
        table = torch.where(page_positions * page_size < length, table, 0).long()
        gathered = []
        for cache, name in ((key, "k_descale"), (value, "v_descale")):
            # Preserve FP8 encodings: do not ask a mixed-dtype native gather
            # to convert them. Index only active context pages, never all KV.
            data = cache.view(torch.uint8).index_select(0, table).view(cache.dtype)
            data = data.flatten(0, 1)[:max_k]
            if quantized:
                data = data.float()
                if scales[name] is not None:
                    data = data * scales[name]
            dense = torch.zeros((padded_k, *cache.shape[2:]),
                                dtype=query.dtype, device=query.device)
            dense[:data.shape[0]].copy_(data)
            dense.masked_fill_((kv_positions >= length)[:, None, None], 0)
            gathered.append(dense)
        indices = (compact_positions + cuq[sequence]).clamp(
            max=query.shape[0] - 1)
        compact_q = query.index_select(0, indices)
        native_out = torch.empty_like(compact_q)
        cu_k = torch.zeros(2, dtype=cuq.dtype, device=cuq.device)
        cu_k[1:2].copy_(length.reshape(1))
        native = dict(arguments, q=compact_q, k=gathered[0], v=gathered[1],
                      out=native_out, layout="bshd",
                      cu_seqlens_q=(cuq[sequence:sequence + 2] - cuq[sequence]).contiguous(),
                      cu_seqlens_k=cu_k, return_attn_probs=True,
                      q_descale=None, k_descale=None, v_descale=None)
        for name in ("block_table", "seqused_k", "return_softmax_lse", "scheduler_metadata"):
            native.pop(name, None)
        slopes = native.get("alibi_slopes")
        if slopes is not None and slopes.ndim == 2:
            native["alibi_slopes"] = slopes[sequence:sequence + 1]
        result = vendor(**native)
        if not isinstance(result, tuple) or len(result) < 2:
            raise RuntimeError("HCU gathered varlen did not return the requested LSE")
        produced, native_lse = result[:2]
        if arguments.get("s_aux") is None:
            # Native varlen uses +inf for fully masked rows. A DCP/cascade
            # merge needs log(0)=-inf, so an empty shard contributes no mass.
            empty = (length == 0).expand(capacity)
            if arguments.get("causal", False):
                qlength = cuq[sequence + 1] - cuq[sequence]
                empty = empty | (compact_positions < qlength - length)
            produced = produced.masked_fill(empty[:, None, None], 0)
            native_lse = native_lse.masked_fill(empty[None, :], float("-inf"))
        belongs = (positions >= cuq[sequence]) & (positions < cuq[sequence + 1])
        relative = (positions - cuq[sequence]).clamp(0, capacity - 1)
        torch.where(belongs[:, None, None], produced.index_select(0, relative),
                    output, out=output)
        torch.where(belongs[None, :], native_lse.index_select(1, relative), lse, out=lse)
        auxiliary = result[2:]
        if any(isinstance(tail, torch.Tensor) and tail.numel() for tail in auxiliary):
            raise NotImplementedError("HCU gathered PA requires empty probability output")
        del native, gathered, data, dense
    return output, lse, *auxiliary


def requires_e4m3_stride_aware_paged_attention(
    kv_cache_dtype: str | torch.dtype, head_size: int, num_kv_heads: int,
) -> bool:
    """This geometry needs Core's output-only kernel, not native FP8 PA."""
    return (
        kv_cache_dtype in ("fp8", "fp8_e4m3", torch.float8_e4m3fn)
        and head_size == 256
        and num_kv_heads == 4
    )


def _can_use_legacy_strided_e5m2_pa(vendor, arguments: dict[str, Any]) -> bool:
    q, k, v = (arguments[name] for name in ("q", "k", "v"))
    shape = (2, 64, 256) if arguments.get("layout") == "bhsd" else (64, 2, 256)
    return (
        legacy_pa_requested()
        and hcu_envs.optional_custom_op_enabled()
        # Folding a non-unit K scale into BF16 Q changes rounding relative
        # to Core's K dequantization, especially for cancelling dot products.
        and (arguments.get("k_descale") is None or legacy_k_scale_unit.get())
        and vendor is _flash_attn_varlen_func
        and q.shape[1:] == (16, 256)
        and q.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)
        and k.dtype == v.dtype == torch.float8_e5m2
        and k.shape[1:] == v.shape[1:] == shape
        and k.stride(0) == v.stride(0) == 2 * prod(shape)
        # Qualification retains an int32 logical cache extent, even though
        # interleaved physical pages can span almost 4 GiB. Larger logical
        # extents still use the guarded fallback.
        and k.numel() <= torch.iinfo(torch.int32).max
        and isinstance(arguments.get("seqused_k"), torch.Tensor)
        and q.shape[0] == arguments["seqused_k"].shape[0]
        and arguments.get("max_seqlen_q") == 1
        and arguments.get("causal", False) is True
        and tuple(arguments.get("window_size") or (-1, -1)) == (-1, -1)
        and arguments.get("dropout_p", 0.0) == 0.0
        and arguments.get("softcap", 0.0) == 0.0
        and arguments.get("cp_world_size", 1) == 1
        and not arguments.get("return_softmax_lse", False)
        and not arguments.get("return_attn_probs", False)
        and arguments.get("q_v") is None
        and arguments.get("s_aux") is None
        and arguments.get("alibi_slopes") is None
        and supports_legacy_strided_e5m2_pa(q.device)
    )


def run_paged_attention(
    vendor: Callable[..., Any], kwargs: dict[str, Any]
) -> Any:
    """Adapt decode and MTP calls to the contiguous vendor PA ABI."""
    if (
        kwargs.get("s_aux") is not None
        and kwargs.get("max_seqlen_q", 0) > 1
        and _uses_direct_paged_attention(kwargs)
    ):
        if kwargs.get("return_softmax_lse", False):
            return _run_gathered_paged_attention_with_lse(vendor, kwargs)
        return _run_stride_aware_paged_attention(kwargs)
    key_cache = kwargs.get("k")
    if kwargs.get("block_table") is not None and isinstance(key_cache, torch.Tensor):
        kv_heads = key_cache.shape[1 if kwargs.get("layout") == "bhsd" else 2]
        # PR #551 also excludes this E4M3 geometry from native PA: its
        # contiguous control fails non-unit-scale accuracy qualification.
        # Core's FP8 kernel keeps the original strided pages and applies scales.
        if requires_e4m3_stride_aware_paged_attention(
            key_cache.dtype, key_cache.shape[-1], kv_heads,
        ):
            return _run_stride_aware_paged_attention(kwargs)
    if kwargs.get("return_softmax_lse", False) and kwargs.get("block_table") is not None:
        # Check physical spans before the short-query heuristic. A cascade
        # shared prefix can have max_q >= 16 even though its suffix/DCP calls
        # are decode-shaped; both must keep 64-bit addressing and correct LSE.
        caches = (kwargs.get("k"), kwargs.get("v"))
        if all(isinstance(cache, torch.Tensor) and cache.ndim == 4 for cache in caches):
            if any(
                (1 + sum((size - 1) * stride for size, stride in zip(cache.shape, cache.stride())))
                * cache.element_size() > torch.iinfo(torch.int32).max
                for cache in caches
            ):
                return _run_gathered_paged_attention_with_lse(vendor, kwargs)
    # Match the vendor's 64-token direct-PA admission, including uniform MTP.
    if not _uses_direct_paged_attention(kwargs):
        return vendor(**kwargs)

    arguments = dict(kwargs)
    legacy_strided = False
    key, key_ratio = _page_view(arguments["k"])
    value, value_ratio = _page_view(arguments["v"])
    if not _native_pa_views_supported(key, key_ratio, value, value_ratio):
        # Virtual pages double the addressable span for fused K/V storage.
        # Avoid the vendor's signed-32-bit indexing limit and never copy the
        # full cache. LSE consumers need the bounded B16 varlen composition;
        # Core's stride-aware 64-bit kernel only returns attention output.
        if _can_use_legacy_strided_e5m2_pa(vendor, kwargs):
            # This build consumes real strided pages with wide addressing;
            # contiguous virtual-page indexing is a later native ABI. Keep
            # its original cache views/page IDs and the scalar adaptation
            # below, without exposing an oversized contiguous PA tensor.
            key, value, key_ratio = arguments["k"], arguments["v"], 1
            legacy_strided = True
        elif kwargs.get("return_softmax_lse", False):
            return _run_gathered_paged_attention_with_lse(vendor, kwargs)
        else:
            return _run_stride_aware_paged_attention(kwargs)
    arguments.update(k=key, v=value)

    arguments["block_table"] = _native_pa_table(arguments["block_table"], key_ratio)

    for name in (
        "q",
        "seqused_k",
        "cu_seqlens_q",
        "cu_seqlens_k",
        "alibi_slopes",
        "q_descale",
        "k_descale",
        "v_descale",
    ):
        tensor = arguments.get(name)
        if tensor is not None:
            arguments[name] = tensor.contiguous()

    output = arguments.get("out")
    if output is not None and not output.is_contiguous():
        arguments["out"] = torch.empty_like(
            output, memory_format=torch.contiguous_format
        )


    value_scale = None
    if key.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        # The native mixed-dtype PA path does not apply these descales.
        # Fold K's scalar into Q and V's scalar into the small output, as
        # in PR #551; never rescale or materialize the allocated KV cache.
        for name in ("q_descale", "k_descale", "v_descale"):
            descale = arguments.get(name)
            if descale is not None and descale.numel() != 1:
                raise NotImplementedError("HCU native PA requires scalar descales")
            if descale is not None:
                # Preserve FP32 promotion when scaling the output. A CPU scale
                # paired with a device tensor must remain a scalar.
                vector = name == "v_descale" and descale.device == arguments["q"].device
                arguments[name] = descale.reshape((1,) if vector else ())
        query = arguments["q"]
        if query.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            query = query.float()
            if arguments.get("q_descale") is not None:
                query = query * arguments["q_descale"]
            query = query.to(torch.bfloat16)
        if arguments.get("k_descale") is not None:
            query = (query.float() * arguments["k_descale"]).to(query.dtype)
        value_scale = arguments.get("v_descale")
        arguments.update(q=query, q_descale=None, k_descale=None, v_descale=None)
    result = vendor(**arguments)
    if value_scale is not None:
        produced = result[0] if isinstance(result, tuple) else result
        produced.mul_(value_scale)
    if legacy_strided:
        # The legacy combine kernel leaves empty-context rows undefined.
        # This path admits one query per sequence; normalize those rows on
        # device, including Graph padding, without reading lengths on CPU.
        produced = result[0] if isinstance(result, tuple) else result
        produced.masked_fill_(arguments["seqused_k"][:, None, None] == 0, 0.0)
    if output is not None and arguments.get("out") is not output:
        output.copy_(arguments["out"])
        if isinstance(result, tuple):
            return (output, *result[1:])
        return output
    return result


# The target vendor FlashAttention owns paged-to-contiguous workspace sizing
# and uses its native gather. Keep block_table and seqused_k on that path to
# avoid a slower plugin-side gather for long chunked prefill.
flash_attn_varlen_func = _with_kv_cache_layout(
    _flash_attn_varlen_func,
    "flash_attn_varlen_func",
)
hg_flash_attn_varlen_func = _with_kv_cache_layout(
    _hg_flash_attn_varlen_func,
    "hg_flash_attn_varlen_func",
)
varlen_fwd_unified = _with_kv_cache_layout(
    _varlen_fwd_unified,
    "varlen_fwd_unified",
)


def original_function_guard(function):
    """Detect both rebinding and in-place code replacement on a Python function."""
    code = function.__code__
    return lambda current: current is function and function.__code__ is code


# The layout adapter itself uses functools.wraps. Only its original, bare
# vendor implementation may be bypassed by the full-batch prefill kernels.
_is_native_vendor = (
    original_function_guard(_flash_attn_varlen_func)
    if inspect.isfunction(_flash_attn_varlen_func)
    and not hasattr(_flash_attn_varlen_func, "__wrapped__")
    and not _flash_attn_varlen_func.__closure__
    and _flash_attn_varlen_func.__code__.co_name == "flash_attn_varlen_func"
    and _flash_attn_varlen_func.__globals__.get("__name__") == "flash_attn.flash_attn_interface"
    else None
)
_is_native_layout = original_function_guard(flash_attn_varlen_func)
_is_native_paged_attention = original_function_guard(run_paged_attention)


def can_bypass_varlen(entry: Callable[..., Any]) -> bool:
    return (
        _is_native_vendor is not None
        and _is_native_layout(entry)
        and _is_native_vendor(getattr(entry, "__wrapped__", None))
        and _is_native_paged_attention(run_paged_attention)
    )


def can_use_paged_fp8_d192_fwd(
    key_cache: Tensor,
    value_cache: Tensor,
    out: Tensor,
    alibi_slopes: Tensor | None,
    softcap: float,
    s_aux: Tensor | None,
) -> bool:
    """Whether the paged FP8 head_dim-192 HG prefix kernel can serve a call."""
    return (
        key_cache.dtype == torch.float8_e4m3fn
        and value_cache.dtype == torch.float8_e4m3fn
        and key_cache.ndim == 4
        and key_cache.shape[-1] == 192
        and value_cache.shape[-1] == 192
        and key_cache.shape[1] in (64, 128)
        and out.dtype == torch.bfloat16
        and alibi_slopes is None
        and not softcap
        and (s_aux is None or s_aux.dtype == out.dtype)
        and get_kv_cache_layout() == "NHD"
    )


def paged_fp8_d192_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    block_table: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    window_size: list[int] | None,
    s_aux: Tensor | None = None,
) -> Tensor:
    """FP8 paged attention for head_dim 192 through the HG prefix kernel.

    varlen_fwd_unified sends this shape to two unsuitable kernels: decode
    (q_len <= 4) goes to paged_attention, which quantizes the per-partition
    *normalized* probabilities to e4m3 (most fall into the subnormal range,
    15-30% output error), and prefill goes to a contiguous FP8 path that only
    supports head_dim 128. The C++ varlen_fwd on the paged cache serves both
    with the HG prefix kernel (~2% error vs an exact reference on the same
    FP8 bytes), and only reads device-side lengths, so it is graph-safe.
    """
    window_left, window_right = (
        (window_size[0], window_size[1]) if window_size is not None else (-1, -1)
    )
    flash_attn_2_cuda.varlen_fwd(
        q.to(k.dtype),
        k,
        v,
        out,
        cu_seqlens_q,
        # cu_seqlens_k is unused with seqused_k but must be a tensor.
        cu_seqlens_q,
        seqused_k,
        None,  # leftpad_k
        block_table,
        None,  # alibi_slopes
        max_seqlen_q,
        max_seqlen_k,
        0.0,  # dropout
        softmax_scale,
        False,  # zero_tensors
        causal,
        window_left,
        window_right,
        0.0,  # softcap
        False,  # return_softmax
        None,  # q_descale
        None,  # k_descale
        None,  # v_descale
        None,  # generator
        s_aux,
    )
    return out


# Hcu doesn't use scheduler metadata (FA3 feature), provide stub
def get_scheduler_metadata(*args: Any, **kwargs: Any) -> None:  # type: ignore[misc]
    return None


def reshape_and_cache_flash(
    key: Tensor,
    value: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    slot_mapping: Tensor,
    kv_cache_dtype: str,
    k_scale: Tensor,
    v_scale: Tensor,
) -> None:
    """Write FlashAttention KV pages using the active physical layout.

    The native HCU writer follows vLLM's stride-aware cache contract for every
    supported cache dtype and both NHD and HND storage. Keep cache writes
    independent of the vendor AITER package; AITER is an MoE backend here.
    """
    operator_kv_cache_dtype = (
        "auto"
        if kv_cache_dtype in {"bfloat16", "float16"}
        else kv_cache_dtype
    )
    if hcu_envs.custom_ops_enabled():
        try:
            importlib.import_module("vllm_hcu.hcu_ops")
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "HCU FlashAttention cache writer requires the vllm_hcu.hcu_ops "
                "native extension; rebuild or reinstall vllm_hcu so the "
                "extension matches this source checkout"
            ) from exc
        cache_writer = getattr(
            getattr(torch.ops, "hcu_ops", None),
            "reshape_and_cache_flash",
            None,
        )
        if not callable(cache_writer):
            raise RuntimeError(
                "HCU FlashAttention cache writer requires "
                "torch.ops.hcu_ops.reshape_and_cache_flash; rebuild or "
                "reinstall vllm_hcu so the native extension matches this "
                "source checkout"
            )
    else:
        from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
            triton_reshape_and_cache_flash,
        )

        cache_writer = triton_reshape_and_cache_flash

    cache_writer(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        operator_kv_cache_dtype,
        k_scale,
        v_scale,
    )


def get_flash_attn_version(
    requires_alibi: bool = False, head_size: int | None = None
) -> int | None:
    return 2


def flash_attn_supports_fp8() -> bool:
    return True


def flash_attn_supports_sinks() -> bool:
    return True


def flash_attn_supports_mla():
    return False


def is_flash_attn_varlen_func_available() -> bool:
    return True


def flash_attn_supports_quant_query_input() -> bool:
    return True


def is_fa_version_supported(fa_version: int) -> bool:
    return False
