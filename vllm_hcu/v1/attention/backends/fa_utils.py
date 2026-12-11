# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
import functools
import importlib
import inspect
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
from vllm.logger import init_logger
from vllm_hcu.platforms import envs as hcu_envs
from vllm_hcu.v1.attention.kv_cache_layout import get_kv_cache_layout
from vllm_hcu.v1.attention._flash_attn_compat import (
    require_compatible_flash_attn as _require_compatible_flash_attn,
)

_require_compatible_flash_attn()

logger = init_logger(__name__)


def _flash_attn_layout() -> str:
    cache_layout = get_kv_cache_layout()
    if cache_layout == "HND":
        return "bhsd"
    if cache_layout == "NHD":
        return "bshd"
    raise ValueError(f"Unknown cache layout format {cache_layout}.")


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


def _gfx946_paged_b16_fwd(parameters: dict[str, Any]):
    """Adapt 64-token KV pages to the gfx946 wheel's native FlashAttention."""
    if (
        parameters.get("q_v") is not None
        or parameters.get("s_aux") is not None
        or parameters.get("cp_world_size", 1) != 1
        or parameters.get("return_attn_probs", False)
        or parameters.get("dropout_p", 0.0) != 0.0
    ):
        raise NotImplementedError("gfx946 FlashAttention adapter requires local B16 inference")
    if torch.cuda.is_current_stream_capturing():
        raise NotImplementedError("gfx946 FlashAttention adapter requires eager execution")

    query = parameters["q"]
    key, value = parameters["k"], parameters["v"]
    output = parameters.get("out")
    if output is None:
        output = torch.empty_like(query, memory_format=torch.contiguous_format)
    need_lse = parameters.get("return_softmax_lse", False)
    lse = (
        torch.empty((query.shape[1], query.shape[0]), device=query.device, dtype=torch.float32)
        if need_lse else None
    )
    softcap = parameters.get("softcap", 0.0)
    window = parameters.get("window_size") or (-1, -1)
    causal = parameters.get("causal", False)
    slopes = parameters.get("alibi_slopes")
    scale = parameters.get("softmax_scale")
    if scale is None:
        scale = query.shape[-1] ** -0.5

    cu_q = parameters["cu_seqlens_q"]
    kv_lengths = parameters["seqused_k"]
    offsets, lengths = cu_q.tolist(), kv_lengths.tolist()
    for row, kv_length in enumerate(lengths):
        start, end = offsets[row:row + 2]
        query_length = end - start
        if query_length == 0:
            continue
        if kv_length == 0:
            output[start:end].zero_()
            if lse is not None:
                lse[:, start:end].fill_(float("-inf"))
            continue

        pages = parameters["block_table"][row, :(kv_length + 63) // 64].long()
        k = key.index_select(0, pages).flatten(0, 1)
        v = value.index_select(0, pages).flatten(0, 1)
        q = query[start:end].contiguous()
        row_slopes = slopes[row:row + 1] if slopes is not None and slopes.ndim == 2 else slopes

        if query_length > 16 and query_length == kv_length and not need_lse:
            from flash_attn import flash_attn_func

            result = flash_attn_func(
                q.unsqueeze(0), k[:kv_length].unsqueeze(0), v[:kv_length].unsqueeze(0),
                softmax_scale=scale, causal=causal, window_size=window, softcap=softcap,
                alibi_slopes=row_slopes, layout="bshd",
            )
            output[start:end].copy_(result[0])
            continue

        # The wheel's native prefix-decode kernel takes contiguous, 128-token
        # BSHD pages. Repack only this request's pages. Each short causal
        # query chunk sees the KV prefix ending at its own final query token.
        if k.shape[0] % 128:
            k = torch.cat((k, torch.zeros_like(k[:64])))
            v = torch.cat((v, torch.zeros_like(v[:64])))
        k, v = (tensor.unflatten(0, (-1, 128)) for tensor in (k, v))
        page_table = torch.arange(k.shape[0], device=cu_q.device, dtype=cu_q.dtype)[None]
        for lo in range(0, query_length, 16):
            hi = min(query_length, lo + 16)
            remaining = query_length - hi if causal else 0
            cu_chunk = cu_q.new_tensor([0, hi - lo])
            valid_k = kv_lengths[row:row + 1] - remaining
            result = flash_attn_2_cuda.prefix_decode_varlen_fwd(
                q[lo:hi], k, v, None, cu_chunk, None, valid_k, row_slopes,
                page_table, hi - lo, kv_length - remaining, 0.0, scale, False,
                causal, window[0], 0 if causal else window[1], softcap, need_lse, 1,
            )
            output[start + lo:start + hi].copy_(result[0])
            if lse is not None:
                lse[:, start + lo:start + hi].copy_(result[1].reshape(query.shape[1], hi - lo))
    return (output, lse) if need_lse else output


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
        # 128-token pages skip the 64-page adapters below, so nothing else
        # strips the layer scales before the vendor paged ABI, which rejects
        # q/k/v_descale for f16/bf16 caches.
        if (
            isinstance(key_cache, torch.Tensor)
            and key_cache.ndim == 4
            and key_cache.dtype in (torch.bfloat16, torch.float16)
        ):
            positional = list(args)
            for parameter in ("q_descale", "k_descale", "v_descale"):
                position = descale_positions.get(parameter)
                if position is not None and len(positional) > position:
                    positional[position] = None
                else:
                    kwargs[parameter] = None
            args = tuple(positional)
        # vLLM's [block, K/V, token, head, channel] allocation interleaves
        # K/V pages. Its unbound caches are strided even in native NHD/HND
        # order. The gfx938 direct PA ABI rejects those views. The B16 D128
        # prefix kernel accepts their strides, so retain the original logical
        # bshd views instead of materializing the entire cache each decode.
        if (
            isinstance(key_cache, torch.Tensor)
            and key_cache.ndim == 4
            and key_cache.shape[1] == 64
            and key_cache.shape[-1] in (128, 256)
            and key_cache.dtype in (torch.bfloat16, torch.float16)
        ):
            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            parameters = dict(bound.arguments)
            for parameter in signature.parameters.values():
                if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                    parameters.update(parameters.pop(parameter.name, {}))
            q, v = parameters.get("q"), parameters.get("v")
            cu = parameters.get("cu_seqlens_q")
            max_q = parameters.get("max_seqlen_q", 0)
            native_signature = flash_attn_2_cuda.varlen_fwd.__doc__ or ""
            prefix_decode = getattr(flash_attn_2_cuda, "prefix_decode_varlen_fwd", None)
            prefix_signature = getattr(prefix_decode, "__doc__", "") or ""
            if (
                "seqused_k:" in native_signature
                and "block_table:" not in native_signature
                and "block_table:" in prefix_signature
                and "layout:" in prefix_signature
                and isinstance(parameters.get("block_table"), torch.Tensor)
            ):
                return _gfx946_paged_b16_fwd(parameters)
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


def _gather_prefill_pages(arguments: dict[str, Any]) -> dict[str, Any] | None:
    """Materialize the active 128-token pages for the vendor prefill ABI.

    The gfx946 prefix-prefill kernel requires physically contiguous Q/K/V. A
    128-token page is also the fused K/V allocation unit, so the logical K/V
    views carry a two-page stride and fail that check. Queries of at most 16
    tokens stay on the prefix-decode kernel, which accepts the strides; only
    the prefill kernel needs a copy. Gather the pages this batch reads and
    remap the table, so the copy is bounded by the request, not the cache.
    """
    q, k, v = (arguments.get(name) for name in ("q", "k", "v"))
    table, seqused = arguments.get("block_table"), arguments.get("seqused_k")
    if not all(isinstance(tensor, torch.Tensor) for tensor in (q, k, v, table, seqused)):
        return None
    if arguments.get("layout", "bshd") != "bshd":
        return None
    if q.ndim != 3 or k.ndim != 4 or k.shape != v.shape:
        return None
    page = k.shape[1]
    if page != 128 or k.is_contiguous():
        return None
    max_q = arguments.get("max_seqlen_q")
    if max_q is None or int(max_q) <= 16:
        return None
    # Only the leading ceil(seqused_k / page) table entries are real; the rest
    # may hold stale page IDs that must not be pulled into the copy.
    per_row = (seqused.long() + page - 1) // page
    used = torch.arange(table.shape[1], device=table.device) < per_row[:, None]
    ids = table.long()[used]
    if ids.numel() == 0:
        return None
    unique, inverse = torch.unique(ids, return_inverse=True)
    remapped = torch.zeros_like(table)
    remapped[used] = inverse.to(table.dtype)
    prepared = dict(arguments)
    prepared.update(
        q=q.contiguous(),
        k=k.index_select(0, unique).contiguous(),
        v=v.index_select(0, unique).contiguous(),
        block_table=remapped.contiguous(),
    )
    return prepared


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
        scales[name] = scale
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
        scales[name] = scale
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


def run_paged_attention(
    vendor: Callable[..., Any], kwargs: dict[str, Any], *, allow_large_e4m3: bool = False,
    q1_descale: torch.Tensor | None = None,
) -> Any:
    """Adapt decode and MTP calls to the contiguous vendor PA ABI."""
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
        if q1_descale is not None:
            raise ValueError("Q1-compatible verification requires direct paged attention")
        prefill = _gather_prefill_pages(kwargs)
        if prefill is not None:
            return vendor(**prefill)
        return vendor(**kwargs)

    arguments = dict(kwargs)
    key, key_ratio = _page_view(arguments["k"])
    value, value_ratio = _page_view(arguments["v"])
    if key_ratio != value_ratio:
        raise ValueError("HCU PA requires K and V to have the same page stride")
    oversized = max(key.numel() * key.element_size(), value.numel() * value.element_size()) > torch.iinfo(torch.int32).max
    verified_large = (
        allow_large_e4m3 and key_ratio == 2
        and kwargs.get("layout") == "bhsd"
        and key.dtype == value.dtype == torch.float8_e4m3fn
        and key.shape[1:] == value.shape[1:] == (8, 64, 128)
        and kwargs["q"].dtype == torch.bfloat16
        and kwargs["q"].shape[1:] == (32, 128)
        and 1 <= kwargs["max_seqlen_q"] <= 4
        and 1 <= kwargs["max_seqlen_k"] <= 8192
        and kwargs.get("causal") is True
        and kwargs.get("window_size", (-1, -1)) == (-1, -1)
        and kwargs.get("softcap", 0.0) == 0.0
        and not kwargs.get("return_softmax_lse", False)
        and not kwargs.get("return_attn_probs", False)
        and all(kwargs.get(name) is None for name in
                ("q_descale", "k_descale", "v_descale", "alibi_slopes", "s_aux"))
    )
    if q1_descale is not None and (
        not verified_large or arguments["max_seqlen_q"] != 2
        or q1_descale.dtype != torch.float32 or q1_descale.numel() != 1
        or q1_descale.device != arguments["q"].device
    ):
        raise ValueError("Q1-compatible verification requires qualified gfx938 E4M3")
    if key_ratio is None or (oversized and not verified_large):
        # Virtual pages double the addressable span for fused K/V storage.
        # Avoid the vendor's signed-32-bit indexing limit and never copy the
        # full cache. LSE consumers need the bounded B16 varlen composition;
        # Core's stride-aware 64-bit kernel only returns attention output.
        if kwargs.get("return_softmax_lse", False):
            return _run_gathered_paged_attention_with_lse(vendor, kwargs)
        return _run_stride_aware_paged_attention(kwargs)
    arguments.update(k=key, v=value)

    block_table = arguments["block_table"]
    if key_ratio is not None and key_ratio != 1:
        block_table = block_table * key_ratio
    arguments["block_table"] = block_table.contiguous()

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
    if q1_descale is not None:
        # The qualified legacy ABI uses the optional descale's presence to
        # select the Q1 kernel. It does not read this unit sentinel for BF16 Q.
        arguments["q_descale"] = q1_descale
    result = vendor(**arguments)
    if q1_descale is not None:
        from .qwen3_vl_e4m3 import repair_q2_residual_boundary

        repair_q2_residual_boundary(vendor, arguments, result)
    if value_scale is not None:
        produced = result[0] if isinstance(result, tuple) else result
        produced.mul_(value_scale)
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


@functools.lru_cache(maxsize=None)
def _extension_targets(path: str) -> frozenset[str]:
    """Architectures the extension was compiled for.

    A hcu_ops build for another target loads without complaint and launches no
    kernel, so the caller has to compare this against the live device.
    """
    try:
        import re

        with open(path, "rb") as handle:
            blob = handle.read()
    except OSError:
        return frozenset()
    return frozenset(
        match.decode() for match in re.findall(rb"gfx[0-9a-f]{3,4}", blob)
    )


@functools.lru_cache(maxsize=None)
def _device_arch() -> str:
    arch = getattr(
        torch.cuda.get_device_properties(torch.cuda.current_device()),
        "gcnArchName",
        "",
    )
    return arch.split(":")[0]


def _native_writer_supports_device(module: Any) -> bool:
    path = getattr(module, "__file__", None)
    device_arch = _device_arch()
    if path is None or not device_arch:
        return False
    return device_arch in _extension_targets(path)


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
    # A hcu_ops build compiled for another architecture loads fine and then
    # launches no kernel at all: the cache keeps whatever it had and every
    # layer silently attends over stale pages. Fall back to the Triton scatter
    # when the extension carries no code object for this device.
    if hcu_envs.custom_ops_enabled():
        module = importlib.import_module("vllm_hcu.hcu_ops")
        if _native_writer_supports_device(module):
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
            logger.warning_once(
                "vllm_hcu.hcu_ops carries no code object for %s; the KV cache "
                "will be written by the Triton scatter. Rebuild the extension "
                "with PYTORCH_ROCM_ARCH=%s to use the native writer.",
                _device_arch() or "this device",
                _device_arch() or "<arch>",
            )
            from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
                triton_reshape_and_cache_flash,
            )

            cache_writer = triton_reshape_and_cache_flash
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
