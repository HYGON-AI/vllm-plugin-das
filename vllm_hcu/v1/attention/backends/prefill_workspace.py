# SPDX-License-Identifier: Apache-2.0
"""Use allocator-backed scratch space for gfx936 BF16 paged prefill."""

from functools import cache
from threading import get_ident
from typing import Any

import torch

# Keep the vendor's allocation floor. Never size the workspace from a device scalar.
_CAPACITY = 262144
_TILE = 256
_MAX_SPAN = 20_000 * 2 * 64 * 2 * 256  # Qualified interleaved cache in elements.
# Only accept the ordinary decoder call. New vendor options must stay on
# the original wrapper until their semantics have been checked.
_ARGUMENTS = frozenset({
    "q", "k", "v", "out", "layout", "cu_seqlens_q", "max_seqlen_q", "max_seqlen_k",
    "seqused_k", "block_table", "causal", "softmax_scale", "window_size", "softcap",
    "fa_version", "alibi_slopes", "scheduler_metadata", "s_aux", "dropout_p",
    "q_descale", "k_descale", "v_descale",
})


@cache
def _is_gfx936(device: torch.device) -> bool:
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx936"


def _supported(args: dict[str, Any]) -> bool:
    max_q, max_k = args.get("max_seqlen_q"), args.get("max_seqlen_k")
    if type(max_q) is not int or type(max_k) is not int or not 16 <= max_q <= max_k:
        return False
    scale = args.get("softmax_scale")
    if scale is not None and type(scale) not in (int, float):
        return False
    window = args.get("window_size")
    if window is not None and not (
        isinstance(window, (tuple, list)) and len(window) == 2
        and all(type(side) is int and side == -1 for side in window)
    ):
        return False
    if (
        not _ARGUMENTS.issuperset(args)
        or args.get("layout") != "bshd"
        or type(args.get("fa_version", 2)) is not int or args.get("fa_version", 2) != 2
        or args.get("causal") is not True
        or any(type(args.get(n, 0)) not in (int, float) or args.get(n, 0) != 0
               for n in ("dropout_p", "softcap"))
        or any(args.get(n) is not None for n in ("s_aux", "alibi_slopes", "scheduler_metadata"))
    ):
        return False

    q, k, v, out = (args.get(name) for name in ("q", "k", "v", "out"))
    if not isinstance(q, torch.Tensor):
        return False
    if not all(
        isinstance(t, torch.Tensor) and t.device == q.device
        and t.dtype == torch.bfloat16 and not t.requires_grad
        for t in (q, k, v, out)
    ):
        return False
    if (
        q.ndim != 3 or q.shape[1:] != (16, 256) or not q.is_contiguous()
        or out.shape != q.shape or not out.is_contiguous()
        or k.ndim != 4 or k.shape[1:] != (64, 2, 256) or v.shape != k.shape
        or k.stride()[1:] != (512, 256, 1) or v.stride() != k.stride()
        or k.stride(0) < 64 * 512 or not 0 < k.shape[0] * k.stride(0) <= _MAX_SPAN
    ):
        return False

    cu, lengths, table = (args.get(n) for n in ("cu_seqlens_q", "seqused_k", "block_table"))
    if not all(
        isinstance(t, torch.Tensor) and t.device == q.device
        and t.dtype == torch.int32 and t.is_contiguous()
        for t in (cu, lengths, table)
    ):
        return False
    rows = lengths.numel()
    if (
        lengths.ndim != 1 or cu.shape != (rows + 1,)
        or table.ndim != 2 or table.shape[0] != rows or table.shape[1] * 64 < max_k
        or not 1 <= rows <= 64 or rows * max_k > _CAPACITY
        or not max_q <= q.shape[0] <= rows * max_q
    ):
        return False
    for name in ("q_descale", "k_descale", "v_descale"):
        scale = args.get(name)
        if scale is not None and not (
            isinstance(scale, torch.Tensor) and scale.device == q.device
            and scale.dtype == torch.float32 and scale.numel() == 1
        ):
            return False
    return True


def try_prefill_workspace(args: dict[str, Any]):
    if not torch.is_inference_mode_enabled() or not _supported(args) or not args["q"].is_cuda:
        return NotImplemented

    import flash_attn_2_cuda as native
    from vllm.forward_context import get_forward_context, is_forward_context_available

    q = args["q"]
    if (
        not is_forward_context_available()
        or not callable(getattr(native, "pagedkv_to_contiguouskv", None))
        or not callable(getattr(native, "varlen_fwd", None))
        or q.device.index != torch.cuda.current_device()
        or not _is_gfx936(q.device)
        or torch.cuda.is_current_stream_capturing()
    ):
        return NotImplemented

    # Only the owner is kept across layers. Pinning K/V on the context would
    # overlap the next MoE layer or a vendor fallback's own 512 MiB scratch.
    context = get_forward_context()
    owner = (get_ident(), q.device, torch.cuda.current_stream(q.device).cuda_stream)
    if vars(context).setdefault("_hcu_prefill_owner", owner) != owner:
        return NotImplemented

    # Let the stream-aware caching allocator recycle these between calls.
    # Gather overwrites the packed prefix. Only masked tail lanes need zeros.
    bound = args["seqused_k"].numel() * args["max_seqlen_k"]
    shape = (max(_CAPACITY, bound + _TILE), 2, 256)
    k = q.new_empty(shape)
    v = q.new_empty(shape)
    cu_q = args["cu_seqlens_q"]
    cu_k = torch.empty_like(cu_q)
    native.pagedkv_to_contiguouskv(
        k, v, args["k"], args["v"], args["block_table"], args["seqused_k"],
        cu_k, args["max_seqlen_k"], 2,
    )
    # Masked lanes can still read the final tile. Its start depends on the
    # actual gathered length, even if max_seqlen_k is much larger.
    tail = torch.arange(_TILE, device=q.device) + cu_k[-1]
    k.index_fill_(0, tail, 0)
    v.index_fill_(0, tail, 0)
    out = args["out"]
    scale = args.get("softmax_scale")
    result = native.varlen_fwd(
        q, k, v, out, cu_q, cu_k, None, None, None, None,
        args["max_seqlen_q"], args["max_seqlen_k"], 0.0,
        q.shape[-1] ** -0.5 if scale is None else scale,
        False, True, -1, -1, 0.0, False,
        args.get("q_descale"), args.get("k_descale"), args.get("v_descale"),
        None, None,
    )[0]
    if result is not out:
        out.copy_(result)
    return out
