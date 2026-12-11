# SPDX-License-Identifier: Apache-2.0
"""Native 128-page E4M3 attention for the Qwen3-VL gfx946 candidate."""

import os
import sys

import torch
from vllm.logger import init_logger

from .qwen3_vl_e4m3 import _native_binary_matches, padded_batches


BINARY_DIGEST = "102367cd3e9c8e07a21daea64cc7afd428b1b83496073b291f045a949631e131"
_COMPATIBLE_DIGESTS = {
    BINARY_DIGEST,
    "9e5c749ce9e42e5e23a794db65290f15e9c720eb43200534659182c59477586a",
}
PAGE_SIZE = 128
FP8 = torch.float8_e4m3fn
DECODE_MAX_Q = 16
logger = init_logger("vllm.hcu.qwen3_vl_gfx946")


def opted_in():
    return os.getenv("HCU_VLLM_QWEN3_VL_GFX946") == "1"


def on_device():
    if not opted_in() or not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return getattr(props, "gcnArchName", "").split(":", 1)[0] == "gfx946"


def native_binary():
    native = sys.modules.get("flash_attn_2_cuda")
    return on_device() and any(map(_native_binary_matches, _COMPATIBLE_DIGESTS)) and all(
        callable(getattr(native, name, None)) for name in (
            "fp8_prefix_decode_varlen_fwd", "fp8_prefix_prefill_varlen_fwd", "fp8_varlen_fwd",
        )
    )


def native_padding_batches():
    if os.getenv("HCU_VLLM_QWEN3_VL_PADDED_DECODE_BINARY") not in _COMPATIBLE_DIGESTS:
        return frozenset()
    return padded_batches()


def _quantize(tensor, scale):
    limit = torch.finfo(FP8).max
    return (tensor.float() / scale).clamp(-limit, limit).to(FP8)


def _write(vendor, args):
    result = vendor(**args)
    if result.data_ptr() != args["out"].data_ptr():
        args["out"].copy_(result)


def _paged(vendor, args, padding):
    widths = args["max_seqlen_q"]
    q = args["q"]
    rows = args["seqused_k"].shape[0]
    if widths == 1 and q.shape[0] == rows and rows in padding:
        # FP8 duplicate Q2 on gfx946 keeps the final row's causal visibility.
        logger.info_once("Qwen3-VL gfx946 native padded decode")
        padded = torch.stack((q, q), dim=1).flatten(0, 1)
        out = args["out"].new_empty(padded.shape)
        _write(vendor, dict(args, q=padded, out=out, max_seqlen_q=2,
                            cu_seqlens_q=args["cu_seqlens_q"] * 2))
        args["out"].copy_(out.view(rows, 2, *q.shape[1:])[:, 1])
        return

    k, v = args["k"], args["v"]
    if widths <= DECODE_MAX_Q:
        logger.info_once("Qwen3-VL gfx946 native paged decode with query width %d", widths)
        # Keep the original physical page IDs and page strides on decode.
        _write(vendor, args)
        return

    # The prefix-prefill ABI needs contiguous BSHD. Gather only addressed
    # pages, in bounded row groups; ordinary decode replays never enter here.
    logger.info_once("Qwen3-VL gfx946 bounded cached prefill")
    scratch_mib = int(os.getenv("VLLM_HCU_E4M3_PREFILL_SCRATCH_MIB", "64"))
    if not 64 <= scratch_mib <= 1024:
        raise ValueError("E4M3 scratch budget must lie within 64..1024 MiB")
    pages = (args["max_seqlen_k"] + PAGE_SIZE - 1) // PAGE_SIZE
    bytes_per_row = pages * (k[0].numel() * k.element_size()
                             + v[0].numel() * v.element_size())
    chunk_rows = max(1, (scratch_mib * 1024**2) // (2 * bytes_per_row))
    offsets = args["cu_seqlens_q"].tolist()
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        q_start, q_stop = offsets[start], offsets[stop]
        if q_start == q_stop:
            continue
        table = args["block_table"][start:stop, :pages]
        lengths = args["seqused_k"][start:stop]
        columns = torch.arange(table.shape[1], device=table.device)
        valid = columns * PAGE_SIZE < lengths[:, None]
        ids = table.masked_fill(~valid, 0).flatten().long()
        compact = torch.arange(ids.numel(), device=table.device, dtype=table.dtype).view_as(table)
        _write(vendor, dict(
            args, q=q[q_start:q_stop], out=args["out"][q_start:q_stop],
            cu_seqlens_q=args["cu_seqlens_q"][start:stop + 1] - q_start,
            seqused_k=lengths, block_table=compact, layout="bshd",
            k=k.index_select(0, ids).transpose(1, 2).contiguous(),
            v=v.index_select(0, ids).transpose(1, 2).contiguous(),
        ))


def dispatch(vendor, args, fresh_key, fresh_value, runs, *, padding):
    # Q is already quantized by the standard FP8 attention layer on gfx946.
    if not runs:
        _paged(vendor, args, padding)
        return
    for mode, first, last, start, stop, width, max_k in runs:
        part = dict(args, q=args["q"][start:stop], out=args["out"][start:stop],
                    max_seqlen_q=width, max_seqlen_k=max_k,
                    cu_seqlens_q=args["cu_seqlens_q"][first:last + 1] - start,
                    seqused_k=args["seqused_k"][first:last],
                    block_table=args["block_table"][first:last])
        if mode == "fresh" and fresh_key.dtype == fresh_value.dtype == torch.bfloat16:
            logger.info_once("Qwen3-VL gfx946 fresh FP8 prefill")
            # Consume the current projections without reading back their KV
            # pages. Use E4M3 Q/K/V and the same scalar descales as paged FA.
            _write(vendor, dict(
                part, k=_quantize(fresh_key[start:stop], part["k_descale"]),
                v=_quantize(fresh_value[start:stop], part["v_descale"]),
                block_table=None, seqused_k=None, layout="bshd",
                cu_seqlens_k=part["cu_seqlens_q"],
            ))
            continue
        _paged(vendor, part, padding)
