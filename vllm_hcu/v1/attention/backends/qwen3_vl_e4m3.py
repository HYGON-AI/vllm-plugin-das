"""E4M3 paged decode and native byte gather for BF16/FP16 prefill.

The vendor paged-prefill wrapper casts Q to the cache dtype. Its E4M3
kernel only implements head size 128; its mixed-dtype gather does not
preserve E4M3 values. Use Core's byte-preserving gather and Torch's explicit
E4M3 conversion before the vendor's ordinary unquantized varlen attention.
Allocation uses static metadata; cumulative lengths stay on the device.
"""

import hashlib
import os
import sys
from collections.abc import Callable
from functools import lru_cache
from itertools import groupby
from typing import Any

import torch
from vllm import envs
from vllm.triton_utils import tl, triton

# Target the combined FP8 gathers and BF16/FP16 conversions. A single
# context can exceed this target, but batch size must never multiply it.
_PREFILL_SCRATCH_TARGET_BYTES = 64 * 1024**2
# The vendor's varlen tiles can load masked V lanes past the final real
# token, including during changed-length Graph replay. Give its largest
# 256-token tile initialized backing storage; masked NaNs still taint PV.
_VARLEN_KV_TILE = 256


def _padded_max_k(max_k: int) -> int:
    return ((max_k + _VARLEN_KV_TILE - 1) // _VARLEN_KV_TILE) * _VARLEN_KV_TILE


@triton.jit
def _gather_e4m3_chunk(
    key, value, gathered_key, gathered_value, table, cumulative,
    K_PAGE: tl.constexpr, K_TOKEN: tl.constexpr, K_HEAD: tl.constexpr,
    V_PAGE: tl.constexpr, V_TOKEN: tl.constexpr, V_HEAD: tl.constexpr,
    TABLE_ROW: tl.constexpr, TABLE_COLUMN: tl.constexpr,
    PAGE_SIZE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    batch = tl.program_id(1)
    head = tl.program_id(2)
    first_token = tl.program_id(0) * ROWS
    first_output = tl.load(cumulative + batch)
    length = tl.load(cumulative + batch + 1) - first_output
    if first_token < length:
        page = tl.load(table + batch * TABLE_ROW + (first_token // PAGE_SIZE) * TABLE_COLUMN)
        page = page.to(tl.int64)
        token = first_token + tl.arange(0, ROWS)
        slot = token % PAGE_SIZE
        dim = tl.arange(0, DIM)
        mask = token[:, None] < length
        k = tl.load(key + page * K_PAGE + slot[:, None] * K_TOKEN + head * K_HEAD + dim[None, :],
                    mask)
        v = tl.load(value + page * V_PAGE + slot[:, None] * V_TOKEN + head * V_HEAD + dim[None, :],
                    mask)
        destination = ((first_output + token[:, None]) * HEADS + head) * DIM + dim[None, :]
        tl.store(gathered_key + destination, k.to(tl.float32), mask)
        tl.store(gathered_value + destination, v.to(tl.float32), mask)


@triton.jit
def _zero_e4m3_tail(key, value, cumulative, BATCH: tl.constexpr,
                    CAPACITY: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    last_token = tl.load(cumulative + BATCH)
    offset = (last_token * WIDTH + tl.program_id(0) * BLOCK
              + tl.arange(0, BLOCK))
    mask = offset < CAPACITY * WIDTH
    tl.store(key + offset, 0, mask)
    tl.store(value + offset, 0, mask)


def _can_fuse_e4m3(key, value) -> bool:
    return (
        key.device.type == "cuda"
        and key.dtype == value.dtype == torch.float8_e4m3fn
        and key.shape[1:] == value.shape[1:] == (64, 8, 128)
        and key.stride(-1) == value.stride(-1) == 1
    )


def _fused_gather_e4m3(key, value, table, cumulative, max_k, capacity, dtype):
    batch = cumulative.shape[0] - 1
    page_size, heads, dim = key.shape[1:]
    shape = (capacity, heads, dim)
    gathered_key = torch.empty(shape, dtype=dtype, device=key.device)
    gathered_value = torch.empty_like(gathered_key)
    rows = 32
    _gather_e4m3_chunk[(triton.cdiv(max_k, rows), batch, heads)](
        key, value, gathered_key, gathered_value, table, cumulative,
        *key.stride()[:3], *value.stride()[:3], *table.stride(),
        page_size, heads, dim, rows, num_warps=4,
    )
    # Native varlen V loads can address masked positions in the final tile.
    # Unused capacity beyond this tile is never accessed by the vendor.
    width = heads * dim
    block = 1024
    _zero_e4m3_tail[(triton.cdiv((_VARLEN_KV_TILE - 1) * width, block),)](
        gathered_key, gathered_value, cumulative, batch, capacity, width, block,
        num_warps=4,
    )
    return gathered_key, gathered_value


def _prefill_chunk(vendor: Callable[..., Any], kwargs: dict[str, Any], *,
                   fused_gather: bool = False) -> Any:
    from vllm._custom_ops import cp_gather_cache

    query, key, value = (kwargs[name] for name in ("q", "k", "v"))
    if kwargs["layout"] == "bhsd":
        key, value = key.transpose(1, 2), value.transpose(1, 2)
    batch = kwargs["cu_seqlens_q"].shape[0] - 1
    max_k = kwargs["max_seqlen_k"]
    capacity = (batch - 1) * max_k + _padded_max_k(max_k)
    cumulative = torch.zeros_like(kwargs["cu_seqlens_q"])
    torch.cumsum(kwargs["seqused_k"], dim=0, out=cumulative[1:])
    table = kwargs["block_table"].contiguous()
    if fused_gather and 0 < max_k <= 8192 and _can_fuse_e4m3(key, value):
        gathered_k, gathered_v = _fused_gather_e4m3(
            key, value, table, cumulative, max_k, capacity, query.dtype,
        )
    else:
        shape = (capacity, key.shape[2], key.shape[3])
        # Initialize unused capacity before native Torch conversion.
        gathered_k = torch.zeros(shape, dtype=key.dtype, device=key.device)
        gathered_v = torch.zeros_like(gathered_k)
        for head in range(key.shape[2]):
            cp_gather_cache(key[:, :, head, :], gathered_k[:, head, :],
                            table, cumulative, batch)
            cp_gather_cache(value[:, :, head, :], gathered_v[:, head, :],
                            table, cumulative, batch)
        gathered_k, gathered_v = gathered_k.to(query.dtype), gathered_v.to(query.dtype)
    output = kwargs["out"]
    native_output = (output if output.is_contiguous() else torch.empty_like(
        output, memory_format=torch.contiguous_format))
    arguments = dict(kwargs, q=query.contiguous(), out=native_output,
                     cu_seqlens_q=kwargs["cu_seqlens_q"].contiguous(),
                     k=gathered_k, v=gathered_v, cu_seqlens_k=cumulative)
    for name in ("block_table", "seqused_k", "layout"):
        arguments.pop(name, None)
    wants_lse = arguments.pop("return_softmax_lse", False)
    if wants_lse:
        arguments["return_attn_probs"] = True
    result = vendor(**arguments)
    produced = result[0] if isinstance(result, tuple) else result
    if produced.data_ptr() != output.data_ptr():
        output.copy_(produced)
    if isinstance(result, tuple):
        return (output, *result[1:])
    return output


def _prefill(
    vendor: Callable[..., Any],
    kwargs: dict[str, Any],
    *,
    scratch_bytes: int | None = None,
    fused_gather: bool = False,
) -> Any:
    """Microbatch sequences when their static gather bound is too large.

    KV scratch is bounded by max(scratch_bytes, one maximum-length context), plus
    O(query tokens) compaction/scatter buffers. All query offsets remain on
    device, including under changed-length Graph replay. No CPU length read
    or special empty-KV vendor contract is needed.
    """
    query, key = kwargs["q"], kwargs["k"]
    if kwargs.get("out") is None:
        kwargs = dict(kwargs, out=torch.empty_like(
            query, memory_format=torch.contiguous_format))
    cuq = kwargs["cu_seqlens_q"]
    batch = cuq.shape[0] - 1
    kv_heads = key.shape[1] if kwargs["layout"] == "bhsd" else key.shape[2]
    per_sequence = (_padded_max_k(kwargs["max_seqlen_k"]) * kv_heads * key.shape[-1]
                    * (2 * key.element_size() + 2 * query.element_size()))
    if scratch_bytes is None:
        scratch_bytes = _PREFILL_SCRATCH_TARGET_BYTES
    chunk_size = max(1, scratch_bytes // max(1, per_sequence))
    if batch <= chunk_size:
        return _prefill_chunk(vendor, kwargs, fused_gather=fused_gather)

    output = kwargs["out"]
    positions = torch.arange(query.shape[0], device=query.device)
    lse, auxiliary = None, ()
    for begin in range(0, batch, chunk_size):
        end = min(begin + chunk_size, batch)
        # Static capacity may include padding; the rebased cumulative lengths
        # identify only actual queries. Clamping protects the ignored tail.
        capacity = min(query.shape[0], (end - begin) * kwargs["max_seqlen_q"])
        indices = (torch.arange(capacity, device=query.device) + cuq[begin]).clamp(
            max=query.shape[0] - 1)
        compact_q = query.index_select(0, indices)
        arguments = dict(kwargs, q=compact_q, out=torch.empty_like(compact_q),
            cu_seqlens_q=cuq[begin:end + 1] - cuq[begin],
            seqused_k=kwargs["seqused_k"][begin:end],
            block_table=kwargs["block_table"][begin:end])
        slopes = kwargs.get("alibi_slopes")
        if slopes is not None and slopes.ndim == 2:
            arguments["alibi_slopes"] = slopes[begin:end]
        result = _prefill_chunk(vendor, arguments, fused_gather=fused_gather)
        produced = result[0] if isinstance(result, tuple) else result
        belongs = (positions >= cuq[begin]) & (positions < cuq[end])
        relative = (positions - cuq[begin]).clamp(0, capacity - 1)
        torch.where(belongs[:, None, None], produced.index_select(0, relative),
                    output, out=output)
        if isinstance(result, tuple):
            if lse is None:
                lse = torch.empty((result[1].shape[0], query.shape[0]),
                                  device=result[1].device, dtype=result[1].dtype)
            torch.where(belongs[None, :], result[1].index_select(1, relative),
                        lse, out=lse)
            # Inference requests LSE, not dropout probabilities. The vendor
            # returns an empty probability tensor at dropout=0; never silently
            # return one chunk's nonempty auxiliary as a full-batch result.
            auxiliary = result[2:]
            if any(isinstance(x, torch.Tensor) and x.numel() for x in auxiliary):
                raise NotImplementedError("chunked E4M3 prefill requires empty attention-probability output")
    return (output, lse, *auxiliary) if lse is not None else output

WIDTHS = (2, 3, 4)


def enabled(model_config, cache_dtype):
    return (os.getenv("VLLM_HCU_E4M3_SEGMENTED_PREFILL") == "1"
            and cache_dtype == "fp8_e4m3"
            and getattr(model_config, "max_model_len", 0) in range(1, 8193)
            and getattr(getattr(model_config, "hf_config", None), "model_type", None) == "qwen3_vl")


@lru_cache(maxsize=None)
def _is_gfx938(device):
    return getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").split(":")[0] == "gfx938"


def is_gfx938():
    return torch.cuda.is_available() and _is_gfx938(torch.cuda.current_device())


_COMPILE_FACTOR = "VLLM_HCU_QWEN3_VL_E4M3_QUERY_POLICY"


def _use_fast_causal_q2():
    return os.getenv("HCU_VLLM_QWEN3_VL_FAST_CAUSAL_Q2") == "1"


def _compile_policy():
    from .qwen3_vl_gfx946 import opted_in

    if opted_in():
        return "gfx946-hnd-native-e4m3-page128-v1"
    if os.getenv("VLLM_HCU_QWEN3_VL_NGRAM_V2") == "1":
        if _use_fast_causal_q2():
            return "legacy-hnd-bf16-fast-causal-q2-v1"
        return "legacy-hnd-bf16-q1-probability-v1"
    return "legacy-hnd-bf16-query-v1"


def register_compile_policy():
    # The layer's BF16 query input is set before the first model forward.
    # Artifacts built with the generic FP8 query path must use a different key.
    registry = envs.environment_variables
    if registry.setdefault(_COMPILE_FACTOR, _compile_policy) is not _compile_policy:
        raise RuntimeError("Qwen3-VL E4M3 compile policy already has another owner")


def native_binary():
    expected = os.getenv("HCU_VLLM_QWEN3_VL_E4M3_64BIT_PA_BINARY", "")
    return len(expected) == 64 and _native_binary_matches(expected)


def _native_binary_matches(expected):
    # Hash the already loaded binary. Importing the native extension here
    # would initialize HIP in a dry-run or on an unsupported host.
    module = sys.modules.get("flash_attn_2_cuda")
    filename = getattr(module, "__file__", None)
    return filename is not None and _binary_digest(filename) == expected


@lru_cache(maxsize=1)
def _binary_digest(filename):
    try:
        with open(filename, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except (OSError, TypeError):
        return None


def padded_batches():
    # High-address and padding qualifications are independent: equivalent
    # physical addressing does not imply equivalent one- and two-row math.
    expected = os.getenv("HCU_VLLM_QWEN3_VL_PADDED_DECODE_BINARY", "")
    if (os.getenv("HCU_VLLM_QWEN3_VL_PADDED_DECODE") != "1"
            or len(expected) != 64 or not _native_binary_matches(expected)):
        return frozenset()
    batches = frozenset(int(value) for value in os.getenv(
        "HCU_VLLM_QWEN3_VL_PADDED_DECODE_BATCHES", "64",
    ).split(",") if value.strip())
    if any(size not in range(1, 257) for size in batches):
        raise ValueError("Qwen3-VL padded decode sizes must lie within 1..256")
    return batches


def plan(metadata, common, *, capture, model_limit, lookahead):
    if metadata.max_query_len <= 1 or metadata.use_cascade or metadata.causal is not True:
        return ()
    rows = common.num_reqs
    tokens = metadata.num_actual_tokens
    offsets = common.query_start_loc_cpu[:rows + 1].tolist()
    if not rows or len(offsets) != rows + 1 or offsets[0] or offsets[-1] != tokens:
        return ()
    width = metadata.max_query_len
    flags = common.is_prefilling
    if flags is not None:
        flags = flags[:rows].tolist() if flags.device.type == "cpu" and flags.numel() >= rows else None
    if capture:
        # A FULL graph is admitted only for uniform decode. Its dummy KV
        # lengths do not constrain replay or establish that a prompt is fresh.
        if (lookahead and width in WIDTHS and (flags is None or not any(flags))
                and offsets == list(range(0, tokens + 1, width))):
            return (("lookahead", 0, rows, 0, tokens, width, max(metadata.max_seq_len, model_limit)),)
        return ()
    upper = common.seq_lens_cpu_upper_bound
    if upper is None:
        return ()
    upper = upper[:rows].tolist()
    lengths = [end - start for start, end in zip(offsets, offsets[1:])]
    if len(upper) != rows or any(q <= 0 or k < q for q, k in zip(lengths, upper)):
        return ()
    modes = []
    for row, (q, k) in enumerate(zip(lengths, upper)):
        if q == 1:
            modes.append(("decode", q))
        elif q == k:
            modes.append(("fresh", None))
        elif lookahead and flags is not None and not flags[row] and q in WIDTHS:
            modes.append(("lookahead", q))
        else:
            modes.append(("extend", None))
    if all(mode == "extend" for mode, _ in modes):
        return ()
    runs = []
    for (mode, _), group in groupby(range(rows), key=modes.__getitem__):
        indices = list(group)
        first, last = indices[0], indices[-1] + 1
        runs.append((mode, first, last, offsets[first], offsets[last],
                     max(lengths[first:last]), max(upper[first:last])))
    return tuple(runs)


def _raw_fresh(vendor, q, k, v, out, offsets, max_q, scale):
    if (os.getenv("HCU_VLLM_QWEN3_VL_FLASH_DIRECT_OUTPUT") == "1"
            and out.is_contiguous() and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
            and hasattr(torch.ops.flash_attn2_c_op, "varlen_fwd")):
        op = torch.ops.flash_attn2_c_op.varlen_fwd.default
        expected = ("q", "k", "v", "out", "cu_seqlens_q", "cu_seqlens_k",
                    "seqused_k", "leftpad_k", "block_table", "alibi_slopes",
                    "max_seqlen_q", "max_seqlen_k", "dropout_p", "softmax_scale",
                    "zero_tensors", "is_causal", "window_size_left", "window_size_right",
                    "softcap", "return_softmax")
        if tuple(argument.name for argument in op._schema.arguments) == expected:
            produced, *_ = op(q, k, v, out, offsets, offsets, None, None, None, None,
                              max_q, max_q, 0.0, scale, False, True, -1, -1, 0.0, False)
            if produced.data_ptr() != out.data_ptr():
                out.copy_(produced)
            return
    native_out = out if out.is_contiguous() else torch.empty_like(
        out, memory_format=torch.contiguous_format,
    )
    produced = vendor(q=q.contiguous(), k=k.contiguous(), v=v.contiguous(), out=native_out,
                      cu_seqlens_q=offsets, cu_seqlens_k=offsets, max_seqlen_q=max_q,
                      max_seqlen_k=max_q, softmax_scale=scale, causal=True, fa_version=2)
    if produced.data_ptr() != out.data_ptr():
        out.copy_(produced)


def repair_q2_residual_boundary(vendor, arguments, result):
    """Restore Q1 residual PV for a causal Q2 row ending at token 128."""

    lengths = arguments["seqused_k"]
    batch = lengths.shape[0]
    q = arguments["q"]
    # The earlier query can see 128 tokens of the final 512-token partition
    # while its neighbor sees 129. The legacy producer otherwise chooses
    # residual PV from the full row length for both positions.
    needs_residual = lengths.remainder(512) == 129
    earlier_query = q.reshape(batch, 2, *q.shape[1:])[:, 0].contiguous()
    corrections = vendor(**dict(
        arguments,
        q=earlier_query,
        out=torch.empty_like(earlier_query),
        q_descale=None,
        max_seqlen_q=1,
        cu_seqlens_q=torch.arange(batch + 1, device=q.device, dtype=torch.int32),
        seqused_k=torch.where(needs_residual, lengths - 1, 0),
    ))
    # Zero-length Q1 rows are ignored. Keep the second query's native result.
    earlier_output = result.view(batch, 2, *result.shape[1:])[:, 0]
    earlier_output.copy_(torch.where(needs_residual[:, None, None], corrections, earlier_output))


def dispatch(vendor, paged, arguments, fresh_key, fresh_value, runs, *, padding, verified, q1_descale=None):
    # The caller admits only unit linear scales and this exact gfx938 E4M3 ABI.
    def attend(args, mode):
        q = args["q"]
        rows = args["cu_seqlens_q"].shape[0] - 1
        width = args["max_seqlen_q"]
        if verified and mode == "decode" and rows == q.shape[0] and rows in padding:
            padded = torch.stack((q, q), dim=1).flatten(0, 1)
            result = paged(vendor, dict(
                args, q=padded, out=torch.empty_like(padded), max_seqlen_q=2,
                cu_seqlens_q=args["cu_seqlens_q"] * 2,
            ), allow_large_e4m3=True)
            args["out"].copy_(result.view(rows, 2, 32, 128)[:, 1])
        elif width == 1 or (verified and mode == "lookahead" and width in WIDTHS):
            use_q1_rounding = q1_descale is not None and not (
                width == 2 and _use_fast_causal_q2()
            )
            if mode == "lookahead" and use_q1_rounding:
                result = paged(vendor, args, allow_large_e4m3=True, q1_descale=q1_descale)
            else:
                result = paged(vendor, args, allow_large_e4m3=verified)
            if result.data_ptr() != args["out"].data_ptr():
                args["out"].copy_(result)
        else:
            scratch_mib = int(os.getenv("VLLM_HCU_E4M3_PREFILL_SCRATCH_MIB", "64"))
            if scratch_mib not in range(64, 1025):
                raise ValueError("E4M3 scratch budget must lie within 64..1024 MiB")
            _prefill(vendor, args, scratch_bytes=scratch_mib * 1024**2,
                     fused_gather=os.getenv("VLLM_HCU_E4M3_PREFILL_FUSED_GATHER") == "1")

    if not runs:
        attend(arguments, "decode" if arguments["max_seqlen_q"] == 1 else "extend")
        return
    for mode, first, last, start, stop, width, max_k in runs:
        q = arguments["q"][start:stop]
        out = arguments["out"][start:stop]
        offsets = arguments["cu_seqlens_q"][first:last + 1]
        if start:
            offsets = offsets - start
        if mode == "fresh" and fresh_key.dtype == fresh_value.dtype == q.dtype:
            _raw_fresh(vendor, q, fresh_key[start:stop], fresh_value[start:stop], out,
                       offsets, width, arguments["softmax_scale"])
            continue
        attend(dict(
            arguments, q=q, out=out, cu_seqlens_q=offsets, max_seqlen_q=width,
            max_seqlen_k=max_k, seqused_k=arguments["seqused_k"][first:last],
            block_table=arguments["block_table"][first:last],
        ), mode)
