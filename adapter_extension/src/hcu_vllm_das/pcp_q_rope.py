# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Use the HCU rotary kernel for eager PCP prefill queries."""

from .adapter_api import adapter_module as _adapter_module
from contextlib import nullcontext
from functools import lru_cache, partial
import logging
import os

import torch
from vllm.triton_utils import tl, triton

try:
    from triton.errors import TritonError
except ImportError:  # Older Triton releases do not expose this error class.
    _TRITON_ERRORS = ()
else:
    _TRITON_ERRORS = (TritonError,)

_logger = logging.getLogger(f"vllm.{__name__}")
_FATAL_ERRORS = tuple(
    err for err in (
        getattr(torch, "OutOfMemoryError", None),
        getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
        getattr(torch, "AcceleratorError", None),
    )
    if isinstance(err, type) and issubclass(err, BaseException)
)
_RECOVERABLE_PROBE_ERRORS = (
    AttributeError,
    ImportError,
    NotImplementedError,
    OSError,
    RuntimeError,
    *_TRITON_ERRORS,
    TypeError,
    ValueError,
)
_FATAL_RUNTIME_MARKERS = (
    "out of memory",
    "illegal memory",
    "device-side assert",
    "unspecified launch failure",
)

registry = _adapter_module('registry')

from . import inverse_rope_hcu
from .environment import fp8_fusions_enabled


@triton.jit
def _packed_forward_kernel(query, positions, table):
    token = tl.program_id(0) // 8
    head_group = tl.program_id(0) % 8
    pair = tl.arange(0, 256)
    lane = pair % 32
    head = head_group * 8 + pair // 32
    offset = (token * 64 + head) * 512 + 448 + lane * 2
    position = tl.load(positions + token)
    cosine = tl.load(table + position * 64 + lane)
    sine = tl.load(table + position * 64 + lane + 32)
    even = tl.load(query + offset).to(tl.float32)
    odd = tl.load(query + offset + 1).to(tl.float32)
    real = tl.where(lane % 8 == 0, even * cosine - odd * sine,
                    tl.fma(even, cosine, -(odd * sine)))
    # DTK 26.10 builds the Core vector-of-eight tail without contracting
    # the last two sums. The runtime probe still guards other toolchains.
    imag = tl.where(lane % 8 >= 6, even * sine + odd * cosine,
                    tl.fma(odd, cosine, even * sine))
    tl.store(query + offset, real.to(tl.bfloat16))
    tl.store(query + offset + 1, imag.to(tl.bfloat16))


def _packed_forward(query, positions, table):
    with torch.cuda.device(query.device):
        _packed_forward_kernel[(query.shape[0] * 8,)](
            query, positions, table, num_warps=4, enable_fp_fusion=False,
        )


def _probe_device(device):
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _is_fatal_probe_error(exc):
    if _FATAL_ERRORS and isinstance(exc, _FATAL_ERRORS):
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _FATAL_RUNTIME_MARKERS)


@lru_cache(maxsize=None)
@torch.inference_mode()
def _matches_packed_forward(device):
    resolved = _probe_device(device)
    device_ctx = torch.cuda.device(resolved) if resolved.type == "cuda" else nullcontext()
    try:
        with device_ctx:
            query = torch.zeros((2, 64, 512), dtype=torch.bfloat16, device=resolved)
            query[0, :, 448::2], query[0, :, 449::2] = -1.7890625, -1.6484375
            query[1, :, 448::2], query[1, :, 449::2] = 1.6484375, -1.7890625
            table = torch.empty((2, 64), dtype=torch.float32, device=resolved)
            table[:, :32], table[:, 32:] = -0.6776129007339478, -0.7354187369346619
            positions = torch.arange(2, dtype=torch.long, device=resolved)
            cache = torch.empty((1, 64 * 584), dtype=torch.uint8, device=resolved)
            expected = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                query, query[:, 0].contiguous(), cache, positions[:0], positions,
                table, 64, 1e-6, 64, False, False, True, False,
            )
            _packed_forward(query, positions, table)
            return torch.equal(expected.view(torch.int16), query.view(torch.int16))
    except _RECOVERABLE_PROBE_ERRORS as exc:
        if _is_fatal_probe_error(exc):
            raise
        _logger.warning(
            "Disabling PCP short-extend Q RoPE on %s after optional probe failure: %s",
            resolved, exc,
        )
        return False


def _qualify_short_extend(device):
    resolved = _probe_device(device)
    with torch.cuda.device(resolved):
        if torch.cuda.is_current_stream_capturing():
            return False
        return _matches_packed_forward(resolved)


@lru_cache(maxsize=1)
def load_operator():
    # Forward Q retains separately rounded products; inverse RoPE must match
    # Core's cosine-product FMA. The native implementation specializes both.
    operator = partial(inverse_rope_hcu.load_operator(), fuse_cosine=False)
    registry.register(
        "vllm_pcp_q_rope", "hcu", "torch.ops.hcu_vllm_das.deepseek_v4_inv_rope",
        registry.MECH_SEAM, detail="Eager PCP prefill Q RoPE using a negated sine table",
    )
    return operator


def forward_table(cos_sin_cache):
    """Copy the static Core table and reverse its sine half."""
    with torch.no_grad():
        table = cos_sin_cache.clone(memory_format=torch.contiguous_format)
        table[:, 32:].neg_()
    return table


@lru_cache(maxsize=None)
def _supported_device(device):
    properties = torch.cuda.get_device_properties(device)
    return getattr(properties, "gcnArchName", "").split(":", 1)[0] == "gfx938"


def _supports_table(cache):
    return (
        torch.version.hip is not None
        and cache.is_cuda and cache.dtype == torch.float32
        and cache.ndim == 2 and cache.shape[1] == 64
        and _supported_device(cache.device)
    )


def initialize(cos_sin_cache):
    """Reserve the shared FP32 table and load the extension during profiling."""
    if not _supports_table(cos_sin_cache):
        return None
    # Key the binding by actual eligibility. A skipped probe during graph
    # capture must not disable a later eager initialization of the same table.
    short_extend = (
        os.environ.get("AX_TRA160_EXACT_ROPE", "1") == "1"
        and fp8_fusions_enabled()
        and cos_sin_cache.is_cuda and cos_sin_cache.is_contiguous()
        and _qualify_short_extend(cos_sin_cache.device)
    )
    return _initialize(cos_sin_cache, short_extend)


@lru_cache(maxsize=4)
def _initialize(cos_sin_cache, short_extend):
    operator = load_operator()
    # Layer closures retain the table even if this sharing cache evicts it.
    table = forward_table(cos_sin_cache)

    def prepare(q, positions, current_table):
        if (current_table is not cos_sin_cache or torch.is_grad_enabled()
                or q.device != table.device or q.dtype != torch.bfloat16 or q.ndim != 3
                or q.shape[-1] != 512 or not q.is_contiguous()
                or not 0 < q.shape[0] * q.shape[1] <= 2**31 - 9
                or positions.device != q.device or positions.dtype != torch.int64
                or positions.shape != (q.shape[0],) or not positions.is_contiguous()):
            return None
        return partial(operator, q[..., -64:], positions, table)

    if short_extend:
        prepare.short_extend = _packed_forward
    return prepare


initialize.cache_clear = _initialize.cache_clear
