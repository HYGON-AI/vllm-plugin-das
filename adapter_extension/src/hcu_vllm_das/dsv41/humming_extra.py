# SPDX-License-Identifier: Apache-2.0
"""Automatically selected projections for measured 1214 prefill shapes on gfx938/64CU."""
from __future__ import annotations

from functools import partial
from inspect import signature
import logging
import os

import torch

from . import humming_backend as backend
from .prefill_wqb import _version

_LOG = logging.getLogger("vllm." + __name__)
_ENV = "HCU_DSV41_HUMMING_EXTRA"
_N = {"router": 384, "compressor": 1024, "single_kv": 512}
_K = 5120
_SCHEDULE = 22  # W16A16 PREFILL_BM128_BN128_BK64, BF16 inputs and FP32 output
_ALL = frozenset(_N) | {"engram"}


def _supports_rows(name, rows):
    """Measured local M for schedule 22 on gfx938/64 CU, including both endpoints."""
    if name == "router":
        # These three multiples of 128 missed the 3% saving in at least one scan.
        return 2817 <= rows <= 4112 and rows not in (2944, 3072, 3200)
    if name == "compressor":
        # Keep historical mismatches and the repeatability gap at 1836 native.
        return 1665 <= rows <= 4112 and rows != 1836
    return name == "single_kv" and 2049 <= rows <= 4096


def selected():
    raw = os.getenv(_ENV, "all").strip().lower()
    if raw in ("", "none"):
        return frozenset()
    if raw == "all":
        return _ALL
    names = frozenset(item.strip() for item in raw.split(","))
    if names - _ALL:
        raise ValueError(f"Invalid {_ENV} entries: {sorted(names - _ALL)}")
    return names


def check_engram_abi():
    from humming.ops.hip_w8a8 import W8A8ScheduleId as sid

    if (int(sid.W8_DENSE_N128), int(sid.STATIC_BM128_NW4_GN1),
            int(sid.STATIC_BM128_NW4_GN4)) != (51, 11, 19):
        raise ImportError("Unexpected Humming Engram schedule ABI")
    return True


def _probe():
    from humming.ops.hip_w16a16 import (
        W16A16ScheduleId, hip_w16a16_gemm, pack_w16a16_n32,
    )

    if int(W16A16ScheduleId.PREFILL_BM128_BN128_BK64) != _SCHEDULE:
        raise ImportError("Unexpected Humming W16A16 schedule ABI")
    signature(pack_w16a16_n32).bind(None)
    signature(hip_w16a16_gemm).bind(None, None, gemm_type="dense", weight_format="mmac_n32",
                                   output_dtype=torch.float32, schedule_id=_SCHEDULE)
    backend._require_symbols("w16a16_n32", ("humming_pack_w16a16_n32", "humming_gemm_w16a16_n32"))
    return pack_w16a16_n32, hip_w16a16_gemm


def _matrix(x, shape):
    return (isinstance(x, torch.Tensor) and x.layout == torch.strided and x.is_cuda
            and x.shape == shape and x.dtype == torch.bfloat16 and x.is_contiguous()
            and not x.is_neg() and x.data_ptr() % 16 == 0)


class _Dense:
    def __init__(self, name, index, weight, provider):
        self.name, self.index = name, index
        self.n = _N[name]
        self.weight, self.ptr, self.version = weight, weight.data_ptr(), _version(weight)
        pack, self.gemm = provider
        # The native parameter remains authoritative on every fallback.
        packed = pack(weight.detach().clone(memory_format=torch.contiguous_format))
        if (not isinstance(packed, torch.Tensor) or packed.layout != torch.strided
                or packed.dtype != torch.int32 or packed.device != weight.device
                or packed.shape != (_K // 32, self.n // 32, 2, 64, 4)
                or not packed.is_contiguous() or packed.is_neg()):
            raise ValueError(f"Unexpected packed W16A16 layout for {name}")
        self.packed = packed
        self.reported = False

    def project(self, x, weight, pages):
        # The runner validates every scheduled row as prefill before setting
        # pages. Continued chunks still run these row-local GEMMs.
        if (torch.compiler.is_compiling() or pages is None
                or not isinstance(x, torch.Tensor) or x.ndim != 2
                or not _supports_rows(self.name, x.shape[0]) or x.requires_grad
                or weight is not self.weight or not _matrix(x, (x.shape[0], _K))
                or not _matrix(weight, (self.n, _K)) or weight.data_ptr() != self.ptr
                or _version(weight) != self.version or x.device != weight.device
                or x.device != self.packed.device or torch.cuda.current_device() != x.device.index
                or torch.cuda.is_current_stream_capturing()):
            return None
        y = self.gemm(x, self.packed, gemm_type="dense", weight_format="mmac_n32",
                      output_dtype=torch.float32, schedule_id=_SCHEDULE)
        if (not isinstance(y, torch.Tensor) or y.shape != (x.shape[0], self.n)
                or y.dtype != torch.float32 or y.device != x.device or not y.is_contiguous()):
            raise RuntimeError(f"Invalid Humming FP32 output for {self.name}")
        if not self.reported:
            _LOG.info("Humming %s hit layer=%d rows=%d schedule_id=%d",
                      self.name, self.index, x.shape[0], _SCHEDULE)
            self.reported = True
        return y


def _router_forward(gate, original, op, x):
    from ..dsa_prefill_pages import active_prefill_pages
    from ..moe.router_stagger import _eligible_bound

    if not torch.compiler.is_compiling() and _eligible_bound(gate):
        y = op.project(x, gate.weight, active_prefill_pages())
        if y is not None:
            return gate._return(y)
    return original(x)


def _target(model, name, index):
    dec = model.layers[index]
    if name == "router":
        from ..moe.router_stagger import _eligible
        gate = getattr(getattr(dec, "ffn", None), "gate", None)
        if gate is not None and _eligible(gate):
            return gate, gate.weight
    else:
        from ..v41_pcp_layer_split import LayerSplitAttentionMixin
        attn = getattr(dec, "attn", None)
        comp = getattr(attn, "compressor", None)
        linear = getattr(comp, "fused_wkv_wgate", None)
        if (isinstance(attn, LayerSplitAttentionMixin) and attn.aux_stream_list is None
                and linear is not None and getattr(linear, "bias", None) is None
                and not hasattr(attn, "_hcu_humming_compressor")):
            return attn, linear.weight
    return None, None


def _compressor_override():
    # Use the same flag parser and Adapter kill switch as LayerSplit forward.
    from ..adapter_api import adapter_module
    from ..environment import compressor_prefill_enabled

    if compressor_prefill_enabled():
        return "VLLM_HCU_DSV41_COMPRESSOR_PREFILL selects the native prefill backend"
    if adapter_module("kill_switch").op_disabled("vllm_compressor_gemm"):
        return "HCU_DISABLE_OPS disables vllm_compressor_gemm"
    if os.getenv("VLLM_HCU_PREFILL_COMPRESSOR_GEMM", "1") != "1":
        return "VLLM_HCU_PREFILL_COMPRESSOR_GEMM disables the prefill GEMM"
    if os.getenv("VLLM_HCU_COMPRESSOR_GEMM_MODE", "split_n").strip().lower() != "split_n":
        return "VLLM_HCU_COMPRESSOR_GEMM_MODE overrides split_n"
    return None


def bind_dense(model, cfg, names, selection, counts):
    targets = {"router": range(20), "compressor": (2, 8, 14), "single_kv": (20,)}
    compressors = names.intersection(("compressor", "single_kv"))
    if compressors:
        reason = _compressor_override()
        if reason:
            backend.fallback(", ".join(sorted(compressors)), selection, reason)
            names = names - compressors
    if not names.intersection(targets):
        return
    provider, reason = backend.probe(cfg, None, _probe)
    if reason:
        backend.fallback("W16A16", selection, reason)
        return
    for name, indices in targets.items():
        if name not in names:
            continue
        for index in indices:
            owner, weight = _target(model, name, index)
            if not _matrix(weight, (_N[name], _K)) or weight.device.index != torch.cuda.current_device():
                backend.fallback(name, selection, f"unsupported native projection at layer {index}")
                continue
            op = backend.prepare_projection(name, index, selection == "humming",
                                            partial(_Dense, name, index, weight, provider))
            if op is None:
                continue
            if name == "router":
                owner.forward = partial(_router_forward, owner, owner.forward, op)
            else:
                owner._hcu_humming_compressor = op
            counts[name] = counts.get(name, 0) + 1
