# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 QSA top-512 stable select/expand via a prebuilt HIP library.

The library is the gfx936 ``libqsa_topk_stable_live.so`` built in the C16
kernel-opt experiments.  It fuses stable top-512 cutoff selection with the
deterministic group expansion into one call and writes the 2051-wide index
row directly.  ``compat033_qsa_kernels.qsa_select_paged_tokens`` already has a
``_GUARDED_HIP_TOP512`` fast-path slot in front of the topk + repair_expand
chain; this module only fills that slot behind an explicit env switch.

Enable with ``HCU_QWEN4_GFX936_QSA_TOP512_HIP=1``.  The fast path's call
thresholds are controlled by ``HCU_QWEN4_QSA_TOP512_MIN_ROWS`` (default 512),
``HCU_QWEN4_QSA_TOP512_MIN_COLUMNS`` (12000) and
``HCU_QWEN4_QSA_TOP512_MAX_COLUMNS`` (16384).  The library's own hard limits
are rows <= 8192 and 512 < columns <= 16384.
"""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path

import torch

logger = logging.getLogger("vllm.hcu_das_qsa_top512_hip")

_ENABLE_ENV = "HCU_QWEN4_GFX936_QSA_TOP512_HIP"
_LIB_ENV = "HCU_QWEN4_QSA_TOP512_HIP_LIB"
_DEFAULT_LIB = "~/.local/lib/vllm-hcu/libqsa_top512_stable_v1.so"


def _load_fn(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.qsa_top512_stable_expand_live
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    fn.restype = ctypes.c_int
    return fn


class HipTop512:
    """Callable adapter with the same contract as the Triton Candidate."""

    def __init__(self, lib_path: Path):
        self.path = lib_path
        self.fn = _load_fn(lib_path)
        self.hits = 0
        self.refusals: dict[str, int] = {}
        self.errors = 0

    @staticmethod
    def refused(s, v, p, n, r, out):
        rows, cols = s.shape
        if (not 0 < rows <= 8192 or not 512 < cols <= 16384
                or s.stride(0) % 4 or s.data_ptr() % 16 or s.stride(1) != 1):
            return "scores_strides_or_shape"
        if (s.dtype is not torch.float32
                or p.dtype not in (torch.int64, torch.int32)
                or any(x.dtype is not torch.int32 for x in (v, n, r, out))):
            return "metadata_dtype"
        if any(x.device != s.device for x in (v, p, n, r, out)) or not s.is_cuda:
            return "device"
        if (not all(x.shape == (rows,) and x.stride() == (1,)
                    for x in (v, p, r))
                or n.ndim != 1 or n.stride() != (1,) or n.numel() <= 0):
            return "metadata_strides_or_shape"
        if out.shape != (rows, 2051) or out.stride(1) != 1 or out.stride(0) < 2051:
            return "out_shape"
        if torch.cuda.is_current_stream_capturing():
            return "capture"
        return None

    def __call__(self, s, v, p, n, r, out) -> bool:
        reason = self.refused(s, v, p, n, r, out)
        if reason is not None:
            self.refusals[reason] = self.refusals.get(reason, 0) + 1
            return False
        status = self.fn(
            *(x.data_ptr() for x in (s, v, p, n, r, out)),
            s.shape[0], s.shape[1], s.stride(0), out.stride(0), n.numel(),
            torch.cuda.current_stream(s.device).cuda_stream, p.element_size(),
        )
        if status:
            self.errors += 1
            if self.errors <= 4:
                logger.warning(
                    "QSA top512 HIP rejected/failed launch (status=%s, rows=%s, cols=%s)",
                    status, s.shape[0], s.shape[1],
                )
            return False
        self.hits += 1
        return True

    def audit(self):
        return {"enabled": True, "path": str(self.path), "hits": self.hits,
                "errors": self.errors, "refusals": dict(self.refusals)}


def enable() -> bool:
    if os.environ.get(_ENABLE_ENV, "0") != "1":
        return False
    from . import compat033_qsa_kernels as kernels

    path = Path(os.path.expanduser(os.environ.get(_LIB_ENV, _DEFAULT_LIB)))
    if not path.is_file():
        logger.warning("QSA top512 HIP library not found: %s", path)
        return False
    try:
        candidate = HipTop512(path)
    except Exception as exc:  # noqa: BLE001 - optional kernel must fall back
        logger.warning("QSA top512 HIP unavailable (%s): %s", path, exc)
        return False

    previous = kernels._GUARDED_HIP_TOP512
    if previous is None:
        kernels._GUARDED_HIP_TOP512 = candidate
    else:
        def chained(*args):
            return candidate(*args) or previous(*args)
        kernels._GUARDED_HIP_TOP512 = chained
    logger.info("Qwen4 enabled gfx936 QSA top512 HIP library (%s)", path)
    return True
