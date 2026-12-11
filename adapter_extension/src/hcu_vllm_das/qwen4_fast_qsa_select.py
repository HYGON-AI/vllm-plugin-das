# SPDX-License-Identifier: Apache-2.0
"""Pure-HIP gfx936 v_mmac request-grouped zero-contention QSA token selector."""

from __future__ import annotations

import ctypes
import functools
import logging
import math
import os
from pathlib import Path

import torch

logger = logging.getLogger("vllm.hcu_das_fast_qsa_select")

_MAX_ROWS = 64
_SCORES_STRIDE = 66560
_HIST1_BINS = 512
_CAND_CAP = 16384
_INV_SQRT_128 = 1.0 / math.sqrt(128.0)

# Static CUDA-Graph-safe per-device workspace cache (allocated once before capture)
_WS_CACHE: dict[int, tuple[torch.Tensor, ...]] = {}


def _get_workspace(device: torch.device) -> tuple[torch.Tensor, ...]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WS_CACHE.get(dev_idx)
    if ws is not None:
        return ws
    ws = (
        torch.empty((_MAX_ROWS, _SCORES_STRIDE), dtype=torch.int32, device=device),
        torch.empty((_MAX_ROWS, _HIST1_BINS), dtype=torch.int32, device=device),
        torch.empty((_MAX_ROWS, 8), dtype=torch.int32, device=device),
        torch.empty((_MAX_ROWS, 16), dtype=torch.int32, device=device),
        torch.empty((1,), dtype=torch.int32, device=device),
        torch.empty((_MAX_ROWS, _CAND_CAP), dtype=torch.int32, device=device),
        torch.empty((_MAX_ROWS, _CAND_CAP), dtype=torch.int32, device=device),
    )
    _WS_CACHE[dev_idx] = ws
    return ws


@functools.lru_cache(maxsize=1)
def _load_fast_qsa_select_lib():
    if os.environ.get("VLLM_HCU_FAST_QSA_SELECT", "1") == "0":
        return None
    lib_path = Path(
        os.environ.get(
            "VLLM_HCU_FAST_QSA_SELECT_LIB",
            "~/.local/lib/vllm-hcu/libfast_qsa_select_v1.so",
        )
    ).expanduser()
    if not lib_path.is_file():
        logger.warning("fast_qsa_select library not found at %s", lib_path)
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        fn = lib.fast_qsa_select_launch
    except (OSError, AttributeError) as exc:
        logger.warning("Failed to load fast_qsa_select (%s): %s", lib_path, exc)
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    logger.info("Qwen4 enabled pure-HIP v_mmac fast_qsa_select (%s)", lib_path)
    return fn


def _can_use_fast_select(
    indexer,
    query: torch.Tensor,
    metadata,
    out: torch.Tensor | None,
) -> bool:
    if out is None or not query.is_cuda or not out.is_contiguous():
        return False
    if query.dtype != torch.bfloat16 or not query.is_contiguous():
        return False
    if query.ndim != 3 or query.shape[1:] != (4, 128):
        return False
    num_rows = query.shape[0]
    if num_rows <= 0 or num_rows > _MAX_ROWS:
        return False
    if indexer.token_topk != 2048 or indexer.compress_ratio != 4:
        return False
    if out.dtype != torch.int32 or out.shape != (num_rows, 2051):
        return False
    k_cache = indexer.compressed_key_cache.kv_cache
    if (
        k_cache.dtype != torch.bfloat16
        or not k_cache.is_contiguous()
        or k_cache.ndim != 4
        or k_cache.shape[2:] != (1, 128)
    ):
        return False
    bt = metadata.block_table
    t2r = metadata.token_to_req
    qpos = metadata.logical_positions
    seqlens = metadata.seq_lens
    if (
        bt.dtype != torch.int32
        or t2r.dtype != torch.int32
        or qpos.dtype != torch.int64
        or seqlens.dtype != torch.int32
    ):
        return False
    if not (
        bt.is_contiguous()
        and t2r.is_contiguous()
        and qpos.is_contiguous()
        and seqlens.is_contiguous()
    ):
        return False
    # Ensure compressed sequence length fits in static workspace stride
    if bt.shape[1] * k_cache.shape[1] > _SCORES_STRIDE:
        return False
    return True


def install_fast_qsa_select() -> None:
    """Wrap QSAIndexer._select with pure-HIP v_mmac fast_qsa_select for decode batches."""
    if os.environ.get("VLLM_HCU_FAST_QSA_SELECT", "1") == "0":
        return
    fn = _load_fast_qsa_select_lib()
    if fn is None:
        return

    from vllm.models.qwen4_exp.amd.indexer_qsa import QSAIndexer

    if getattr(QSAIndexer._select, "_hcu_fast_qsa_select", False):
        return

    prev_select = QSAIndexer._select

    @functools.wraps(prev_select)
    def fast_select(self, query, metadata, out):
        if _can_use_fast_select(self, query, metadata, out):
            dev_idx = (
                query.device.index
                if query.device.index is not None
                else torch.cuda.current_device()
            )
            if dev_idx not in _WS_CACHE and torch.cuda.is_current_stream_capturing():
                return prev_select(self, query, metadata, out)
            k_cache = self.compressed_key_cache.kv_cache
            bt = metadata.block_table
            t2r = metadata.token_to_req
            qpos = metadata.logical_positions
            seqlens = metadata.seq_lens
            (
                ws_scores,
                ws_hist,
                ws_meta,
                ws_groups,
                ws_ngroups,
                ws_cidx,
                ws_cval,
            ) = _get_workspace(query.device)
            stream = torch.cuda.current_stream(query.device).cuda_stream
            rc = fn(
                query.data_ptr(),
                k_cache.data_ptr(),
                bt.data_ptr(),
                t2r.data_ptr(),
                qpos.data_ptr(),
                seqlens.data_ptr(),
                out.data_ptr(),
                ws_scores.data_ptr(),
                ws_hist.data_ptr(),
                ws_meta.data_ptr(),
                ws_groups.data_ptr(),
                ws_ngroups.data_ptr(),
                ws_cidx.data_ptr(),
                ws_cval.data_ptr(),
                query.shape[0],
                k_cache.shape[0],
                k_cache.shape[1],
                bt.shape[0],
                bt.shape[1],
                _SCORES_STRIDE,
                _INV_SQRT_128,
                stream,
            )
            if rc == 0:
                return out
        return prev_select(self, query, metadata, out)

    fast_select._hcu_fast_qsa_select = True
    QSAIndexer._select = fast_select
    logger.info("Qwen4 patched QSAIndexer._select -> pure-HIP v_mmac fast_qsa_select (N <= %d)", _MAX_ROWS)
