# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 E5M2 G8 decode reader. Leave other sizes to vendor chunking."""

import hashlib
import importlib.util
import os
from functools import cache, wraps
from pathlib import Path

import torch
from vllm.logger import init_logger

logger = init_logger("vllm.hcu.g8_reader")
_DIGEST = "0731d3523a50e41727004f9419beddff020c160df64b2e8aa859f8ed910dde87"
_POLICY = {
    4: (8, 4), 8: (8, 4), 12: (8, 4), 16: (4, 4), 24: (8, 4),
    32: (2, 4), 48: (4, 4), 64: (8, 1), 96: (8, 1),
    100: (4, 1), 104: (8, 1), 108: (8, 1), 112: (8, 1),
    116: (8, 1), 120: (2, 4), 124: (4, 1), 128: (4, 1),
}


@cache
def load(path):
    """Check the exact tested reader before any graph capture."""
    if not Path(path).is_absolute() or os.getenv("QSA_PAGED_DECODE_SPLITS") != "1":
        raise ValueError("G8 reader requires an absolute path and QSA_PAGED_DECODE_SPLITS=1")
    with open(path, "rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    if digest != _DIGEST:
        raise ValueError("DAS_QWEN4_G8_READER SHA256 mismatch")
    spec = importlib.util.spec_from_file_location("rows60_reader", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load G8 reader from {path}")
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    logger.info("Plan2 G8 loaded path=%s sha256=%s", path, digest)
    if os.getenv("DAS_QWEN4_PLAN2_RECEIPTS") == "1":
        _observe_replay()
    return reader


@cache
def _observe_replay():
    """Diagnostic target graph counts, including warmup, per worker and size."""
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

    original = ModelCudaGraphManager.run_fullgraph
    calls = {}

    @wraps(original)
    def run(self, desc):
        result = original(self, desc)
        rows = desc.num_tokens
        calls[rows] = count = calls.get(rows, 0) + 1
        if count in (1, 50, 500, 2000, 5000, 10000):
            logger.info("Plan2 target replay rows=%d count=%d", rows, count)
        return result

    ModelCudaGraphManager.run_fullgraph = run


@cache
def _receipt(rows, strides, capturing, policy):
    logger.info("Plan2 G8 rows=%d kv_stride=%s capture=%s policy=%s",
                rows, strides, capturing, policy)


def dispatch(reader, query, key, value, indices, table, requests, out, ks, vs, max_query_len):
    rows = query.shape[0]
    expected = _POLICY.get(rows)
    if not (
        expected is not None
        and max_query_len is not None and 0 < max_query_len <= 4
        and query.shape[1:] == (16, 256) and query.dtype == torch.bfloat16
        and key.shape[1:] == (2144, 2, 256) and key.shape == value.shape
        and key.dtype == value.dtype == torch.uint8
        and key.stride() == value.stride() and key.stride()[1:] == (512, 1097728, 1)
        and value.storage_offset() == key.storage_offset() + 256
        and indices.shape == (rows, 2051)
    ):
        return False
    reader.forward(query, key, value, indices, table, requests, out, ks, vs, "fp8_e5m2")
    policy = reader.policy()
    if policy != expected:
        raise RuntimeError(f"G8 dispatch mismatch at {rows} rows: {policy}")
    if os.getenv("DAS_QWEN4_PLAN2_RECEIPTS") == "1":
        _receipt(rows, key.stride(), torch.cuda.is_current_stream_capturing(), policy)
    return True
