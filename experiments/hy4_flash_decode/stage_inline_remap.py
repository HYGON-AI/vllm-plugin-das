# SPDX-License-Identifier: Apache-2.0
"""Stage TP4 decode-only current-stream index remap on an isolated copy."""

import argparse
import hashlib
import inspect
import shutil
import textwrap
from pathlib import Path

BACKEND = Path("hcu_vllm_das/models/hy_v4_flash/sparse_backend.py")
PIN = "546b5b8cb904aa31f8e6ed2e734307f74c86bccd72d5450ea7a57317b0946561"


def eligible(group, cls, layer, rows, meta, dcp, capturing):
    return (
        capturing
        and type(group) is cls
        and group.num_layers == 1
        and layer == 0
        and dcp == 1
        and 1 <= rows <= 128
        and rows == meta.num_actual_tokens == meta.num_decode_tokens
    )


# Inserted into the backend with its original imports and super() binding.
METHOD = """
def _convert_logical_to_physical_topk(
    self, logical_topk_indices, attn_metadata, *, block_stride_rows, return_valid_counts,
):
    from vllm.v1.attention.backends.mla.index_group import (
        SparseMLAIndexGroup, current_stream, in_piecewise_cudagraph,
    )
    group = self.index_group
    x = logical_topk_indices
    n = x.shape[0]
    if (self._hcu_ops is not None and x.is_cuda and x.dtype == torch.int32
            and x.ndim == 2 and x.shape[1] in (512, 2048, 2176)
            and _inline_eligible(group, SparseMLAIndexGroup, self.index_group_index,
                n, attn_metadata, self.dcp_world_size, torch.cuda.is_current_stream_capturing())):
        # Preserve any producer dependency. Use a fresh graph-local output.
        # No other layer may consume the group's shared buffer or ready event.
        if group.has_indexer and not in_piecewise_cudagraph():
            current_stream().wait_event(group.logical_topk_ready)
        result = triton_convert_req_index_to_global_index(
            attn_metadata.req_id_per_token[:n], attn_metadata.block_table, x,
            BLOCK_SIZE=attn_metadata.block_size, BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=x.shape[1], return_valid_counts=return_valid_counts,
        )
        if n == 32:
            logger.info_once("HY4 TP4 inline remap captured rows=32", scope="process")
        return result
    return super()._convert_logical_to_physical_topk(
        x, attn_metadata, block_stride_rows=block_stride_rows,
        return_valid_counts=return_valid_counts,
    )
"""


def rewrite(src):
    anchor = "class FlashSparseImpl(CoreSinkImpl):\n"
    if src.count(anchor) != 1 or "def _convert_logical_to_physical_topk(" in src:
        raise ValueError("Unexpected sparse backend")
    fn = inspect.getsource(eligible).replace("def eligible(", "def _inline_eligible(")
    out = src.replace(
        anchor, fn + "\n" + anchor + textwrap.indent(METHOD, "    ") + "\n"
    )
    compile(out, str(BACKEND), "exec")
    return out


def stage(src, dst):
    src, dst = src.resolve(strict=True), dst.resolve()
    p = src / BACKEND
    if (
        dst.exists()
        or src in dst.parents
        or p.resolve() != p
        or hashlib.sha256(p.read_bytes()).hexdigest() != PIN
    ):
        raise ValueError("Need the pinned sparse backend and a fresh destination")
    out = rewrite(p.read_text())
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    (dst / BACKEND).write_text(out)
    print(hashlib.sha256(out.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    stage(args.src, args.dst)
