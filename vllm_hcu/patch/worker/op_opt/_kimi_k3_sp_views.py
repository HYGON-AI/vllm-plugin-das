# SPDX-License-Identifier: Apache-2.0
"""Default-on, read-only SP windows for ranks with no padding rows."""
from __future__ import annotations

import os

import torch

from vllm_hcu.platforms import envs as henvs


def try_local_views(prefix, blocks, *, tp_size, tp_rank):
    # Keep token-count branching outside compiled graphs: vLLM can discard
    # dynamo shape guards. CUDA graph capture still uses its fixed input shape.
    if torch.compiler.is_compiling():
        return None
    if (os.environ.get("VLLM_HCU_K3_SP_LOCAL_VIEWS", "1") != "1"
            or not henvs.custom_ops_enabled()):
        return None
    if (prefix.ndim != 2 or blocks.ndim != 3 or prefix.shape[0] < 1
            or blocks.shape[0] != prefix.shape[0]
            or blocks.shape[2] != prefix.shape[1]
            or prefix.device != blocks.device or prefix.dtype != blocks.dtype
            or prefix.dtype not in (torch.bfloat16, torch.float32)
            or prefix.stride(-1) != 1 or blocks.stride(-1) != 1
            or tp_size < 1 or not 0 <= tp_rank < tp_size):
        return None
    shard = (prefix.shape[0] + tp_size - 1) // tp_size
    start = tp_rank * shard
    if start + shard > prefix.shape[0]:
        return None
    # The existing attn_res kernel accepts independent row/block strides and
    # only reads these tensors. A block write made after this function returns
    # remains visible through the block view, just as a later index_select saw it.
    return prefix.narrow(0, start, shard), blocks.narrow(0, start, shard)
