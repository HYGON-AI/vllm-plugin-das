# SPDX-License-Identifier: Apache-2.0
"""Optional gfx936 reductions over DSpine2's dynamic vocabulary."""

import ctypes
import logging
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

from ..environment import _flag

logger = logging.getLogger(f"vllm.{__name__}")


@lru_cache(maxsize=1)
def _load():
    src = Path(__file__).resolve().parents[1] / "csrc" / "dspine2"
    # The process owns the loaded image. No shared writable .so cache or
    # race between simultaneously starting DP ranks.
    with tempfile.TemporaryDirectory(prefix="dspine2-") as directory:
        library = Path(directory) / "vocab.so"
        subprocess.run(
            [
                "/opt/dtk/bin/hipcc",
                "-x",
                "hip",
                "--offload-arch=gfx936",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(src / "indexed_scores.hip"),
                str(src / "weighted_embedding.hip"),
                "-o",
                str(library),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(library))
    ptr = ctypes.c_void_p
    lib.indexed_scores.argtypes = [ptr] * 4 + [ctypes.c_int, ctypes.c_int, ptr]
    lib.weighted_embedding.argtypes = [ptr] * 4 + [ctypes.c_int, ptr]
    logger.info("DSpine2 enabled gfx936 HIP vocabulary reductions")
    return lib


def load_vocab_ops(head, embedding):
    if not (
        head.is_cuda
        and torch.version.hip
        and _flag("VLLM_HCU_DSPINE2_FUSED", default=False)
        and head.is_contiguous()
        and embedding.is_contiguous()
        and head.data_ptr() % 16 == 0
        and head.device == embedding.device
        and torch.cuda.get_device_properties(head.device).gcnArchName.split(":")[0]
        == "gfx936"
    ):
        return None
    try:
        return _load()
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.warning("DSpine2 HIP build failed, using PyTorch: %s", exc)
        return None


def indexed_scores(lib, head, query, ids):
    if lib is None:
        return (head[ids].float() * query.float().unsqueeze(-2)).sum(-1)
    width = ids.shape[-1]
    assert width in (512, 1024) and query.dtype == torch.bfloat16
    assert query.shape == (*ids.shape[:-1], 2048) and ids.dtype == torch.long
    query, ids = query.contiguous(), ids.contiguous()
    out = torch.empty(ids.shape, device=query.device, dtype=torch.float32)
    error = lib.indexed_scores(
        head.data_ptr(),
        query.data_ptr(),
        ids.data_ptr(),
        out.data_ptr(),
        ids.numel() // width,
        width,
        torch.cuda.current_stream(query.device).cuda_stream,
    )
    if error:
        raise RuntimeError(f"DSpine2 indexed_scores HIP error {error}")
    return out


def weighted_embedding(lib, embedding, probs, ids):
    if lib is None:
        return (probs.float()[..., None] * embedding[ids].float()).sum(-2)
    assert probs.shape == ids.shape and ids.shape[-1] == 512
    assert probs.dtype == torch.bfloat16 and ids.dtype == torch.long
    probs, ids = probs.contiguous(), ids.contiguous()
    out = torch.empty((*ids.shape[:-1], 2048), device=ids.device, dtype=torch.float32)
    error = lib.weighted_embedding(
        embedding.data_ptr(),
        probs.data_ptr(),
        ids.data_ptr(),
        out.data_ptr(),
        ids.numel() // 512,
        torch.cuda.current_stream(ids.device).cuda_stream,
    )
    if error:
        raise RuntimeError(f"DSpine2 weighted_embedding HIP error {error}")
    return out
