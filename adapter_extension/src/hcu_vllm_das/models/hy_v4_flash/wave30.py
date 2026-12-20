# SPDX-License-Identifier: Apache-2.0
"""Prepare a private reduction before the first iHC layer is constructed."""

import hashlib
from functools import lru_cache
from pathlib import Path
import shutil

import torch

from ...environment import fp8_fusions_enabled

operator = None


@lru_cache(maxsize=1)
def prepare():
    global operator
    if not (
        torch.version.hip
        and fp8_fusions_enabled()
        and shutil.which("hipcc")
        and shutil.which("ninja")
        and torch.cuda.is_available()
    ):
        return
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (gpu.gcnArchName.split(":")[0], gpu.multi_processor_count) != ("gfx936", 80):
        return
    from torch.utils.cpp_extension import _get_build_directory, load

    asset = Path(__file__).resolve().parents[2] / "csrc" / "hy4_partials.cu"
    flags = ["-O3", "-fno-fast-math", "-ffp-contract=off", "--offload-arch=gfx936"]
    src = asset.read_bytes()
    digest = hashlib.sha256(
        src + repr((torch.__version__, torch.version.hip, flags)).encode()
    ).hexdigest()[:20]
    name = "hcu_hy4_partials_" + digest
    folder = Path(_get_build_directory(name, False))
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / asset.name
    # Write a complete immutable copy before hipify sees it.
    import tempfile

    if not dst.exists():
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(src)
        Path(tmp.name).replace(dst)
    if dst.read_bytes() != src:
        raise RuntimeError("Inconsistent iHC source cache")
    load(
        name=name,
        sources=[str(dst)],
        extra_cuda_cflags=flags,
        build_directory=str(folder),
        is_python_module=False,
        verbose=False,
    )
    operator = torch.ops.hcu_vllm_das.hy4_wave_partials


def supported(x, weight):
    return (
        operator is not None
        and x.is_cuda
        and x.device == weight.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.float32
        and x.ndim == 3
        and x.shape[1:] == (4, 3072)
        and 96 <= x.shape[0] <= 8192
        and weight.numel() == 8 * 12288
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 8 == 0
        and weight.data_ptr() % 16 == 0
    )
