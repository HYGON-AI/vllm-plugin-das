# SPDX-License-Identifier: Apache-2.0
"""Prepare private DTK tables before the first rocBLAS call."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import tempfile
from array import array
from collections import Counter
from multiprocessing.util import Finalize
from pathlib import Path

from .policy import BUILTIN, Profile
from .tables import compile_profile

LOG = logging.getLogger(__name__)
ROOT = Path("/opt/dtk/lib/rocblas/library_gpu8")
LIBPATH = "ROCBLAS_TENSILE_LIBPATH"
PROFILE = "VLLM_HCU_GEMM_PROFILE"

# Recorded together on the DTK 27.04 gfx946 image. Table layout is versioned.
FINGERPRINT = {
    "GemmGeneralityAdd_SolutionName_MLS.txt": "6b7e22d48cf8c9b04e5de3ff12c6b32c7a1f0cd137a98a782a817e6eec330b0c",
    "GemmGenerality_SolutionName_AI_MLS.txt": "4a63a8ede7009007d6d4697757ccc863d9607589ceb4d38ba715ee680df9480a",
    "GemmGenerality_SolutionName_MLS.txt": "fa9032530b846dccc512745bfb8739f07c04817e3ad6ff3506ed471071092458",
    "GemmGeneralityAdd_MLS.dat": "3ad9cd1372571aa9cb27d8d2ad286096803c8b0f964b5a6e0150b1c8d54a4bc2",
    "GemmGenerality_AI_MLS.dat": "206714ca6f4007213b2a24e04a82fcf3b202ccd2af6bed82b485a6214e27d2dd",
    "GemmGenerality_MLS.dat": "ff748938b1ff80de72f3f50313151d48a4c2e48dd560681cfc7f6cc0d37f1bc0",
    "../../librocblas.so.5.2": "b6eafbb11d88dde60ea89224492dbe9809a1c8a3187039942a239bb2fbed11f5",
    "../../libhipblas.so.3.2": "8c00099b48487710410ac8a258df61ae747abbcd205bb66cc2171bca485dfb79",
}


def compatible_files(root: Path) -> bool:
    if sys.byteorder != "little" or array("i").itemsize != 4:
        return False
    for name, expected in FINGERPRINT.items():
        hasher = hashlib.sha256()
        with (root / name).open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                hasher.update(block)
        if hasher.hexdigest() != expected:
            LOG.warning("DTK fingerprint mismatch for %s", name)
            return False
    return True


def _prepare():
    """Build private tables for this worker without editing DTK files."""
    private = None
    try:
        profile = Profile.read(BUILTIN)
        if not profile.exact or not compatible_files(ROOT):
            raise ValueError("No verified entries or incompatible DTK/device")
        private = tempfile.TemporaryDirectory(prefix="vllm-hcu-gemm-")
        decisions = compile_profile(ROOT, Path(private.name), profile)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        StopIteration,
        AttributeError,
    ) as exc:
        if private is not None:
            private.cleanup()
        LOG.warning("Cannot prepare private GEMM tables (%s)", exc)
        return None
    LOG.info(
        "GEMM profile decisions %s",
        dict(Counter(x.priority for x in decisions.values())),
    )
    os.environ[LIBPATH] = private.name
    return private


def _release(private):
    if os.environ.get(LIBPATH) == private.name:
        os.environ.pop(LIBPATH)
    private.cleanup()


def activate_worker(device, *, owner=None):
    """Install a process-local profile after device selection, before model loading."""
    if LIBPATH in os.environ or PROFILE in os.environ:
        return
    import torch

    try:
        if not ROOT.is_dir():
            return
        props = torch.cuda.get_device_properties(device)
    except (OSError, RuntimeError) as exc:
        LOG.warning("Cannot check GEMM device (%s)", exc)
        return
    if (
        getattr(props, "gcnArchName", "").split(":")[0] != "gfx946"
        or getattr(props, "multi_processor_count", None) != 96
    ):
        return
    # The worker already owns a HIP context. No child process or GPU probe needed.
    private = _prepare()
    if private is not None:
        # Shutdown invokes this handle explicitly. GC and multiprocessing exit
        # are fallbacks. Finalize is one-shot and ignores forked children.
        try:
            return Finalize(
                obj=owner, callback=_release, args=(private,), exitpriority=-10
            )
        except BaseException:
            _release(private)
            raise


def prepare_qwen3_vl(config, device, *, owner=None):
    """Reject unsupported opt-ins before model loading."""
    import torch
    from vllm import envs

    from vllm_hcu.platforms import envs as henvs

    model = config.model_config
    text = model.hf_text_config
    parallel = config.parallel_config
    if (
        getattr(model.hf_config, "model_type", None) != "qwen3_vl"
        or getattr(text, "hidden_size", None) != 4096
        or getattr(text, "intermediate_size", None) != 12288
        or getattr(text, "num_hidden_layers", None) != 36
        or model.dtype != torch.bfloat16
        or model.quantization is not None
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or config.speculative_config is not None
        or config.scheduler_config.max_num_seqs > 256
        or config.cache_config.block_size != 128
        or config.lora_config is not None
        or envs.VLLM_BATCH_INVARIANT
        or henvs.VLLM_USE_NN
    ):
        raise ValueError(
            "qwen3_vl_phase_gemm requires Qwen3-VL-8B BF16, TP1/PP1, "
            "VLLM_USE_NN=0, 128-token pages and max_num_seqs <= 256 "
            "without LoRA, quantization, speculative decoding or batch invariance"
        )
    if LIBPATH in os.environ or PROFILE in os.environ:
        raise ValueError(
            "qwen3_vl_phase_gemm requires the bundled profile. Unset "
            "ROCBLAS_TENSILE_LIBPATH and VLLM_HCU_GEMM_PROFILE."
        )
    # A warm AOT worker can deserialize the graph before any projection runs.
    # Register the op and its fake implementation before acquiring DTK tables.
    from vllm_hcu.model_executor.layers import qwen3_vl_phase  # noqa: F401

    cleanup = activate_worker(device, owner=owner)
    if cleanup is None:
        raise RuntimeError(
            "qwen3_vl_phase_gemm requires gfx946, 96 CU and the matching DTK 1222 tables"
        )
    LOG.info("Qwen3-VL phase GEMM enabled: native text M <= 256, packed NT otherwise")
    return cleanup
