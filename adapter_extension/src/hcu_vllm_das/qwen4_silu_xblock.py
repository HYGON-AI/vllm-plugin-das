# SPDX-License-Identifier: Apache-2.0
"""Cap oversized Qwen4 backbone SiLU tiles after Inductor selects a winner.

DFlash's candidate selector has the same generated kernel name, but only
one symbolic stride. Leave its tuning, and unknown signatures, alone.
"""
from __future__ import annotations

import copy
import functools
import logging

from .environment import qwen4_silu_xblock_enabled

_LOG = logging.getLogger("hcu_vllm_das.qwen4_dmtp.silu")
_KERNEL = "triton_poi_fused_mul_silu_slice_0"
_XBLOCK = 1024
# Torch 2.13 dynamic [rows, 1024] -> [rows, 512] backbone specialization.
_BACKBONE = {
    "in_ptr0": "*bf16",
    "out_ptr0": "*bf16",
    "ks0": "i64",
    "ks1": "i64",
    "xnumel": "i32",
    "XBLOCK": "constexpr",
}


def _cap_winner(tuner):
    if (tuner.inductor_meta.get("kernel_name") != _KERNEL
            or tuner.triton_meta.get("signature") != _BACKBONE
            or len(tuner.launchers) != 1):
        return

    winner = tuner.launchers[0].config
    block = winner.kwargs.get("XBLOCK")
    if not isinstance(block, int) or block <= _XBLOCK:
        return

    # Keep the original tuning result on disk. Build the capped variant
    # locally, using Inductor's device guard when creating its launcher.
    pinned = copy.deepcopy(winner)
    pinned.kwargs["XBLOCK"] = _XBLOCK
    results, launchers = tuner.compile_results, tuner.launchers
    try:
        tuner._ensure_kernel_loaded()
        compiled = tuner._precompile_config(pinned)
        tuner.compile_results = [compiled]
        tuner.launchers = []
        tuner._make_launchers()
    except Exception:
        tuner.compile_results, tuner.launchers = results, launchers
        _LOG.warning("Cannot cap Qwen4 backbone SiLU; keeping the tuned launcher",
                     exc_info=True)
        return
    _LOG.info(
        "Qwen4 backbone SiLU: %s XBLOCK=%d -> %d, warps=%d stages=%d "
        "waves_per_eu=%s source=%s",
        _KERNEL, block, _XBLOCK, pinned.num_warps, pinned.num_stages,
        pinned.kwargs.get("waves_per_eu"), tuner.filename,
    )


def _after_selection(method):
    @functools.wraps(method)
    def wrapped(tuner, *args, **kwargs):
        result = method(tuner, *args, **kwargs)
        _cap_winner(tuner)
        return result

    wrapped._qwen4_silu_xblock = True
    return wrapped


def _install(heuristics):
    cls = getattr(heuristics, "CachingAutotuner", None)
    # Cache hits, including static AOT, converge in precompile. On misses
    # wait for stock autotuning to finish instead of guessing a winner.
    hooks = ("precompile", "autotune_to_one_config")
    required = hooks + ("_ensure_kernel_loaded", "_precompile_config", "_make_launchers")
    if not all(callable(getattr(cls, name, None)) for name in required):
        _LOG.warning("Qwen4 SiLU cap disabled: incompatible Inductor runtime")
        return
    for name in hooks:
        method = getattr(cls, name)
        if not getattr(method, "_qwen4_silu_xblock", False):
            setattr(cls, name, _after_selection(method))


def install_qwen4_silu_xblock(vllm_config, device):
    """Install in a Qwen4 DMTP worker before the first model graph is loaded."""
    if (vllm_config.parallel_config.tensor_parallel_size != 1
            or not qwen4_silu_xblock_enabled()):
        return
    import torch

    if not torch.version.hip:
        return
    props = torch.cuda.get_device_properties(device)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        return
    from torch._inductor.runtime import triton_heuristics

    _install(triton_heuristics)
