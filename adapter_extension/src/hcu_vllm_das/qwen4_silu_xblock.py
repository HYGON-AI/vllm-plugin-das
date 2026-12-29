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

logger = logging.getLogger("hcu_vllm_das.qwen4_dmtp.silu")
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
    meta = tuner.inductor_meta
    # These hooks are process-wide. Leave other devices, plugin-owned tuners
    # and winners that may still be re-tuned and saved by Inductor alone.
    if (
        meta.get("kernel_name") != _KERNEL
        or tuner.triton_meta.get("signature") != _BACKBONE
        or meta.get("coordinate_descent_tuning")
        or meta.get("combo_tuning_groups")
        or tuner._plugins
        or tuner.device_props.type != "hip"
        or tuner.device_props.cc.split(":")[0] != "gfx936"
    ):
        return

    with tuner.lock:
        if len(tuner.launchers) != 1:
            return
        winner = tuner.launchers[0].config
        block = winner.kwargs.get("XBLOCK")
        if not isinstance(block, int) or block <= _XBLOCK:
            return

        # Keep the original tuning result on disk. Build the capped variant
        # locally, using Inductor's device guard when creating its launcher.
        pinned = copy.deepcopy(winner)
        pinned.kwargs["XBLOCK"] = _XBLOCK
        tuner._ensure_kernel_loaded()
        compiled = tuner._precompile_config(pinned)
        results, launchers = tuner.compile_results, tuner.launchers
        try:
            tuner.compile_results = [compiled]
            tuner.launchers = []
            tuner._make_launchers()
            if len(tuner.launchers) != 1:
                raise RuntimeError("Expected one capped SiLU launcher")
            tuner._cached_launcher = None
        except BaseException:
            tuner.compile_results, tuner.launchers = results, launchers
            raise
    logger.info(
        "Qwen4 backbone SiLU: %s XBLOCK=%d -> %d, warps=%d stages=%d "
        "waves_per_eu=%s source=%s",
        _KERNEL, block, _XBLOCK, pinned.num_warps, pinned.num_stages,
        pinned.kwargs.get("waves_per_eu"), getattr(tuner, "filename", None),
    )


def _after_selection(method):
    @functools.wraps(method)
    def wrapped(tuner, *args, **kwargs):
        result = method(tuner, *args, **kwargs)
        # Never suppress an error from Inductor's own compilation or tuning.
        try:
            _cap_winner(tuner)
        except Exception:
            logger.warning("Cannot cap Qwen4 backbone SiLU; keeping the tuned launcher",
                           exc_info=True)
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
        logger.warning("Qwen4 SiLU cap disabled: incompatible Inductor runtime")
        return
    for name in hooks:
        method = getattr(cls, name)
        if not getattr(method, "_qwen4_silu_xblock", False):
            setattr(cls, name, _after_selection(method))


def install_qwen4_silu_xblock(vllm_config, device):
    """Install in a Qwen4 DMTP worker before the first model graph is loaded."""
    if not qwen4_silu_xblock_enabled():
        return
    parallel = getattr(vllm_config, "parallel_config", None)
    if getattr(parallel, "tensor_parallel_size", None) != 1:
        return
    import torch

    if not torch.version.hip:
        return
    props = torch.cuda.get_device_properties(device)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        return
    try:
        from torch._inductor.runtime import triton_heuristics

        _install(triton_heuristics)
    except ImportError:
        logger.warning("Qwen4 SiLU cap disabled: Inductor unavailable", exc_info=True)
