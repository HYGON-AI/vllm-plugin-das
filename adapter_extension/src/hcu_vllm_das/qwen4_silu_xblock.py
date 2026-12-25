# SPDX-License-Identifier: Apache-2.0
"""Keep small Qwen4 DMTP SiLU launches parallel on gfx936.

The same generated kernel name is used in the backbone and the DFlash
candidate selector. Their launch options need not match. Torch 2.13 uses
check_autotune_cache both for source compilation and for rechecking static
AOT bundles. A singleton result lets the latter compile a missing variant.
"""
from __future__ import annotations

import copy
import functools
import logging

from .environment import qwen4_silu_xblock_enabled

_LOG = logging.getLogger("hcu_vllm_das.qwen4_dmtp.silu")
_KERNEL = "triton_poi_fused_mul_silu_slice_0"
_XBLOCK = 1024


def _pin(configs):
    # A cache hit supplies one tuned config. On a miss, prefer the closest
    # existing size in heuristic order, including a native 1024 if available.
    candidates = [c for c in configs if isinstance(c.kwargs.get("XBLOCK"), int)
                  and c.kwargs["XBLOCK"] > 0]
    if not candidates:
        return None
    base = min(candidates, key=lambda c: abs(c.kwargs["XBLOCK"] - _XBLOCK))
    pinned = copy.deepcopy(base)
    pinned.kwargs["XBLOCK"] = _XBLOCK
    return base, pinned


def _install(heuristics):
    original = getattr(heuristics, "check_autotune_cache", None)
    if original is None or not hasattr(heuristics, "triton_config_to_hashable"):
        _LOG.warning("Qwen4 SiLU pin disabled: incompatible Inductor runtime")
        return
    if getattr(original, "_qwen4_silu_xblock", False):
        return
    logged = set()

    @functools.wraps(original)
    def check(configs, filename, inductor_meta):
        result = original(configs, filename, inductor_meta)
        if inductor_meta.get("kernel_name") != _KERNEL:
            return result
        selected = _pin(result[0])
        if selected is None:
            return result
        base, pinned = selected
        key = heuristics.triton_config_to_hashable(pinned)
        if (filename, key) not in logged:
            logged.add((filename, key))
            _LOG.info(
                "Qwen4 SiLU pin: %s XBLOCK=%s -> %d, warps=%d stages=%d "
                "waves_per_eu=%s source=%s",
                _KERNEL, base.kwargs["XBLOCK"], _XBLOCK, pinned.num_warps,
                pinned.num_stages, pinned.kwargs.get("waves_per_eu"), filename,
            )
        # Do not save a forced choice to the shared autotuning cache.
        return [pinned], None, {"autotune_cache_state": "only 1 config", "only_config": key}

    check._qwen4_silu_xblock = True
    heuristics.check_autotune_cache = check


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
