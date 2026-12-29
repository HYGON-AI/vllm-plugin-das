# SPDX-License-Identifier: Apache-2.0
"""Recognize discarded V2 draft outputs only. All target collectives stay intact."""

import hashlib
import sys
from functools import lru_cache
from pathlib import Path

CORE = {
    "vllm.v1.worker.gpu.model_runner": "e5d722a7d3a27730669b8e4d682cfb21cdfc3e4e70d115fa8195501866c8b42c",
    "vllm.v1.worker.gpu_worker": "e46a2659842b5b0238ca5d13ecb4a2dcff91f028493a7117d666edb0785a742c",
}


@lru_cache(maxsize=2)
def matches(module, filename):
    return hashlib.sha256(Path(filename).read_bytes()).hexdigest() == CORE[module]


def supported(owner, state):
    if (
        state is None
        or owner.dp_size < 2
        or owner._hy4_pd_role is not None
        or owner._flash_pd
        or owner._hisparse_config_owner is not None
        or not (owner._flash_ep_graph or owner._flash_tp_dp_graph)
    ):
        return False
    cfg = owner._draft_vllm_config
    p = cfg.parallel_config
    return (
        cfg.kv_transfer_config is None
        and p.is_moe_model is False
        and p.enable_expert_parallel is False
        and p.pipeline_parallel_size == 1
        and p.tensor_parallel_size == owner._flash_ep_target_tp_size
    )


def idle_only(owner, state):
    if not supported(owner, state):
        return False
    # Caller is propose. Permit only PyTorch inference_mode wrappers between
    # _dummy_run and execute_dummy_batch, never capture/profile/warmup callers.
    frame = sys._getframe(1).f_back
    for module, name in zip(CORE, ("_dummy_run", "execute_dummy_batch")):
        while (
            frame
            and frame.f_code.co_name == "decorate_context"
            and frame.f_globals.get("__name__") == "torch.utils._contextlib"
        ):
            frame = frame.f_back
        if (
            frame is None
            or frame.f_code.co_name != name
            or frame.f_globals.get("__name__") != module
            or not matches(module, frame.f_code.co_filename)
        ):
            return False
        frame = frame.f_back
    return True
