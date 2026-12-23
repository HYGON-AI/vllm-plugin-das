# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Use a two-stage BF16 fallback for Core's persistent BI GEMM on gfx936."""

from __future__ import annotations

import functools
from types import ModuleType

from ._common import load_exact_module, require_callable, require_exact_signature

TARGET_MODULE = "vllm.model_executor.determinism.batch_invariant"
TARGET_SYMBOL = f"{TARGET_MODULE}._get_matmul_config"
PATCH_ID = "worker.core_fix.batch_invariant.gfx936_bf16"
_MARKER = "_vllm_hcu_gfx936_bi_config"


def _on_gfx936() -> bool:
    # Avoid platform imports while the worker is registering callbacks.
    from vllm_hcu.platforms.hcu import _get_gcn_arch_name

    return _get_gcn_arch_name() == "gfx936"


def apply_to_module(module: ModuleType) -> bool:
    bi = load_exact_module(TARGET_MODULE, module)
    if not bi.envs.VLLM_BATCH_INVARIANT:
        return False
    original = require_callable(bi, "_get_matmul_config", TARGET_SYMBOL)
    if getattr(original, _MARKER, False):
        return False
    require_exact_signature(
        original, TARGET_SYMBOL, positional=("M", "N", "K", "dtype", "default")
    )

    @functools.wraps(original)
    def get_matmul_config(M, N, K, dtype, default):
        # Three stages of the 128x128x64 BF16 tile exceed gfx936 LDS.
        # Adjust only the fallback passed to Core. Its tuned shapes still win.
        if (
            dtype == bi.torch.bfloat16
            and default.get("num_stages") == 3
            and default.get("BLOCK_SIZE_M") == 128
            and default.get("BLOCK_SIZE_N") == 128
            and default.get("BLOCK_SIZE_K") == 64
            and _on_gfx936()
        ):
            default = {**default, "num_stages": 2}
        return original(M, N, K, dtype, default)

    setattr(get_matmul_config, _MARKER, True)
    bi._get_matmul_config = get_matmul_config
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
