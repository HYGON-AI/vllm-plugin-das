# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""BoltOPs row-split hc_combine_norm dispatch for Qwen4 prefill."""

from __future__ import annotations

import functools
import logging
from importlib import import_module
from types import ModuleType

import torch

from ..environment import optional_custom_ops_allowed

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:  # pragma: no cover
    logger = logging.getLogger(__name__)

# Pure-GPU HIP-graph benchmarks show row-split wins cleanly from N >= 512
# on both gfx938 (1.22x-2.14x op, 1.06x-1.13x full HC block) and gfx936
# (1.15x-1.24x op, 1.02x-1.06x full HC block) with zero decode regression.
_MIN_ROWS = 512
_CORE_ORIG = None
_BOLTOPS_MOD: ModuleType | None = None
_HIT_LOGGED = False


def _load_boltops_module() -> ModuleType | None:
    for name in (
        "boltops.generic.triton.hc_combine",
        "boltops.generic.triton.hc_combine_norm",
    ):
        try:
            mod = import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name is not None and (
                name == exc.name or name.startswith(exc.name + ".")
            ):
                continue
            logger.warning("Failed to load %s: %s", name, exc)
            return None
        except Exception as exc:
            logger.warning("Failed to load %s: %s", name, exc)
            return None
        if callable(vars(mod).get("_hc_combine_norm_row_split")):
            return mod
    return None


def _ensure_custom_op():
    if not hasattr(torch.ops, "hcu_das_qwen4") or not hasattr(
        torch.ops.hcu_das_qwen4, "hc_combine_norm_v4"
    ):

        @torch.library.custom_op(
            "hcu_das_qwen4::hc_combine_norm_v4",
            mutates_args=(),
        )
        def _hc_combine_norm_v4(
            residual: torch.Tensor,
            block_output: torch.Tensor,
            injection_logits: torch.Tensor,
            norm_weight: torch.Tensor,
            eps: float,
            hc_count: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            mod = _BOLTOPS_MOD
            orig = _CORE_ORIG
            if (
                mod is not None
                and optional_custom_ops_allowed()
                and residual.is_cuda
                and residual.ndim == 2
                and residual.is_contiguous()
                and hc_count > 0
                and residual.shape[1] % hc_count == 0
                and block_output.is_cuda
                and block_output.device == residual.device
                and block_output.dtype == residual.dtype
                and block_output.shape == (residual.shape[0], residual.shape[1] // hc_count)
                and block_output.stride(1) == 1
                and injection_logits.is_cuda
                and injection_logits.device == residual.device
                and injection_logits.dtype == residual.dtype
                and injection_logits.shape == (residual.shape[0], hc_count)
                and injection_logits.stride(1) == 1
                and norm_weight.is_cuda
                and norm_weight.device == residual.device
                and norm_weight.dtype == residual.dtype
                and norm_weight.is_contiguous()
                and norm_weight.numel() == residual.shape[1]
            ):
                rows, dim = residual.shape
                min_rows = max(_MIN_ROWS, int(getattr(mod, "_MIN_ROW_TOKENS", _MIN_ROWS)))
                split_supported = getattr(mod, "_split_supported", None)
                if rows >= min_rows and (
                    split_supported is None or split_supported(dim // hc_count)
                ):
                    global _HIT_LOGGED
                    if not _HIT_LOGGED:
                        _HIT_LOGGED = True
                        logger.info(
                            "HCU Qwen4 hc_combine_norm active (boltops row-split, "
                            "rows=%d, dim=%d, hc=%d)",
                            rows,
                            dim,
                            hc_count,
                        )
                    return mod._hc_combine_norm_row_split(
                        residual,
                        block_output,
                        injection_logits,
                        norm_weight,
                        eps,
                        hc_count,
                    )
            assert orig is not None
            return orig(
                residual,
                block_output,
                injection_logits,
                norm_weight,
                eps,
                hc_count,
            )

        @_hc_combine_norm_v4.register_fake
        def _hc_combine_norm_v4_fake(
            residual: torch.Tensor,
            block_output: torch.Tensor,
            injection_logits: torch.Tensor,
            norm_weight: torch.Tensor,
            eps: float,
            hc_count: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                residual.new_empty(residual.shape),
                residual.new_empty(residual.shape),
            )

    return torch.ops.hcu_das_qwen4.hc_combine_norm_v4


def install() -> bool:
    """Rebind Core Qwen4 ``hc_combine_norm`` to opaque BoltOPs v4 dispatch."""
    if not optional_custom_ops_allowed():
        return False
    mod = _load_boltops_module()
    if mod is None:
        return False
    try:
        import vllm.models.qwen4_exp.amd.hyperconnection as hc_conn
        import vllm.models.qwen4_exp.amd.ops.hc as hc_mod
    except ImportError:
        return False

    if getattr(hc_mod.hc_combine_norm, "_hcu_boltops_v4", False):
        return True

    global _CORE_ORIG, _BOLTOPS_MOD
    orig = hc_mod.hc_combine_norm
    _CORE_ORIG = orig
    _BOLTOPS_MOD = mod
    dispatch = _ensure_custom_op()

    @functools.wraps(orig)
    def fused_hc_combine_norm(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        hc_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return dispatch(
            residual,
            block_output,
            injection_logits,
            norm_weight,
            eps,
            hc_count,
        )

    fused_hc_combine_norm._hcu_boltops_v4 = True
    hc_mod.hc_combine_norm = fused_hc_combine_norm
    if getattr(hc_conn, "hc_combine_norm", None) is orig:
        hc_conn.hc_combine_norm = fused_hc_combine_norm
    logger.info(
        "Enabled HCU BoltOPs row-split hc_combine_norm dispatch (N >= %d)",
        max(_MIN_ROWS, int(getattr(mod, "_MIN_ROW_TOKENS", _MIN_ROWS))),
    )
    return True
