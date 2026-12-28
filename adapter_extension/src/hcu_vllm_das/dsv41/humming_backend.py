# SPDX-License-Identifier: Apache-2.0
"""Startup checks for the optional Humming HIP backends. Never probe in forward."""
from __future__ import annotations

from inspect import signature
import logging
import os

import torch

_LOG = logging.getLogger("vllm." + __name__)
_SWITCH = "HCU_DSV41_HUMMING"


def mode(group):
    from ..environment import optional_custom_ops_allowed

    if not optional_custom_ops_allowed():
        return "native"
    value = os.getenv(_SWITCH, "auto").strip().lower()
    if value == "auto":
        value = os.getenv(f"{_SWITCH}_{group}", "auto").strip().lower()
    if value not in ("auto", "native", "humming"):
        raise ValueError(f"{_SWITCH} ({group}) must be auto, native or humming, got {value!r}")
    return value


def validate_megamoe_backend(cfg):
    """Check the W4A8 target before vLLM selects separate MoE constructors."""
    # A DSpark draft has PCP1 attention even when it shares the target EP8.
    if cfg.parallel_config.prefill_context_parallel_size != 8:
        return
    from vllm.distributed import get_ep_group

    ep = get_ep_group()
    # All ranks participate, including native and ordinary DeepGEMM workers.
    # Otherwise a local configuration error can strand peers in weight loading.
    error = None
    actual = None
    try:
        actual = cfg.kernel_config.moe_backend
        if mode("MEGAMOE") == "humming" and actual != "deep_gemm_mega_moe":
            error = ("Humming MegaMoE requires moe_backend=deep_gemm_mega_moe, "
                     f"got moe_backend={actual}")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    votes = [None] * ep.world_size
    with torch.inference_mode(False):
        torch.distributed.all_gather_object(votes, (actual, error), group=ep.cpu_group)
    for rank, (_, reason) in enumerate(votes):
        if reason:
            raise RuntimeError(f"EP rank {rank}: {reason}")
    if len({backend for backend, _ in votes}) != 1:
        raise RuntimeError(f"moe_backend differs across EP ranks: {votes}")


def unsupported(cfg, device):
    from ..dsa_prefill_pages import is_layer_split_mooncake_producer

    offload = getattr(cfg, "offload_config", None)
    if (getattr(getattr(offload, "uva", None), "cpu_offload_gb", 0)
            or getattr(getattr(offload, "prefetch", None), "offload_group_size", 0)):
        return "packed weights require resident layers"
    if (not torch.version.hip or not cfg.model_config.enforce_eager
            or cfg.parallel_config.prefill_context_parallel_size != 8
            or cfg.parallel_config.tensor_parallel_size != 1
            or not is_layer_split_mooncake_producer(cfg)):
        return "requires an eager HIP PCP8 TP1 LayerSplit producer"
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(":")[0] != "gfx938" or props.multi_processor_count != 64:
        return "requires gfx938 with 64 CUs"
    return None


def _require_symbols(unit, names):
    from humming.jit.hip import has_symbol

    for name in names:
        if not has_symbol(unit, name, "gfx938"):
            raise ImportError(f"{unit} lacks {name}")


def pack_projection(pack, weight, n, k):
    # CT owns the transposed backing storage even after a successful install.
    packed = pack(weight.detach().t().clone(memory_format=torch.contiguous_format))
    if (not isinstance(packed, torch.Tensor) or packed.layout != torch.strided
            or packed.shape != (k // 64, n // 32, 2, 64, 4)
            or packed.device != weight.device or packed.dtype != torch.int32
            or not packed.is_contiguous() or packed.is_neg()):
        raise ValueError(f"Unexpected Humming N32 weight layout for N={n}, K={k}")
    return packed


def prepare_projection(name, index, strict, build):
    """Only known, local packing failures can fall back without a group error."""
    try:
        return build()
    except Exception as exc:
        reason = f"layer {index} {name}: {type(exc).__name__}: {exc}"
        if strict or not isinstance(exc, (ImportError, OSError, torch.OutOfMemoryError, TypeError, ValueError)):
            raise RuntimeError(reason) from exc
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        _LOG.warning("Humming projection skipped on rank %d, keeping native: %s", rank, reason)
        return None


def probe_projections():
    from humming.ops.hip_w8a8 import hip_w8a8_gemm, pack_w8a8_n32

    signature(pack_w8a8_n32).bind(None)
    gemm = signature(hip_w8a8_gemm)
    kwargs = dict(gemm_type="dense", weight_format="mmac_n32", output_dtype=torch.bfloat16)
    gemm.bind(None, None, None, None, **kwargs)  # Main WQ-B uses the default schedule.
    gemm.bind(None, None, None, None, schedule_id=35, **kwargs)
    _require_symbols("w8a8_n32", ("humming_pack_w8a8_n32", "humming_gemm_w8a8_n32"))
    return pack_w8a8_n32, hip_w8a8_gemm


def probe_mega(device):
    from humming.ops.hip_megamoe import (
        HummingMegaMoEPool, HummingMegaMoEPrefillPlan, MoESpec,
        check_n32_weight, query_layout_v2,
    )
    from humming.ops.hip_w4a8 import pack_w4a8_n32

    spec = MoESpec(8, 448, 6, 5120, 2304, 4096)
    spec.validate()
    signature(HummingMegaMoEPool).bind(None, device, control_group=None)
    signature(HummingMegaMoEPool.get_prefill_plan).bind(None, spec)
    close = signature(HummingMegaMoEPool.close)
    close.bind(None)  # Normal EP teardown.
    close.bind(None, collective=False)  # Local cleanup after failed initialization.
    signature(HummingMegaMoEPrefillPlan.forward).bind(
        None, None, None, None, None, None, None, x_bf16=None, out=None,
        routed_scale=1.0, activation_limit=10.0, global_max_tokens=None)
    signature(pack_w4a8_n32).bind(None)
    signature(check_n32_weight).bind(spec, None, None, 4608, 5120, device)
    # Force local JIT/link failures before entering any Humming IPC collective.
    query_layout_v2(device, "prefill", spec)
    _require_symbols("w4a8_n32", ("humming_pack_n32",))
    _require_symbols("megamoe_prefill_n32", (
        "hm_p_stage_v2", "hm_p_prepare_and_gather_v2", "hm_p_w13_paired_quant_v2",
        "hm_p_w2_phase_v2", "hm_p_send_phase_v2", "hm_p_return_barrier_v2",
        "hm_p_combine_receive_v2"))
    return spec, HummingMegaMoEPool, pack_w4a8_n32, check_n32_weight


def probe(cfg, device, loader, *, ep=None):
    """Catch optional imports and JIT errors only, never errors in a live collective."""
    try:
        reason = unsupported(cfg, device)
        if reason:
            return None, reason
        # All 40 layers use one EP group. Cache the library check, including
        # a missing toolchain, without caching per-layer shape/placement votes.
        if ep is not None:
            cached = getattr(ep, "_hcu_humming_probe", None)
            if cached is not None and cached[0] == device:
                return cached[1]
        result = (loader(), None)
    except Exception as exc:
        result = (None, f"{type(exc).__name__}: {exc}")
    if ep is not None:
        ep._hcu_humming_probe = (device, result)
    return result


def fallback(group, selection, reason):
    if selection == "humming":
        raise RuntimeError(f"Humming {group} required but unavailable: {reason}")
    _LOG.info("Humming %s: native (%s)", group, reason)


def agree(votes):
    """All EP peers see the same ordered votes before mutating any CT parameter."""
    selections = {selection for selection, _ in votes}
    if len(selections) != 1:
        raise RuntimeError(f"Humming MegaMoE mode differs across EP ranks: {votes}")
    selection = votes[0][0]
    if selection == "native":
        return False, "disabled"
    for rank, (_, reason) in enumerate(votes):
        if reason:
            if selection == "humming":
                raise RuntimeError(f"Humming MegaMoE required but unavailable on EP rank {rank}: {reason}")
            return False, f"rank {rank}: {reason}"
    return True, None
