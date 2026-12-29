"""AITER ASM GEMMs with vLLM's dynamic INT8 and activation semantics."""

from __future__ import annotations

import ctypes
import functools
import logging
import os
import subprocess
from pathlib import Path

import torch

from ..environment import qwen4_optional_ops_enabled
from ..qwen4_aiter_ops import prebuilt

_LOG = logging.getLogger(f"vllm.{__name__}")


@functools.lru_cache(maxsize=1)
def _load_dpep_act_quant():
    if os.environ.get("VLLM_HCU_DPEP_ACT_QUANT", "1") == "0":
        return None
    lib_path = Path(
        os.environ.get(
            "VLLM_HCU_DPEP_ACT_QUANT_LIB",
            "~/.local/lib/dpep-opt/libdpep_act_quant.so",
        )
    ).expanduser()
    try:
        fn = ctypes.CDLL(str(lib_path)).dpep_act_quant
    except (OSError, AttributeError) as exc:
        _LOG.warning("dpep_act_quant unavailable (%s); falling back to silu_and_mul+quant", exc)
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    _LOG.info("HCU AITER INT8 MoE enabled fused dpep_act_quant (%s)", lib_path)
    return fn


@functools.lru_cache(maxsize=1)
def _load_moe_map_sort():
    if os.environ.get("VLLM_HCU_MOE_MAP_SORT", "1") == "0":
        return None
    lib_path = Path(
        os.environ.get(
            "VLLM_HCU_MOE_MAP_SORT_LIB",
            "~/.local/lib/vllm-hcu/libmoe_map_sort_v1.so",
        )
    ).expanduser()
    try:
        fn = ctypes.CDLL(str(lib_path)).hcu_moe_map_and_sort_v1
    except (OSError, AttributeError) as exc:
        _LOG.warning("moe_map_sort unavailable (%s); retaining _route_kernel + moe_sorting_fwd", exc)
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    _LOG.info("HCU AITER INT8 MoE enabled fused pure-HIP moe_map_and_sort_v1 (%s)", lib_path)
    return fn


@functools.lru_cache(maxsize=2)
def _load_masked_moe_sum(qwen4_ops=False):
    if os.environ.get("VLLM_HCU_MASKED_MOE_SUM", "1") == "0":
        return None
    lib_path = Path(
        os.environ.get(
            "VLLM_HCU_MASKED_MOE_SUM_LIB",
            "~/.local/lib/vllm-hcu/libmasked_moe_sum_v1.so",
        )
    ).expanduser()
    if not lib_path.is_file() and not qwen4_ops:
        # Preserve the existing standalone build for other INT8 models.
        build_sh = Path(__file__).resolve().parents[1] / "csrc/masked_moe_sum/build.sh"
        if build_sh.is_file():
            try:
                subprocess.run(["bash", str(build_sh), str(lib_path)], check=True, capture_output=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                _LOG.warning("Failed to build masked_moe_sum (%s): %s", build_sh, exc)
                return None
    elif not lib_path.is_file() and not os.environ.get("VLLM_HCU_MASKED_MOE_SUM_LIB"):
        from ..build_qwen4_gfx936 import build_library

        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
            return None
        # Do not expose a gfx936-only binary via the legacy, shared default.
        lib_path = lib_path.parent / "gfx936" / lib_path.name
        if not lib_path.is_file():
            try:
                build_library("masked_moe_sum", lib_path)
            except (OSError, subprocess.CalledProcessError) as exc:
                _LOG.warning("Failed to build masked_moe_sum: %s; using moe_sum", exc)
                return None
    try:
        fn = ctypes.CDLL(str(lib_path)).hcu_masked_moe_sum_v1
    except (OSError, AttributeError) as exc:
        _LOG.warning("masked_moe_sum unavailable (%s); retaining torch.zeros + ops.moe_sum", exc)
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    _LOG.info("HCU AITER INT8 MoE enabled pure-HIP masked_moe_sum_v1 (%s)", lib_path)
    return fn


def _select_tuned_sol_id1(
    default_sol_id1: int,
    sol_id2: int,
    block: int,
    m: int,
    w1_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
) -> int:
    """Return empirically optimal bit-exact gfx936 Stage-1 SOL_ID for EP2 E=128 Qwen4."""
    if os.environ.get("VLLM_HCU_MOE_TUNED_SOL1", "1") == "0":
        return default_sol_id1
    if (
        block == 16
        and sol_id2 == 20000
        and w1_shape == (128, 1024, 2048)
        and w2_shape == (128, 2048, 512)
    ):
        if 8 <= m <= 16:
            return 10006
        if 17 <= m <= 256:
            return 10007
    return default_sol_id1


def unsupported_reason(arguments: dict[str, object], native: object) -> str | None:
    """Inspect metadata before launching any sorting or expert kernel."""
    if not all(
        callable(getattr(native, name, None))
        for name in ("moe_sorting_fwd", "asm_fmoe_a8")
    ):
        return "missing-stage-api"
    config = getattr(arguments["moe_config"], "config", None)
    if not isinstance(config, dict) or not all(
        isinstance(config.get(key), int) and config[key] > 0
        for key in ("SOL_ID1", "SOL_ID2", "BLOCK_SIZE_M")
    ):
        return "unsupported-stage-config"
    if config.get("PADDED_K") is not None:
        return "padded-layout"
    if arguments["activation"] != "silu":
        return "unsupported-stage-activation"
    hidden = arguments["hidden_states"]
    if (
        hidden.dtype not in (torch.bfloat16, torch.float16)
        or arguments["output_dtype"] != hidden.dtype
    ):
        return "unsupported-stage-dtype"
    if any(
        arguments.get(key) is not None
        for key in ("w1_zp", "w2_zp", "a1_scale", "a2_scale")
    ):
        return "unsupported-stage-quantization"
    for name in (
        "hidden_states",
        "w1",
        "w2",
        "topk_ids",
        "topk_weights",
        "w1_scale",
        "w2_scale",
    ):
        value = arguments.get(name)
        if (
            not isinstance(value, torch.Tensor)
            or not value.is_contiguous()
            or value.device != hidden.device
        ):
            return "unsupported-stage-tensor"
    if arguments["w1"].dtype != torch.int8 or arguments["w2"].dtype != torch.int8:
        return "unsupported-stage-weights"
    if (
        arguments["topk_ids"].dtype not in (torch.int32, torch.int64)
        or arguments["topk_weights"].dtype != torch.float32
    ):
        return "unsupported-stage-routing"
    for name, weight in (("w1_scale", arguments["w1"]), ("w2_scale", arguments["w2"])):
        scale = arguments[name]
        if scale.dtype != torch.float32 or tuple(scale.shape) != (*weight.shape[:2], 1):
            return "unsupported-stage-scales"
    mask = arguments["expert_map"]
    if mask is not None and (
        mask.dtype != torch.int32
        or mask.ndim != 1
        or not mask.is_contiguous()
        or mask.device != hidden.device
        or mask.numel() < arguments["global_num_experts"]
    ):
        return "unsupported-stage-mask"
    local_experts = arguments["w1"].shape[0]
    global_experts = arguments["global_num_experts"]
    top_k = arguments["topk_ids"].shape[1]
    if global_experts <= 0 or (mask is None and local_experts != global_experts):
        return "expert-domain"
    if top_k <= 0 or local_experts < top_k or local_experts <= 0:
        return "local-expert-domain"
    # Native ASM uses 32-bit buffer descriptors. Do not launch a stage whose
    # route workspace reaches that byte bound; official fallback owns it.
    routes = arguments["topk_ids"].numel()
    width = max(arguments["w1"].shape[1], arguments["w2"].shape[1])
    if routes * width * hidden.element_size() >= 2**31:
        return "stage-buffer-bound"
    return None


def _prepare_sorting_routes(topk_ids, expert_map, global_num_experts, local_num_experts):
    """Preserve canonical local slots and keep padding out of native sorting."""
    if expert_map is not None and topk_ids.is_cuda:
        from .int8_routes import prepare
        return prepare(topk_ids, expert_map, global_num_experts, local_num_experts)
    if expert_map is None and topk_ids.dtype == torch.int32:
        return topk_ids, global_num_experts
    valid = (topk_ids >= 0) & (topk_ids < global_num_experts)
    if expert_map is None:
        return torch.where(valid, topk_ids, -1).to(torch.int32), global_num_experts
    # Check original IDs before narrowing: int64 overflow and negative padding
    # must not wrap or index an unrelated (including trailing) map entry.
    indices = topk_ids.clamp(0, global_num_experts - 1).to(torch.int64)
    mapped = expert_map.index_select(0, indices.reshape(-1)).reshape_as(topk_ids)
    return torch.where(valid, mapped, -1).to(torch.int32), local_num_experts


def ipc_prequant(hidden_states):
    """Return validated IPC data. The carrier itself has no activation values."""
    pair = getattr(hidden_states, "_hcu_prequant", None)
    if pair is None:
        return None
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise ValueError("Expected IPC INT8 activations and per-token scales")
    q, scale = pair
    if not (
        isinstance(q, torch.Tensor)
        and isinstance(scale, torch.Tensor)
        and q.shape == hidden_states.shape
        and scale.shape == (hidden_states.shape[0], 1)
        and q.dtype == torch.int8
        and scale.dtype == torch.float32
        and q.device == scale.device == hidden_states.device
        and q.is_contiguous()
        and scale.is_contiguous()
    ):
        raise ValueError("Invalid IPC INT8 activations or per-token scales")
    return pair


def execute(
    *,
    native: object,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    moe_config,
    w1_scale,
    w2_scale,
    expert_map,
    global_num_experts,
    output_dtype,
    output=None,
    qwen4_ops=False,
    **unused,
):
    """Run ASM stages; reuse a compatible hint for the final reduction only."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.int8_utils import (
        per_token_quant_int8,
    )

    config = moe_config.config
    m = hidden_states.shape[0]
    reuse_output = (
        isinstance(output, torch.Tensor)
        and tuple(output.shape) == (m, w2.shape[1])
        and output.dtype == output_dtype
        and output.device == hidden_states.device
        and output.is_contiguous()
        and output.data_ptr() % 16 == 0
    )
    if m == 0:
        return output if reuse_output else torch.empty(
            (0, w2.shape[1]), dtype=output_dtype, device=hidden_states.device
        )
    prequant = ipc_prequant(hidden_states)
    top_k = topk_ids.shape[1]
    routes = m * top_k
    block = config["BLOCK_SIZE_M"]
    local_num_experts = w1.shape[0]
    domain = global_num_experts if expert_map is None else local_num_experts
    # At most block-1 padding entries per expert; one extra block per expert
    # gives a conservative upper bound without reading device route counts.
    capacity = routes + domain * block
    device = hidden_states.device
    ids = torch.empty(capacity, device=device, dtype=torch.int32)
    weights = torch.empty(capacity, device=device, dtype=torch.float32)
    experts = torch.empty(
        (capacity + block - 1) // block, device=device, dtype=torch.int32
    )
    positions = torch.empty(2 * domain, device=device, dtype=torch.int32)
    count = torch.empty(1, device=device, dtype=torch.int32)

    optional = not qwen4_ops or qwen4_optional_ops_enabled()
    sort_op = None
    if optional and qwen4_ops and os.getenv("VLLM_HCU_MOE_MAP_SORT", "1") != "0":
        sort_op = prebuilt(device, "moe_sorting", "moe_map_and_sort_fwd", "moe_map_sort",
                           "VLLM_HCU_MOE_MAP_SORT_LIB")
    fused_sort = None if not optional or sort_op or not topk_ids.is_cuda else _load_moe_map_sort()
    default_max_m = "192" if domain <= 128 else "128"
    max_fused_m = int(os.environ.get("VLLM_HCU_MOE_MAP_SORT_MAX_M", default_max_m))
    can_sort = m <= max_fused_m and global_num_experts <= 256 and domain <= 256 and topk_ids.is_cuda
    if can_sort and sort_op is not None:
        sort_op(topk_ids, topk_weights, expert_map, ids, weights, experts, positions,
                count, global_num_experts, domain, block)
    elif can_sort and fused_sort is not None:
        rc = fused_sort(
            topk_ids.data_ptr(),
            1 if topk_ids.dtype == torch.int64 else 0,
            topk_weights.data_ptr(),
            expert_map.data_ptr() if expert_map is not None else 0,
            ids.data_ptr(),
            weights.data_ptr(),
            experts.data_ptr(),
            positions.data_ptr(),
            count.data_ptr(),
            m,
            top_k,
            global_num_experts,
            domain,
            block,
            torch.cuda.current_stream(device).cuda_stream,
        )
        if rc != 0:
            raise RuntimeError(f"hcu_moe_map_and_sort_v1 launch failed with rc={rc}")
    else:
        sorting_routes, domain = _prepare_sorting_routes(
            topk_ids, expert_map, global_num_experts, local_num_experts
        )
        native.moe_sorting_fwd(
            sorting_routes,
            topk_weights,
            ids,
            weights,
            experts,
            positions,
            count,
            None,
            domain,
            block,
            None,
        )

    # `asm_fmoe_a8` mode=1 only consumes sorted local routes written by mode=0,
    # so `first` needs no zero-init; when `masked_moe_sum` is active, `second`
    # also needs no zero-init because remote/invalid routes are skipped.
    first = torch.empty((routes, w1.shape[1]), dtype=output_dtype, device=device)
    if prequant is not None:
        hidden_q, hidden_scale = prequant
    else:
        hidden_q, hidden_scale = per_token_quant_int8(hidden_states)
    out_type = int(output_dtype == torch.bfloat16)
    sol_id1 = _select_tuned_sol_id1(
        config["SOL_ID1"],
        config["SOL_ID2"],
        block,
        m,
        tuple(w1.shape),
        tuple(w2.shape),
    )
    native.asm_fmoe_a8(
        first,
        hidden_q,
        w1,
        w1,
        ids,
        topk_weights,
        experts,
        count,
        top_k,
        hidden_scale,
        w1_scale,
        None,
        0,
        sol_id1,
        out_type,
        0,
        0,
    )
    use_aq = optional and output_dtype == torch.bfloat16 and first.is_cuda and os.getenv("VLLM_HCU_DPEP_ACT_QUANT", "1") != "0"
    # AITER rounds differently from Core's two-step quantization. Only opt in
    # explicitly; keep the existing external library policy for old installs.
    quant_op = None
    if qwen4_ops and use_aq and os.getenv("VLLM_HCU_DPEP_ACT_QUANT") == "1":
        quant_op = prebuilt(device, "activation", "fused_silu_mul_per_token_quant_int8",
                            "moe_act_quant_int8", "VLLM_HCU_DPEP_ACT_QUANT_LIB")
    fused_aq = _load_dpep_act_quant() if use_aq and quant_op is None else None
    if quant_op is not None and routes > 0:
        bridge_q, bridge_scale = quant_op(first)
    elif fused_aq is not None and routes > 0:
        inter = w2.shape[2]
        bridge_q = torch.empty((routes, inter), dtype=torch.int8, device=device)
        bridge_scale = torch.empty((routes, 1), dtype=torch.float32, device=device)
        rc = fused_aq(
            first.data_ptr(),
            bridge_q.data_ptr(),
            bridge_scale.data_ptr(),
            routes,
            inter,
            torch.cuda.current_stream(device).cuda_stream,
        )
        if rc != 0:
            raise RuntimeError(f"dpep_act_quant launch failed with hipError_t={rc}")
    else:
        activated = torch.empty((routes, w2.shape[2]), dtype=output_dtype, device=device)
        torch.ops._C.silu_and_mul(activated, first)
        bridge_q, bridge_scale = per_token_quant_int8(activated)

    use_mask = optional and (w2.shape[1] & 7) == 0 and first.is_cuda and os.getenv("VLLM_HCU_MASKED_MOE_SUM", "1") != "0"
    sum_op = None
    if qwen4_ops and use_mask:
        sum_op = prebuilt(device, "moe_op", "masked_moe_sum", "masked_moe_sum",
                          "VLLM_HCU_MASKED_MOE_SUM_LIB")
    masked_sum = _load_masked_moe_sum(qwen4_ops) if use_mask and sum_op is None else None
    if masked_sum is not None or sum_op is not None:
        second = torch.empty((m, top_k, w2.shape[1]), dtype=output_dtype, device=device)
    else:
        second = torch.zeros((m, top_k, w2.shape[1]), dtype=output_dtype, device=device)
    native.asm_fmoe_a8(
        second,
        bridge_q,
        w2,
        w2,
        ids,
        topk_weights,
        experts,
        count,
        top_k,
        bridge_scale,
        w2_scale,
        None,
        1,
        config["SOL_ID2"],
        out_type,
        0,
        0,
    )
    result = output if reuse_output else torch.empty(
        (m, w2.shape[1]), dtype=output_dtype, device=device
    )
    ipc_sizes = getattr(hidden_states, "_hcu_ipc_sizes", None)
    if (
        (masked_sum is not None or sum_op is not None)
        and ipc_sizes is not None
        and reuse_output
        and output_dtype == torch.bfloat16
        and w2.shape[1] == 2048
        and top_k <= 32
        and len(ipc_sizes) == 2
        and ipc_sizes[0] + ipc_sizes[1] == m
        and os.environ.get("VLLM_HCU_FUSED_MOE_SUM_RS", "1") != "0"
    ):
        # Defer masked_moe_sum directly into 2-GPU HSW IPC ReduceScatter!
        result._hcu_deferred_moe_sum = (second, topk_ids, expert_map, global_num_experts)
        return result
    if sum_op is not None:
        sum_op(second, topk_ids, expert_map, result, global_num_experts)
    elif masked_sum is not None:
        rc = masked_sum(
            second.data_ptr(),
            topk_ids.data_ptr(),
            1 if topk_ids.dtype == torch.int64 else 0,
            expert_map.data_ptr() if expert_map is not None else 0,
            result.data_ptr(),
            m,
            top_k,
            w2.shape[1],
            global_num_experts,
            out_type,
            torch.cuda.current_stream(device).cuda_stream,
        )
        if rc != 0:
            raise RuntimeError(f"hcu_masked_moe_sum_v1 failed with rc={rc}")
    else:
        ops.moe_sum(second, result)
    return result
