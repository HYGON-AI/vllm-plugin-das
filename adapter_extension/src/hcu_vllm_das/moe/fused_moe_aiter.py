"""Channel/token INT8 MoE dispatch through the public HCU AITER API."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import logging
from threading import Lock
from typing import Callable
from types import SimpleNamespace

import torch


LOG = logging.getLogger(__name__)
VLLM_LOGGER_NAME = f"vllm.{__name__}"
TP1_ASM_PROFILE = (128, 1536, 2048, 2048, 8)


@dataclass(frozen=True)
class _AiterApi:
    quant_type_w8a8: object
    get_config: Callable[..., tuple[bool, object]]
    aiter_moe: Callable[..., object]


_evidence_lock = Lock()
_reported_evidence: set[tuple[object, ...]] = set()


def _runtime_logger() -> logging.Logger:
    """Use vLLM's configured logger once the product module is active."""

    try:
        init_logger = import_module("vllm.logger").init_logger
    except (ImportError, AttributeError):
        return LOG
    # vLLM configures a non-propagating handler on the ``vllm`` namespace.
    # Keep the Plugin module identity as a child so INFO evidence reaches it.
    return init_logger(VLLM_LOGGER_NAME)


def _load_aiter_api() -> _AiterApi:
    module = import_module("aiter.moe")

    def execute(*, require_asm=False, **arguments):
        output = arguments.pop("output", None)
        fallback_impl = arguments.pop("fallback_impl", None)
        solution = arguments["moe_config"].solution_type
        if solution != "asm":
            if solution == "ck":
                arguments["expert_map"] = _aiter_expert_mask(arguments["expert_map"])
            return module.aiter_moe(**arguments)
        from .int8_asm import execute as execute_asm, unsupported_reason

        native = import_module("aiter")
        # ASM sorts actual local IDs; retain the canonical map until that
        # device-side conversion. Only CK consumes a binary ownership mask.
        native_arguments = dict(arguments)
        reason = unsupported_reason(native_arguments, native)
        hidden, w1, w2, topk = (
            arguments[name] for name in ("hidden_states", "w1", "w2", "topk_ids")
        )
        problem = (
            hidden.shape[0],
            w1.shape[0],
            w1.shape[1],
            w2.shape[1],
            hidden.shape[1],
            topk.shape[1],
        )
        if reason is None:
            event = "selected-vendor-required" if require_asm else "selected"
            _record_once(logging.INFO, event, problem, solution, arguments["moe_config"])
            return execute_asm(
                native=native, **native_arguments,
                **({"output": output} if output is not None else {}),
            )
        if require_asm:
            raise RuntimeError(f"Required AITER asm cannot execute {problem}: {reason}")
        _record_once(
            logging.WARNING,
            f"fallback:{reason}",
            problem,
            "asm",
            arguments["moe_config"],
        )
        # Fall back before any native launch, preserving the canonical map.
        canonical_map = arguments["expert_map"]
        return _triton_fallback(
            hidden_states=hidden,
            w1=w1,
            w2=w2,
            topk_weights=arguments["topk_weights"],
            topk_ids=topk,
            activation=arguments["activation"],
            global_num_experts=arguments["global_num_experts"],
            expert_map=canonical_map,
            quant_config=SimpleNamespace(
                **{
                    name: arguments[name]
                    for name in (
                        "w1_scale",
                        "w2_scale",
                        "w1_zp",
                        "w2_zp",
                        "a1_scale",
                        "a2_scale",
                    )
                }
            ),
            implementation=fallback_impl,
        )

    return _AiterApi(
        quant_type_w8a8=module.MoeQuantType.W8A8,
        get_config=module.get_aiter_moe_config,
        aiter_moe=execute,
    )


def _load_triton_fallback() -> Callable[..., object]:
    module = import_module("vllm.model_executor.layers.fused_moe.fused_moe")
    return module.fused_experts_impl


def _activation_name(activation: object) -> str:
    value = getattr(activation, "value", activation)
    if not isinstance(value, str) or not value:
        raise ValueError("AITER INT8 MoE requires a named activation")
    return value.lower()


def _requires_shuffle(plan):
    return bool(getattr(plan, "need_shuffle", False) or getattr(plan, "need_shuffle_scale", False))


def _supports_expert_map(plan):
    solution = getattr(plan, "solution_type", None)
    return solution in ("asm", "ck", "triton") or (
        solution == "moe_c" and _moe_c_supports_expert_map(plan)
    )


def _moe_c_supports_expert_map(selected):
    """Preserve 028 canonical-map admission for MOE_C sorting modes."""
    values = getattr(selected, "config", None)
    if not isinstance(values, dict):
        return False
    try:
        mode = int(values.get("MODE"))
    except (TypeError, ValueError):
        mode = None
    if mode is not None and 10_000_000 <= mode < 30_000_000:
        return (mode // 1_000_000) % 10 == 1
    return str(values.get("SORTING_METHOD", "")).lower() == "moe_align"


def _aiter_expert_mask(expert_map: object) -> object:
    if expert_map is None:
        return None
    mask = (expert_map >= 0).to(dtype=expert_map.dtype)
    return torch.cat((mask, expert_map.new_zeros((1,))))


def _shape(tensor: object, rank: int, label: str) -> tuple[int, ...]:
    shape = getattr(tensor, "shape", None)
    if not isinstance(shape, tuple):
        try:
            shape = tuple(shape)
        except TypeError as error:
            raise ValueError(f"{label} has no tensor shape") from error
    if len(shape) != rank or not all(
        isinstance(value, int) and value > 0 for value in shape
    ):
        raise ValueError(f"{label} must have a positive rank-{rank} shape")
    return shape


def _record_once(
    level: int,
    event: str,
    problem: tuple[int, ...],
    solution: object,
    config: object,
) -> None:
    config_values = getattr(config, "config", None)
    stable_config = (
        tuple(sorted(config_values.items()))
        if isinstance(config_values, dict)
        else repr(config_values)
    )
    key = (event, *problem, str(solution), stable_config)
    with _evidence_lock:
        if key in _reported_evidence:
            return
        _reported_evidence.add(key)
    _runtime_logger().log(
        level,
        "HCU AITER INT8 MoE %s: M=%d E=%d N1=%d N2=%d K=%d top_k=%d "
        "solution=%s config=%s",
        event,
        *problem,
        solution,
        config_values,
    )


def _triton_fallback(
    *,
    hidden_states: object,
    w1: object,
    w2: object,
    topk_weights: object,
    topk_ids: object,
    activation: str,
    global_num_experts: int,
    expert_map: object,
    quant_config: object,
    implementation: Callable[..., object] | None = None,
) -> object:
    fallback = _load_triton_fallback() if implementation is None else implementation
    return fallback(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=activation,
        apply_router_weight_on_input=False,
        use_fp8_w8a8=False,
        use_int8_w8a8=True,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=True,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        w1_scale=getattr(quant_config, "w1_scale", None),
        w2_scale=getattr(quant_config, "w2_scale", None),
        w1_zp=getattr(quant_config, "w1_zp", None),
        w2_zp=getattr(quant_config, "w2_zp", None),
        a1_scale=getattr(quant_config, "a1_scale", None),
        a2_scale=getattr(quant_config, "a2_scale", None),
        block_shape=None,
    )


def _qualified_tp1_device(device: object) -> bool:
    if not isinstance(device, torch.device) or device.type != "cuda" or device.index is None:
        return False
    from hcu_adapter.bridges.vllm import detect_hcu

    # Torch is already active; avoid a PCI sysfs scan on every expert call.
    detection = detect_hcu(torch)
    if not detection.detected or detection.architecture != "gfx936":
        return False
    # Adapter reads visible ordinal zero. TP1 alone does not guarantee that
    # the actual tensor uses that ordinal, especially on mixed HCU hosts.
    if device.index == 0:
        return True
    try:
        properties = torch.cuda.get_device_properties(device)
    except Exception:
        return False  # Device identity unavailable; keep the official path.
    return str(getattr(properties, "gcnArchName", "")).strip().split(":", 1)[0] == "gfx936"


def apply_aiter_int8_moe(
    *,
    hidden_states: object,
    w1: object,
    w2: object,
    topk_weights: object,
    topk_ids: object,
    moe_config: object,
    quant_config: object,
    activation: object,
    expert_map: object,
    output_dtype: object,
    asm_only: bool = False,
    required_vendor_solution: str | None = None,
    tp_layout=None,
    activation_config=None,
    allow_ep_global_profile: bool = False,
    output: object | None = None,
    fallback_impl: Callable[..., object] | None = None,
) -> object:
    """Execute native-layout AITER W8A8 or the prepared whole-call fallback."""

    if not bool(getattr(quant_config, "use_int8_w8a8", False)):
        raise ValueError("AITER INT8 MoE requires an INT8 W8A8 quant config")
    if any(getattr(quant_config, name, None) is not None for name in ("w1_bias", "w2_bias")):
        raise ValueError("HCU AITER INT8 MoE does not support expert bias")
    activation_name = _activation_name(activation)
    if activation_name not in ("silu", "gelu"):
        raise ValueError(f"HCU AITER INT8 MoE does not support {activation_name} activation")

    m, k = _shape(hidden_states, 2, "hidden_states")
    e, n1, weight_k = _shape(w1, 3, "w1")
    e2, n2, intermediate = _shape(w2, 3, "w2")
    topk_m, top_k = _shape(topk_ids, 2, "topk_ids")
    if weight_k != k or e2 != e or intermediate * 2 != n1 or topk_m != m:
        raise ValueError("AITER INT8 MoE received inconsistent tensor shapes")
    if _shape(topk_weights, 2, "topk_weights") != (m, top_k):
        raise ValueError("AITER INT8 MoE top-k weights and IDs must match")

    global_num_experts = int(getattr(moe_config, "num_experts", e))
    clamp_limit = (activation_config.clamp_limit if activation_config is not None
                   else getattr(moe_config, "swiglu_limit", None))
    clamped = clamp_limit is not None
    if clamped:
        from .int8_experts import config_rejection

        reason = config_rejection(moe_config, clamp_limit=clamp_limit)
        if reason:
            raise ValueError(f"AITER INT8 clamp: {reason}")
        if (e != moe_config.num_local_experts or intermediate != moe_config.intermediate_size_per_partition
                or k != moe_config.hidden_dim or n2 != k or top_k != moe_config.experts_per_token
                or (expert_map is not None) != moe_config.moe_parallel_config.use_ep
                or activation_name != "silu" or hidden_states.dtype != torch.bfloat16
                or output_dtype != torch.bfloat16):
            raise ValueError("AITER INT8 clamp received an incompatible local shard")
    problem = (m, e, n1, n2, k, top_k)
    if asm_only and required_vendor_solution is not None:
        raise ValueError("AITER ASM and an explicit vendor solution are mutually exclusive")
    solution_request = "asm" if asm_only else required_vendor_solution
    if clamped:
        if solution_request not in (None, "triton"):
            raise ValueError("INT8 clamp requires a public AITER Triton plan")
        solution_request = "triton"
    api = _load_aiter_api()
    if tp_layout is not None:
        if (solution_request or expert_map is not None or tp_layout.solution is not None
                or problem[1:] != tp_layout.geometry or hidden_states.dtype != tp_layout.dtype):
            raise ValueError("AITER W8A8 raw TP plan does not match the live problem")
        found, selected = tp_layout.raw(m)
    else:
        found, selected = api.get_config(
            *problem, 0, getattr(hidden_states, "dtype", None), api.quant_type_w8a8,
            activation=activation_name, use_shuffle=0,
            **({"spec_sol_type": solution_request} if solution_request else {}),
        )
    # Actual local lookup remains authoritative. Reuse a global routing
    # profile only for the exact installed-stage qualification, never label it
    # a locally tuned config. Other token counts keep whole-call Core fallback.
    # SOL_ID1, SOL_ID2 and sorting block are one qualified plan. Larger M
    # changes both stages and the block; a matching first stage is insufficient.
    qualified_profiles = {
        1: (10010, 20000, 16),
        2: (10013, 20000, 16),
        3: (10013, 20000, 16),
        4: (10013, 20000, 16),
        8: (10013, 20000, 16),
        16: (10013, 20000, 16),
        17: (10009, 20000, 16),
        32: (10011, 20000, 16),
        64: (10008, 20000, 16),
        128: (10011, 20000, 16),
        256: (10011, 20000, 16),
        512: (11005, 21000, 32),
        1024: (12001, 22000, 64),
    }
    if (not found and allow_ep_global_profile and not clamped and required_vendor_solution is None
            and expert_map is not None and global_num_experts == 256
            and problem[1:] in ((128, 1024, 2048, 2048, 8), (64, 1024, 2048, 2048, 8))
            and getattr(hidden_states, "dtype", None) == torch.bfloat16
            and output_dtype == torch.bfloat16 and activation_name == "silu"
            and m in qualified_profiles):
        profile_found, profile = api.get_config(
            m, global_num_experts, n1, n2, k, top_k, 0,
            getattr(hidden_states, "dtype", None), api.quant_type_w8a8,
            activation=activation_name, use_shuffle=0, spec_sol_type="asm",
        )
        values = getattr(profile, "config", None)
        if (profile_found and getattr(profile, "solution_type", None) == "asm"
                and not getattr(profile, "need_shuffle", False)
                and not getattr(profile, "need_shuffle_scale", False)
                and isinstance(values, dict) and values.get("PADDED_K") is None
                and not values.get("USE_SHUFFLE", 0)
                and tuple(values.get(name) for name in (
                    "SOL_ID1", "SOL_ID2", "BLOCK_SIZE_M",
                )) == qualified_profiles[m]):
            found, selected = True, profile
            _record_once(logging.INFO, "selected-ep-global-profile:E256-after-local-miss",
                         problem, "asm", selected)
    # E128/N768 has no local vendor profile in the qualified build. These
    # exact donor stage/block plans passed independent TP1 BF16/FP16 numeric
    # and changed-input Graph checks on this raw geometry. Keep other shapes,
    # token counts and parallel modes on the original whole-call fallback.
    parallel = getattr(moe_config, "moe_parallel_config", None)
    if (not found and asm_only and expert_map is None
            and global_num_experts == 128
            and problem[1:] == TP1_ASM_PROFILE
            and getattr(hidden_states, "dtype", None) in (torch.bfloat16, torch.float16)
            and output_dtype == hidden_states.dtype
            and getattr(quant_config, "per_act_token_quant", False)
            and all(getattr(quant_config, name, None) is None
                    for name in ("w1_zp", "w2_zp", "a1_scale", "a2_scale"))
            and activation_name == "silu" and m in qualified_profiles
            and all(getattr(parallel, name, None) == 1
                    for name in ("tp_size", "ep_size", "dp_size", "pcp_size"))
            and getattr(parallel, "ep_rank", None) == 0
            and all(getattr(parallel, name, None) is False for name in (
                "use_ep", "is_sequence_parallel", "enable_eplb", "use_passthrough_all2all",
            )) and _qualified_tp1_device(getattr(hidden_states, "device", None))):
        profile_found, profile = api.get_config(
            m, 256, 1024, 2048, 2048, 8, 0, hidden_states.dtype,
            api.quant_type_w8a8, activation="silu", use_shuffle=0, spec_sol_type="asm",
        )
        values = getattr(profile, "config", None)
        if (profile_found and getattr(profile, "solution_type", None) == "asm"
                and not getattr(profile, "need_shuffle", False)
                and not getattr(profile, "need_shuffle_scale", False)
                and isinstance(values, dict) and values.get("PADDED_K") is None
                and not values.get("USE_SHUFFLE", 0)
                and tuple(values.get(name) for name in (
                    "SOL_ID1", "SOL_ID2", "BLOCK_SIZE_M",
                )) == qualified_profiles[m]):
            found, selected = True, profile
            _record_once(logging.INFO, "selected-tp1-qualified:E256-N512-after-local-miss",
                         problem, "asm", selected)
    solution = getattr(selected, "solution_type", None)
    unsupported_layout = _requires_shuffle(selected)
    unsupported_expert_map = expert_map is not None and not _supports_expert_map(selected)
    # The automatic plan may require shuffled weights, but Core owns raw EP
    # shards. Query a map-aware raw plan before falling back, never after launch.
    if (found and expert_map is not None and solution_request is None
            and solution == "moe_c" and (unsupported_layout or unsupported_expert_map)):
        raw_found, raw = api.get_config(
            *problem, 0, hidden_states.dtype, api.quant_type_w8a8,
            activation=activation_name, use_shuffle=0, spec_sol_type="triton",
        )
        if (raw_found and getattr(raw, "solution_type", None) == "triton"
                and not _requires_shuffle(raw)
                and getattr(raw, "quant_type", None) == api.quant_type_w8a8
                and getattr(raw, "dtype", None) in (None, hidden_states.dtype)
                and getattr(raw, "config", None)):
            selected, solution = raw, raw.solution_type
            unsupported_layout = unsupported_expert_map = False
    # Retain the merged Hy3 safety guard independently of MiMo MOE_C admission.
    hy3_ep8 = (getattr(parallel, "use_ep", False)
               and getattr(parallel, "ep_size", 1) == 8
               and global_num_experts == 192
               and problem[1:] == (24, 3072, 4096, 4096, 8))
    unsupported_provider = (asm_only and solution != "asm") or hy3_ep8
    if required_vendor_solution is not None and (
        not found or unsupported_layout or unsupported_expert_map
        or unsupported_provider or solution != required_vendor_solution
        or not isinstance(getattr(selected, "config", None), dict)
        or not selected.config
        or getattr(selected, "quant_type", None) != api.quant_type_w8a8
        or getattr(selected, "dtype", None) not in (None, hidden_states.dtype)
    ):
        raise RuntimeError(
            f"AITER {required_vendor_solution} has no compatible raw W8A8 config for {problem}"
        )
    if not found or unsupported_layout or unsupported_expert_map or unsupported_provider:
        if clamped:
            raise ValueError("INT8 clamp has no admissible public AITER Triton plan")
        reason = (
            "config-miss"
            if not found
            else "unsupported-layout"
            if unsupported_layout
            else "unsupported-provider"
            if unsupported_provider
            else "unsupported-expert-map"
        )
        _record_once(logging.WARNING, f"fallback:{reason}", problem, solution, selected)
        return _triton_fallback(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation_name,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            quant_config=quant_config,
            implementation=fallback_impl,
        )

    # ASM has a second admission check against the actual native stage API.
    if clamped:
        if solution != "triton":
            raise ValueError("INT8 clamp requires a public AITER Triton plan")
        _record_once(logging.INFO, f"selected:channel-clamp{clamp_limit:g}", problem, solution, selected)
    elif solution != "asm":
        event = "selected-vendor-required" if required_vendor_solution else "selected"
        _record_once(logging.INFO, event, problem, solution, selected)
    return api.aiter_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        moe_config=selected,
        inplace=False,
        activation=activation_name,
        w1_scale=getattr(quant_config, "w1_scale", None),
        w2_scale=getattr(quant_config, "w2_scale", None),
        w1_zp=getattr(quant_config, "w1_zp", None),
        w2_zp=getattr(quant_config, "w2_zp", None),
        a1_scale=getattr(quant_config, "a1_scale", None),
        a2_scale=getattr(quant_config, "a2_scale", None),
        block_shape=None,
        global_num_experts=global_num_experts,
        # Keep canonical routing until the final solution-specific boundary.
        expert_map=expert_map,
        routed_scaling_factor=1.0,
        use_weight_shuffle=False,
        output_dtype=output_dtype,
        **({"require_asm": True} if required_vendor_solution == "asm" else {}),
        **({"gemm1_limit": clamp_limit} if clamped else {}),
        **({"output": output} if output is not None else {}),
        **({"fallback_impl": fallback_impl} if fallback_impl is not None else {}),
    )


__all__ = ["apply_aiter_int8_moe"]
