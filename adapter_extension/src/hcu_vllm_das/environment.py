"""Environment policy for optional DAS optimizations."""

from __future__ import annotations

import os
from functools import partial


_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_MASTER_SWITCH = "VLLM_HCU_USE_CUSTOM_OPS"
_PLE_PREFETCH_SWITCH = "VLLM_HCU_PLE_PREFETCH_STREAM"
_MHC_TILELANG_SWITCH = "VLLM_HCU_USE_AITER_TILELANG_MHC"
WO_A_TOKEN_MAJOR_SWITCH = "HCU_VLLM_WO_A_TOKEN_MAJOR"
_RMS_NORM_SWITCH = "VLLM_HCU_USE_CUSTOM_RMS_NORM"
_RMS_NORM_COMPILE_FACTOR = "VLLM_HCU_DAS_RMS_NORM_ENABLED"
_GEMMA_RMS_NORM_SWITCH = "VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM"
_GEMMA_RMS_NORM_COMPILE_FACTOR = "VLLM_HCU_DAS_GEMMA_RMS_NORM_ENABLED"
_RMS_NORM_GATED_SWITCH = "VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED"
_RMS_NORM_GATED_COMPILE_FACTOR = "VLLM_HCU_DAS_RMS_NORM_GATED_ENABLED"
_CAUSAL_CONV1D_SWITCH = "VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D"
_CAUSAL_CONV1D_COMPILE_FACTOR = "VLLM_HCU_DAS_CAUSAL_CONV1D_ENABLED"
_GDN_PREFILL_BACKEND_SWITCH = "VLLM_HCU_GDN_PREFILL_BACKEND"
_GDN_PREFILL_BACKEND_COMPILE_FACTOR = "VLLM_HCU_DAS_GDN_PREFILL_BACKEND"
_GDN_DECODE_BACKEND_SWITCH = "VLLM_HCU_GDN_DECODE_BACKEND"
_GDN_DECODE_BACKEND_COMPILE_FACTOR = "VLLM_HCU_DAS_GDN_DECODE_BACKEND"
_GDN_MODEL_ROUTING_COMPILE_FACTOR = "VLLM_HCU_DAS_GDN_MODEL_ROUTING"
_GDN_BACKENDS = frozenset({"triton", "hcu-boltops", "hcu-aiter"})
_FP8_FUSIONS_COMPILE_FACTOR = "VLLM_HCU_DAS_FP8_FUSIONS_ENABLED"
_SHARED_OVERLAP_SWITCH = "HCU_DSV41_LL_SHARED_OVERLAP"
_PREFILL_GATHER_SWITCH = "VLLM_HCU_FLASH_PREFILL_GATHER"
_DSV41_PROFILE_WORKER_SWITCH = "VLLM_HCU_DSV41_PCP_PROFILE_WORKER"
DSV41_SLO_SWITCH = "VLLM_HCU_DSV41_SLO_SCHEDULING"
_TOP512 = "HCU_DSV41_PREFILL_TOP512"
_top512_auto: bool | None = None
_SPLIT_PD_SWITCH = "VLLM_HCU_FLASH_ATTN_SPLIT_PD"
_VISION_POS_EMBED_REUSE_SWITCH = "VLLM_HCU_VISION_POS_EMBED_REUSE"
_PREFILL_EP_IDLE_SWITCH = "VLLM_HCU_PREFILL_EP_IDLE"
_PREFILL_DELAYER_SWITCH = "VLLM_HCU_PREFILL_DELAYER"
_PREFILL_DELAYER_MAX_WAIT_MS = "VLLM_HCU_PREFILL_DELAYER_MAX_WAIT_MS"
_PREFILL_DELAYER_TRACE_DIR = "VLLM_HCU_PREFILL_DELAYER_TRACE_DIR"
_DEEPEP_NUM_SMS_ENV = "VLLM_HCU_DEEPEP_NUM_SMS"
_MAMBA_PREFILL_CHECKPOINT_SWITCH = "VLLM_HCU_MAMBA_PREFILL_CHECKPOINT"
_GDN_CHECKPOINT_BACKEND_ENVS = (
    "VLLM_HCU_GDN_CHECKPOINT_BACKEND",
    "VLLM_HCU_GDN_PREFILL_BACKEND",
    "VLLM_HCU_GDN_BACKEND",
)
_MOONCAKE_PCP_REQUEST_SENDER_SWITCH = "VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER"


def _flag(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(
        f"{name} must be a boolean value, got {raw!r}"
    )


def optional_custom_ops_allowed() -> bool:
    """Allow existing defaults unless the process explicitly requests rollback."""
    return _flag(_MASTER_SWITCH, default=True)


def ple_prefetch_enabled() -> bool:
    """Opt in to Qwen4Exp pinned-host lookahead, subject to master rollback."""
    return optional_custom_ops_allowed() and _flag(_PLE_PREFETCH_SWITCH, default=False)


def custom_ops_enabled() -> bool:
    """Require explicit master opt-in for historically gated operators."""

    return _flag(_MASTER_SWITCH, default=False)


def distill_qwen_nn_enabled() -> bool:
    """Retain the v0.28 NN switch for the admitted Distill profile."""
    master = optional_custom_ops_allowed()
    nn_enabled = _flag("VLLM_USE_NN", default=True)
    return master and nn_enabled


def _mhc_tilelang_enabled() -> bool:
    """Keep strict Core validation and cache keys aligned with Adapter policy."""
    from hcu_adapter.infra import hcu_env

    return optional_custom_ops_allowed() and hcu_env.enabled(_MHC_TILELANG_SWITCH)


def rms_norm_enabled() -> bool:
    """Return whether the migrated LightOp RMSNorm paths are enabled."""

    master_enabled = custom_ops_enabled()
    child_enabled = _flag(_RMS_NORM_SWITCH, default=False)
    return master_enabled and child_enabled


def gemma_rms_norm_enabled() -> bool:
    """Return whether the LightOp GemmaRMSNorm path is enabled.

    Enabled by default for the Gemma norm owner. Explicit master or child OFF
    values retain the official path without changing other operator defaults.
    """

    master_enabled = optional_custom_ops_allowed()
    child_enabled = _flag(_GEMMA_RMS_NORM_SWITCH, default=True)
    return master_enabled and child_enabled


def rms_norm_gated_enabled() -> bool:
    """Return whether the LightOp Qwen gated RMSNorm path is enabled.

    Enabled by default for Qwen3.5/3.6 GDN; explicit master or child OFF
    values retain Core's original dispatch.
    """
    master_enabled = optional_custom_ops_allowed()
    child_enabled = _flag(_RMS_NORM_GATED_SWITCH, default=True)
    return master_enabled and child_enabled


def causal_conv1d_enabled() -> bool:
    """Return whether the HCU causal conv1d prefill kernel is enabled.

    Like v0.28, enable this provider without environment setup. Explicit master
    or child OFF values retain the official implementation.
    """

    master_enabled = optional_custom_ops_allowed()
    child_enabled = _flag(_CAUSAL_CONV1D_SWITCH, default=True)
    return master_enabled and child_enabled


def gdn_master_enabled() -> bool:
    """Return whether the process-wide custom-ops master gate allows GDN routing."""
    return optional_custom_ops_allowed()


def gdn_prefill_backend() -> str:
    """Return the HCU GDN prefill backend under the master gate.

    Defaults to ``hcu-aiter`` (with runtime fallback to ``hcu-boltops`` then
    official ``triton``). Explicit master OFF rolls back to ``triton``.
    """
    if not optional_custom_ops_allowed():
        return "triton"
    raw = os.environ.get(_GDN_PREFILL_BACKEND_SWITCH)
    if raw is None:
        return "hcu-aiter"
    normalized = raw.strip().lower()
    if normalized in _GDN_BACKENDS:
        return normalized
    raise ValueError(
        f"{_GDN_PREFILL_BACKEND_SWITCH} must be one of "
        f"{sorted(_GDN_BACKENDS)}, got {raw!r}"
    )


def gdn_prefill_compile_identity() -> str:
    """Compile-cache identity reflecting resolved prefill GDN providers and sources."""
    from . import gdn_prefill

    return gdn_prefill.compile_identity()


def gdn_decode_backend() -> str:
    """Return the HCU GDN decode backend under the master gate.

    Defaults to ``hcu-aiter`` (with runtime fallback to ``hcu-boltops`` then
    official ``triton``). Explicit master OFF rolls back to ``triton``.
    """
    if not optional_custom_ops_allowed():
        return "triton"
    raw = os.environ.get(_GDN_DECODE_BACKEND_SWITCH)
    if raw is None:
        return "hcu-aiter"
    normalized = raw.strip().lower()
    if normalized in _GDN_BACKENDS:
        return normalized
    raise ValueError(
        f"{_GDN_DECODE_BACKEND_SWITCH} must be one of "
        f"{sorted(_GDN_BACKENDS)}, got {raw!r}"
    )


def gdn_decode_compile_identity() -> str:
    """Compile-cache identity reflecting resolved decode GDN providers and sources."""
    from . import gdn_decode

    return gdn_decode.compile_identity()


def gdn_model_routing_compile_identity() -> str:
    """Version model graphs and include frontend policy even if vendor leaves are missing."""
    return f"qwen-gdn-model-v5|core-fused-mtp={int(gdn_core_fused_mtp_allowed())}"


def gdn_core_fused_mtp_allowed() -> bool:
    """Retain Core fusion only for explicit Triton or effective master OFF."""
    return gdn_decode_backend() == "triton"


def fp8_fusions_enabled() -> bool:
    """Allow qualified FP8 fusions by default; honor every master OFF value.

    Unlike the opt-in migrated RMSNorm path, these fusions already default to
    enabled. The same effective policy must control binding and cache identity.
    """
    return optional_custom_ops_allowed()


def shared_expert_overlap_mode() -> str:
    """Default to auxiliary scheduling for eligible CT W4A8 LL shared experts."""
    if not fp8_fusions_enabled():
        return "off"
    mode = os.environ.get(_SHARED_OVERLAP_SWITCH, "aux").strip().lower()
    if mode not in ("off", "dispatch", "aux"):
        raise ValueError("HCU_DSV41_LL_SHARED_OVERLAP must be off, dispatch or aux")
    return mode


def dsv41_profile_worker_enabled() -> bool:
    """Use rank-local PCP memory profiling by default; allow explicit rollback.

    Without it Core profiles every rank with the full global batch of dummy
    tokens, so PCP8 reserves K/V memory for tokens one rank never sees.
    """
    return _flag(_DSV41_PROFILE_WORKER_SWITCH, default=True)


def vision_pos_embed_reuse_enabled() -> bool:
    """Opt in to reusing Qwen3-VL position embeddings within one call."""
    return optional_custom_ops_allowed() and _flag(
        _VISION_POS_EMBED_REUSE_SWITCH, default=False
    )


def prefill_gather_enabled() -> bool:
    """Explicit opt-in; restart the server to change attention policy."""
    return optional_custom_ops_allowed() and _flag(_PREFILL_GATHER_SWITCH, default=False)


def split_pd_enabled() -> bool:
    """Opt in to splitting D256 decode rows from mixed batches."""
    return optional_custom_ops_allowed() and _flag(_SPLIT_PD_SWITCH, default=False)


_PREFILL_FACTORS = {
    "VLLM_HCU_FLASH_PREFILL_GATHER_ENABLED": prefill_gather_enabled,
    "VLLM_HCU_FLASH_ATTN_SPLIT_PD_ENABLED": split_pd_enabled,
}


def validate_prefill_compile_factor(vllm_envs: object) -> None:
    registry = getattr(vllm_envs, "environment_variables", None)
    if not isinstance(registry, dict) or not callable(
        getattr(vllm_envs, "compile_factors", None)
    ):
        raise RuntimeError("vLLM environment compile-factor registry is unavailable")
    for name, factor in _PREFILL_FACTORS.items():
        existing = registry.get(name)
        if existing is not None and existing is not factor:
            raise RuntimeError(f"HCU Flash compile factor {name} already has another owner")


def register_prefill_compile_factor(vllm_envs: object) -> None:
    """Publish policy through official normal/AOT factors before model loading."""
    validate_prefill_compile_factor(vllm_envs)
    vllm_envs.environment_variables.update(_PREFILL_FACTORS)


def owns_prefill_compile_factor(vllm_envs: object) -> bool:
    registry = getattr(vllm_envs, "environment_variables", None)
    return isinstance(registry, dict) and all(
        registry.get(name) is factor for name, factor in _PREFILL_FACTORS.items()
    )


def _scheduler_only_factor() -> None:
    """Keep scheduling policy out of graph identity.

    Ray uses the registered names to copy explicit values from os.environ.
    IndependentScheduler reads those values directly and applies its preset.
    """
    return None


def configure_prefill_top512(device, producer: bool) -> None:
    """Supply Adapter's process-wide default only on pure producer workers."""
    global _top512_auto
    if device.type != "cuda" or _top512_auto is False:
        return
    if _top512_auto is None and _TOP512 in os.environ:
        return  # An explicit driver setting always wins.
    if not producer or not optional_custom_ops_allowed():
        # A mixed worker cannot opt in one reader without affecting the rest.
        if _top512_auto and os.getenv(_TOP512) == "1":
            del os.environ[_TOP512]
        _top512_auto = False
    elif _top512_auto is None:
        os.environ[_TOP512] = "1"
        _top512_auto = True


def _prefill_kernel_factor(name: str) -> str:
    if not optional_custom_ops_allowed():
        return "0"
    value = os.getenv(name)
    if value is None or (name == _TOP512 and _top512_auto and value == "1"):
        # FP4 auto-selection depends on the model/role. At AOT lookup time
        # Core may not yet have installed the model's configuration.
        return "1" if name == "AX_TRA160_EXACT_ROPE" else "auto"
    return "1" if value == "1" else "0"


# Use stable getter identities for repeated registration. Only the kernel
# switches below can change the compiled prefill graph.
_DSV41_PREFILL_OVERRIDES = {
    DSV41_SLO_SWITCH: _scheduler_only_factor,
    "AX_TRA155_SPF": _scheduler_only_factor,
    "AX_PREFIX_MODE": _scheduler_only_factor,
    "AX_TRA158_WAIT_S": _scheduler_only_factor,
    "AX_SPF_MEDIUM_SLOT": _scheduler_only_factor,
    "AX_SPF_SLACK": _scheduler_only_factor,
    "AX_SPF_FAIR": _scheduler_only_factor,
    "AX_SPF_COHORT": _scheduler_only_factor,
    "AX_SPF_SLO": _scheduler_only_factor,
    "AX_SPF_BALANCE": _scheduler_only_factor,
    "AX_SPF_HEADROOM": _scheduler_only_factor,
    "AX_SPF_MEDIUM_DEADLINE": _scheduler_only_factor,
    **{
        name: partial(_prefill_kernel_factor, name)
        for name in (
            "AX_TRA160_EXACT_ROPE",
            "HCU_DSV41_PREFILL_SLOTS",
            "HCU_DSV41_PREFILL_ROPE",
            _TOP512,
        )
    },
}


def register_compile_factors(vllm_envs: object) -> None:
    """Include effective RMS and FP8 policy in normal and AOT cache keys.

    vLLM 0.33 hashes the getters in its environment registry for both caches.
    Derived getters keep equivalent switch spellings/combinations identical;
    raw environment strings would unnecessarily split those cache entries.
    This registration must happen before model construction or AOT loading.
    """
    registry = getattr(vllm_envs, "environment_variables", None)
    if not isinstance(registry, dict) or not callable(
        getattr(vllm_envs, "compile_factors", None)
    ):
        raise RuntimeError("vLLM environment compile-factor registry is unavailable")
    factors = {
        _RMS_NORM_COMPILE_FACTOR: rms_norm_enabled,
        _GEMMA_RMS_NORM_COMPILE_FACTOR: gemma_rms_norm_enabled,
        _RMS_NORM_GATED_COMPILE_FACTOR: rms_norm_gated_enabled,
        _CAUSAL_CONV1D_COMPILE_FACTOR: causal_conv1d_enabled,
        _GDN_PREFILL_BACKEND_COMPILE_FACTOR: gdn_prefill_compile_identity,
        _GDN_DECODE_BACKEND_COMPILE_FACTOR: gdn_decode_compile_identity,
        _GDN_MODEL_ROUTING_COMPILE_FACTOR: gdn_model_routing_compile_identity,
        _FP8_FUSIONS_COMPILE_FACTOR: fp8_fusions_enabled,
        # Core validates public names and Ray forwards registered variables.
        # Use the same effective getters as the compile factors so a disabled
        # master masks child settings in the cache key as well as dispatch.
        _MASTER_SWITCH: optional_custom_ops_allowed,
        _PLE_PREFETCH_SWITCH: ple_prefetch_enabled,
        _MHC_TILELANG_SWITCH: _mhc_tilelang_enabled,
        _RMS_NORM_SWITCH: rms_norm_enabled,
        _GEMMA_RMS_NORM_SWITCH: gemma_rms_norm_enabled,
        _RMS_NORM_GATED_SWITCH: rms_norm_gated_enabled,
        _CAUSAL_CONV1D_SWITCH: causal_conv1d_enabled,
        _GDN_PREFILL_BACKEND_SWITCH: gdn_prefill_backend,
        _GDN_DECODE_BACKEND_SWITCH: gdn_decode_backend,
        _SHARED_OVERLAP_SWITCH: shared_expert_overlap_mode,
        "VLLM_HCU_DAS_SHARED_EXPERT_OVERLAP_MODE": shared_expert_overlap_mode,
        **_DSV41_PREFILL_OVERRIDES,
    }
    # Validate every owner before publishing anything, including on re-entry.
    for name, getter in factors.items():
        existing = registry.get(name)
        if existing is not None and existing is not getter:
            raise RuntimeError(f"HCU compile factor {name} already has another owner")
    registry.update(factors)


def mooncake_pcp_request_sender_enabled() -> bool:
    """Route each Mooncake transfer ID to one PCP replica when opted in."""
    return _flag(_MOONCAKE_PCP_REQUEST_SENDER_SWITCH, default=False)


def mooncake_layerwise_interval(extra: dict) -> int:
    """An explicit connector setting takes precedence over the P environment."""
    mode = extra.get("transfer_mode")
    if mode is None:
        enabled = _flag("VLLM_HCU_MOONCAKE_LAYERWISE", default=False)
        mode = "layerwise" if enabled else "request"
    if mode == "request":
        return 0
    if mode != "layerwise":
        raise ValueError("Mooncake transfer_mode must be request or layerwise")
    if "layerwise_transfer_interval" in extra:
        interval = extra["layerwise_transfer_interval"]
    else:
        interval = int(os.environ.get("VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS", "8"))
    if type(interval) is not int or interval < 1:
        raise ValueError("layerwise_transfer_interval must be a positive integer")
    return interval


__all__ = ["custom_ops_enabled", "optional_custom_ops_allowed", "dsv41_profile_worker_enabled",
           "mooncake_pcp_request_sender_enabled", "mooncake_layerwise_interval",
           "rms_norm_enabled", "gemma_rms_norm_enabled", "rms_norm_gated_enabled",
           "causal_conv1d_enabled", "gdn_master_enabled",
           "gdn_prefill_backend", "gdn_prefill_compile_identity",
           "gdn_decode_backend", "gdn_decode_compile_identity",
           "fp8_fusions_enabled",
           "register_compile_factors"]


def prefill_ep_idle_enabled() -> bool:
    """Opt-in online P-only Qwen4Exp TP1 AgRs EP idle attention skip.

    Follows v0.28.1 semantics: disabled by default, enabled when
    VLLM_HCU_PREFILL_EP_IDLE is true unless VLLM_HCU_USE_CUSTOM_OPS is
    explicitly set to false.
    """
    return optional_custom_ops_allowed() and _flag(
        _PREFILL_EP_IDLE_SWITCH, default=False
    )


def prefill_delayer_enabled() -> bool:
    """Opt-in bounded DP prefill readiness agreement.

    Follows v0.28.1 semantics: disabled by default, enabled when
    VLLM_HCU_PREFILL_DELAYER is true unless VLLM_HCU_USE_CUSTOM_OPS is
    explicitly set to false.
    """
    return optional_custom_ops_allowed() and _flag(
        _PREFILL_DELAYER_SWITCH, default=False
    )


def prefill_delayer_max_wait_ms() -> float:
    """Maximum wait budget in milliseconds for DP prefill readiness agreement."""
    raw = os.environ.get(_PREFILL_DELAYER_MAX_WAIT_MS, "500")
    return float(raw)


def prefill_delayer_trace_dir() -> str | None:
    """Optional per-rank JSONL trace directory for prefill delayer decisions."""
    return os.environ.get(_PREFILL_DELAYER_TRACE_DIR)


def deepep_num_sms() -> int | None:
    """Optional SM budget override for DeepEP high-throughput kernels.

    Returns None when unset/blank or when VLLM_HCU_USE_CUSTOM_OPS=0.
    DeepEP asserts even SM counts and multiples of 3 on internode HT paths, so
    explicit values must be positive multiples of 6.
    """
    if not optional_custom_ops_allowed():
        return None
    raw = os.environ.get(_DEEPEP_NUM_SMS_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"{_DEEPEP_NUM_SMS_ENV} must be a positive integer multiple of 6, got {raw!r}"
        ) from exc
    if value <= 0 or value % 6 != 0:
        raise ValueError(
            f"{_DEEPEP_NUM_SMS_ENV} must be a positive even multiple of 3 "
            f"(divisible by 6), got {value}"
        )
    return value


def mamba_prefill_checkpoint_enabled() -> bool:
    """Opt-in internal GDN/PLE prefill checkpoint export on vLLM 0.33.

    Disabled by default; honors VLLM_HCU_USE_CUSTOM_OPS=0 as a master kill switch.
    """
    return optional_custom_ops_allowed() and _flag(
        _MAMBA_PREFILL_CHECKPOINT_SWITCH, default=False
    )


def mamba_prefill_checkpoint_backend() -> str:
    """Resolve GDN prefill checkpoint recurrence backend: 'auto', 'aiter', or 'triton'."""
    for name in _GDN_CHECKPOINT_BACKEND_ENVS:
        raw = os.environ.get(name)
        if raw is not None and raw.strip():
            break
    else:
        return "auto"
    normalized = raw.strip().lower()
    if normalized == "auto":
        return "auto"
    if normalized in ("aiter", "hcu-aiter"):
        return "aiter"
    if normalized == "hcu-boltops" and name != "VLLM_HCU_GDN_CHECKPOINT_BACKEND":
        return "triton"
    if normalized == "triton":
        return "triton"
    raise ValueError(
        f"{name} must be one of 'auto', 'aiter', 'hcu-aiter', "
        f"or 'triton', got {raw!r}"
    )


def dsv41_megamoe_forward_pool_enabled() -> bool:
    return _flag("VLLM_HCU_DSV41_MEGAMOE_FORWARD_POOL", default=False)


def compressor_prefill_enabled() -> bool:
    """Opt in to a different reduction order only on qualified prefill workers."""
    return _flag("VLLM_HCU_DSV41_COMPRESSOR_PREFILL", default=False)
