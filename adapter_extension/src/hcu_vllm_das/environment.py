"""Environment policy for optional DAS optimizations."""

from __future__ import annotations

import os


PLE_TARGET_MODULE = "vllm.models.qwen4_exp.amd.ple_layer"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_MASTER_SWITCH = "VLLM_HCU_USE_CUSTOM_OPS"
WO_A_TOKEN_MAJOR_SWITCH = "HCU_VLLM_WO_A_TOKEN_MAJOR"
_RMS_NORM_SWITCH = "VLLM_HCU_USE_CUSTOM_RMS_NORM"
_RMS_NORM_COMPILE_FACTOR = "VLLM_HCU_DAS_RMS_NORM_ENABLED"
_FP8_FUSIONS_COMPILE_FACTOR = "VLLM_HCU_DAS_FP8_FUSIONS_ENABLED"
_PREFILL_GATHER_SWITCH = "VLLM_HCU_FLASH_PREFILL_GATHER"
_DSV41_PROFILE_WORKER_SWITCH = "VLLM_HCU_DSV41_PCP_PROFILE_WORKER"
_PREFILL_GATHER_FACTOR = "VLLM_HCU_FLASH_PREFILL_GATHER_ENABLED"
_PREFILL_EP_IDLE_SWITCH = "VLLM_HCU_PREFILL_EP_IDLE"
_PREFILL_DELAYER_SWITCH = "VLLM_HCU_PREFILL_DELAYER"
_PREFILL_DELAYER_MAX_WAIT_MS = "VLLM_HCU_PREFILL_DELAYER_MAX_WAIT_MS"
_PREFILL_DELAYER_TRACE_DIR = "VLLM_HCU_PREFILL_DELAYER_TRACE_DIR"
_DEEPEP_NUM_SMS_ENV = "VLLM_HCU_DEEPEP_NUM_SMS"
_MAMBA_PREFILL_CHECKPOINT_SWITCH = "VLLM_HCU_MAMBA_PREFILL_CHECKPOINT"
_GDN_CHECKPOINT_BACKEND_ENV = "VLLM_HCU_GDN_CHECKPOINT_BACKEND"
_GDN_PREFILL_BACKEND_FALLBACK_ENVS = (
    "VLLM_HCU_GDN_PREFILL_BACKEND",
    "VLLM_HCU_GDN_BACKEND",
)
_QWEN4_PCP_GDN_PREFIX_SCAN_SWITCH = "VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN"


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


def custom_ops_enabled() -> bool:
    """Return the process-wide rollback state for DAS custom operators."""

    return _flag(_MASTER_SWITCH, default=False)


def qwen4_optional_ops_enabled() -> bool:
    """Respect the master veto without changing mandatory FP8 or MoE backends."""
    return _flag(_MASTER_SWITCH, default=True)


def gdn_conv1d_prefill_enabled() -> bool:
    """Opt in to AITER mixed-output convolution for Qwen GDN prefill."""
    return (
        qwen4_optional_ops_enabled()
        and _flag("VLLM_HCU_GDN_CONV1D_PREFILL", default=False)
        and _flag("VLLM_HCU_QWEN4_AITER_OPS", default=True)
    )


def gdn_ck_prefill_enabled() -> bool:
    """Allow the ``hcu-ck`` GDN prefill kernel; set ``VLLM_HCU_GDN_CK_PREFILL=0`` to veto it."""

    return _flag(_MASTER_SWITCH, default=True) and _flag(
        "VLLM_HCU_GDN_CK_PREFILL", default=True
    )


def rms_norm_enabled() -> bool:
    """Return whether the migrated LightOp RMSNorm paths are enabled."""

    master_enabled = custom_ops_enabled()
    child_enabled = _flag(_RMS_NORM_SWITCH, default=False)
    return master_enabled and child_enabled


def fp8_fusions_enabled() -> bool:
    """Allow qualified FP8 fusions by default; honor every master OFF value.

    Unlike the opt-in migrated RMSNorm path, these fusions already default to
    enabled. The same effective policy must control binding and cache identity.
    """
    return _flag(_MASTER_SWITCH, default=True)


def dsv41_profile_worker_enabled() -> bool:
    """Use rank-local PCP memory profiling by default; allow explicit rollback.

    Without it Core profiles every rank with the full global batch of dummy
    tokens, so PCP8 reserves K/V memory for tokens one rank never sees.
    """
    return _flag(_DSV41_PROFILE_WORKER_SWITCH, default=True)


def prefill_gather_enabled() -> bool:
    """Explicit opt-in; restart the server to change attention policy."""
    return _flag(_PREFILL_GATHER_SWITCH, default=False)


def validate_prefill_compile_factor(vllm_envs: object) -> None:
    registry = getattr(vllm_envs, "environment_variables", None)
    if not isinstance(registry, dict) or not callable(
        getattr(vllm_envs, "compile_factors", None)
    ):
        raise RuntimeError("vLLM environment compile-factor registry is unavailable")
    existing = registry.get(_PREFILL_GATHER_FACTOR)
    if existing is not None and existing is not prefill_gather_enabled:
        raise RuntimeError("HCU Flash prefill compile factor already has another owner")


def register_prefill_compile_factor(vllm_envs: object) -> None:
    """Publish policy through official normal/AOT factors before model loading."""
    validate_prefill_compile_factor(vllm_envs)
    vllm_envs.environment_variables[_PREFILL_GATHER_FACTOR] = prefill_gather_enabled


def owns_prefill_compile_factor(vllm_envs: object) -> bool:
    registry = getattr(vllm_envs, "environment_variables", None)
    return isinstance(registry, dict) and registry.get(
        _PREFILL_GATHER_FACTOR
    ) is prefill_gather_enabled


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
        _FP8_FUSIONS_COMPILE_FACTOR: fp8_fusions_enabled,
    }
    # Validate every owner before publishing anything, including on re-entry.
    for name, getter in factors.items():
        existing = registry.get(name)
        if existing is not None and existing is not getter:
            raise RuntimeError(f"HCU compile factor {name} already has another owner")
    registry.update(factors)


__all__ = ["custom_ops_enabled", "dsv41_profile_worker_enabled",
           "rms_norm_enabled", "fp8_fusions_enabled", "register_compile_factors"]


def prefill_ep_idle_enabled() -> bool:
    """Opt-in online P-only Qwen4Exp TP1 AgRs EP idle attention skip.

    Follows v0.28.1 semantics: disabled by default, enabled when
    VLLM_HCU_PREFILL_EP_IDLE is true unless VLLM_HCU_USE_CUSTOM_OPS is
    explicitly set to false.
    """
    return _flag(_MASTER_SWITCH, default=True) and _flag(
        _PREFILL_EP_IDLE_SWITCH, default=False
    )


def prefill_delayer_enabled() -> bool:
    """Opt-in bounded DP prefill readiness agreement.

    Follows v0.28.1 semantics: disabled by default, enabled when
    VLLM_HCU_PREFILL_DELAYER is true unless VLLM_HCU_USE_CUSTOM_OPS is
    explicitly set to false.
    """
    return _flag(_MASTER_SWITCH, default=True) and _flag(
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
    if not _flag(_MASTER_SWITCH, default=True):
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
    return _flag(_MASTER_SWITCH, default=True) and _flag(
        _MAMBA_PREFILL_CHECKPOINT_SWITCH, default=False
    )


def mamba_prefill_checkpoint_backend() -> str:
    """Resolve GDN prefill checkpoint recurrence backend: 'auto', 'aiter', or 'triton'."""
    raw = os.environ.get(_GDN_CHECKPOINT_BACKEND_ENV)
    if raw is None or not raw.strip():
        for fallback in _GDN_PREFILL_BACKEND_FALLBACK_ENVS:
            candidate = os.environ.get(fallback)
            if candidate is not None and candidate.strip():
                raw = candidate
                break
    if raw is None or not raw.strip():
        return "auto"
    normalized = raw.strip().lower()
    if normalized == "auto":
        return "auto"
    if normalized in ("aiter", "hcu-aiter"):
        return "aiter"
    if normalized == "triton":
        return "triton"
    raise ValueError(
        f"{_GDN_CHECKPOINT_BACKEND_ENV} must be one of 'auto', 'aiter', 'hcu-aiter', "
        f"or 'triton', got {raw!r}"
    )


def dsv41_megamoe_forward_pool_enabled() -> bool:
    return _flag("VLLM_HCU_DSV41_MEGAMOE_FORWARD_POOL", default=False)


def qwen4_pcp_gdn_prefix_scan_enabled() -> bool:
    """Opt-in token-owned GDN prefix scan mode under Qwen4Exp PCP.

    Disabled by default (head-sharded mode is the default); honors
    VLLM_HCU_USE_CUSTOM_OPS=0 as a master kill switch.
    """
    return _flag(_MASTER_SWITCH, default=True) and _flag(
        _QWEN4_PCP_GDN_PREFIX_SCAN_SWITCH, default=False
    )
