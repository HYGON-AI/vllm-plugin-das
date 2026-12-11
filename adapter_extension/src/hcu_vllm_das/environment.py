"""Environment policy for optional DAS optimizations."""

from __future__ import annotations

import os


_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_MASTER_SWITCH = "VLLM_HCU_USE_CUSTOM_OPS"
WO_A_TOKEN_MAJOR_SWITCH = "HCU_VLLM_WO_A_TOKEN_MAJOR"
_RMS_NORM_SWITCH = "VLLM_HCU_USE_CUSTOM_RMS_NORM"
_RMS_NORM_COMPILE_FACTOR = "VLLM_HCU_DAS_RMS_NORM_ENABLED"
_GEMMA_RMS_NORM_SWITCH = "VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM"
_GEMMA_RMS_NORM_COMPILE_FACTOR = "VLLM_HCU_DAS_GEMMA_RMS_NORM_ENABLED"
_CAUSAL_CONV1D_SWITCH = "VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D"
_CAUSAL_CONV1D_COMPILE_FACTOR = "VLLM_HCU_DAS_CAUSAL_CONV1D_ENABLED"
_FP8_FUSIONS_COMPILE_FACTOR = "VLLM_HCU_DAS_FP8_FUSIONS_ENABLED"
_PREFILL_GATHER_SWITCH = "VLLM_HCU_FLASH_PREFILL_GATHER"
_DSV41_PROFILE_WORKER_SWITCH = "VLLM_HCU_DSV41_PCP_PROFILE_WORKER"
_PREFILL_GATHER_FACTOR = "VLLM_HCU_FLASH_PREFILL_GATHER_ENABLED"
_PREFILL_EP_IDLE_SWITCH = "VLLM_HCU_PREFILL_EP_IDLE"
_PREFILL_DELAYER_SWITCH = "VLLM_HCU_PREFILL_DELAYER"
_PREFILL_DELAYER_MAX_WAIT_MS = "VLLM_HCU_PREFILL_DELAYER_MAX_WAIT_MS"
_PREFILL_DELAYER_TRACE_DIR = "VLLM_HCU_PREFILL_DELAYER_TRACE_DIR"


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


def distill_qwen_nn_enabled() -> bool:
    """Retain the v0.28 NN switch for the admitted Distill profile."""
    master = _flag(_MASTER_SWITCH, default=True)
    nn_enabled = _flag("VLLM_USE_NN", default=True)
    return master and nn_enabled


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

    master_enabled = _flag(_MASTER_SWITCH, default=True)
    child_enabled = _flag(_GEMMA_RMS_NORM_SWITCH, default=True)
    return master_enabled and child_enabled


def causal_conv1d_enabled() -> bool:
    """Return whether the HCU causal conv1d prefill kernel is enabled.

    Like v0.28, enable this provider without environment setup. Explicit master
    or child OFF values retain the official implementation.
    """

    master_enabled = _flag(_MASTER_SWITCH, default=True)
    child_enabled = _flag(_CAUSAL_CONV1D_SWITCH, default=True)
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


def validate_compile_factors(vllm_envs: object) -> dict[str, object]:
    """Validate compile-factor registry and owners without mutating it."""
    registry = getattr(vllm_envs, "environment_variables", None)
    if not isinstance(registry, dict) or not callable(
        getattr(vllm_envs, "compile_factors", None)
    ):
        raise RuntimeError("vLLM environment compile-factor registry is unavailable")
    factors = {
        _RMS_NORM_COMPILE_FACTOR: rms_norm_enabled,
        _GEMMA_RMS_NORM_COMPILE_FACTOR: gemma_rms_norm_enabled,
        _CAUSAL_CONV1D_COMPILE_FACTOR: causal_conv1d_enabled,
        _FP8_FUSIONS_COMPILE_FACTOR: fp8_fusions_enabled,
    }
    for name, getter in factors.items():
        existing = registry.get(name)
        if existing is not None and existing is not getter:
            raise RuntimeError(f"HCU compile factor {name} already has another owner")
    return factors


def register_compile_factors(vllm_envs: object) -> None:
    """Include effective RMS and FP8 policy in normal and AOT cache keys.

    vLLM 0.33 hashes the getters in its environment registry for both caches.
    Derived getters keep equivalent switch spellings/combinations identical;
    raw environment strings would unnecessarily split those cache entries.
    This registration must happen before model construction or AOT loading.
    """
    factors = validate_compile_factors(vllm_envs)
    vllm_envs.environment_variables.update(factors)


__all__ = ["custom_ops_enabled", "dsv41_profile_worker_enabled",
           "rms_norm_enabled", "gemma_rms_norm_enabled",
           "causal_conv1d_enabled", "fp8_fusions_enabled",
           "validate_compile_factors", "register_compile_factors"]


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


def dsv41_megamoe_forward_pool_enabled() -> bool:
    return _flag("VLLM_HCU_DSV41_MEGAMOE_FORWARD_POOL", default=False)
