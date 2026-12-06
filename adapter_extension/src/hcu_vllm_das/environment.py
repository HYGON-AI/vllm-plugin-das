"""Environment policy for optional DAS optimizations."""

from __future__ import annotations

import os
from functools import lru_cache
import hashlib
from pathlib import Path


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
QSA_SELECTOR_COMPILE_FACTOR = "VLLM_HCU_DAS_QSA_SELECTOR_POLICY"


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


def qsa_selector_policy() -> str:
    """Keep upstream defaults unless the legacy selector switch is explicit.

    This selects the indexer only; E5M2 main-cache storage still needs its
    native reader. General QSA reader/backend routing is a separate feature.
    """
    master = fp8_fusions_enabled()
    name = "VLLM_HCU_QSA_FUSED_SELECT"
    if name not in os.environ:
        return "auto" if master else "core"
    if not _flag(name, default=False):
        return "core"
    backend = os.environ.get("VLLM_HCU_QSA_BACKEND", "cutlass").strip().lower()
    if not master or backend != "cutlass":
        raise ValueError(
            f"{name}=1 requires VLLM_HCU_USE_CUSTOM_OPS=1 and the "
            "FlashAttention/cutlass selector; incompatible backend requested"
        )
    return "fused"


@lru_cache(maxsize=1)
def _qsa_selector_source_digest() -> str:
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ("environment.py", "qwen4_qsa_activation.py", "attention/qwen4_qsa.py",
                 "attention/qwen4_qsa_bf16.py"):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def qsa_selector_compile_factor() -> str:
    return _qsa_selector_source_digest() + ":" + qsa_selector_policy()


def validate_qsa_compile_factor(vllm_envs: object) -> None:
    qsa_selector_policy()
    registry = getattr(vllm_envs, "environment_variables", None)
    if not isinstance(registry, dict) or not callable(
        getattr(vllm_envs, "compile_factors", None)
    ):
        raise RuntimeError("vLLM environment compile-factor registry is unavailable")
    existing = registry.get(QSA_SELECTOR_COMPILE_FACTOR)
    if existing is not None and existing is not qsa_selector_compile_factor:
        raise RuntimeError("QSA selector compile factor has another owner")
    cached = getattr(vllm_envs, "_is_envs_cache_enabled", lambda: False)()
    if existing is None and cached:
        raise RuntimeError("register QSA selector policy before environment caching")


def register_qsa_compile_factor(vllm_envs: object) -> None:
    validate_qsa_compile_factor(vllm_envs)
    vllm_envs.environment_variables[QSA_SELECTOR_COMPILE_FACTOR] = qsa_selector_compile_factor


def owns_qsa_compile_factor(vllm_envs: object) -> bool:
    registry = getattr(vllm_envs, "environment_variables", None)
    return isinstance(registry, dict) and registry.get(
        QSA_SELECTOR_COMPILE_FACTOR
    ) is qsa_selector_compile_factor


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


def dsv41_megamoe_forward_pool_enabled() -> bool:
    return _flag("VLLM_HCU_DSV41_MEGAMOE_FORWARD_POOL", default=False)
