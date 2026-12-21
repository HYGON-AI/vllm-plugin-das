"""Publish an HCU DiffKV provider only for Core versions missing E5M2."""

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .adapter_api import adapter_module

ENTRY = "das_hcu_diffkv_e5m2"
BACKEND = "hcu_vllm_das.diffkv_e5m2.HcuDiffKVBackend"
_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action=ENTRY, error_type=ExtensionCommitError
)


def check_health():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    _lifecycle.require_runtime_healthy()
    backend = AttentionBackendEnum.TRITON_ATTN_DIFFKV
    if backend.is_overridden() and backend.get_path() != BACKEND:
        raise ExtensionCommitError("DiffKV backend ownership changed")
    if "fp8_e5m2" not in backend.get_class().supported_kv_cache_dtypes:
        raise ExtensionCommitError("DiffKV E5M2 provider unavailable")


def activate(context):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    from .extension import _require_vllm_033_release_line

    _require_vllm_033_release_line(context.vllm_version)
    _lifecycle.require_runtime_healthy()
    backend = AttentionBackendEnum.TRITON_ATTN_DIFFKV
    if backend.is_overridden() and backend.get_path() != BACKEND:
        raise RuntimeError("Refusing to replace a foreign DiffKV backend")
    needs_override = "fp8_e5m2" not in backend.get_class().supported_kv_cache_dtypes
    if needs_override:
        # Resolve the optional Triton dependencies before mutating Core's
        # registry. An unavailable kernel must leave the native backend usable.
        from .diffkv_e5m2 import HcuDiffKVBackend

        if "fp8_e5m2" not in HcuDiffKVBackend.supported_kv_cache_dtypes:
            raise RuntimeError("DiffKV provider does not advertise E5M2")

    def publish():
        if needs_override:
            register_backend(backend, BACKEND)
            if backend.get_class() is not HcuDiffKVBackend:
                raise ExtensionCommitError("DiffKV registration did not select the HCU backend")
        check_health()

    _lifecycle.run_once(ENTRY, publish)
    check_health()


def extension_spec():
    return ExtensionSpec(
        name=ENTRY, api_version=1, priority=81,
        capabilities=frozenset({"hcu-diffkv-e5m2"}),
        activate=activate, check_health=check_health,
    )
