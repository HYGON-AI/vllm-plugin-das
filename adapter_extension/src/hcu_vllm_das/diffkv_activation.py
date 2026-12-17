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
    backend = AttentionBackendEnum.TRITON_ATTN_DIFFKV
    if backend.is_overridden() and backend.get_path() != BACKEND:
        raise RuntimeError("Refusing to replace a foreign DiffKV backend")

    def publish():
        if "fp8_e5m2" not in backend.get_class().supported_kv_cache_dtypes:
            register_backend(backend, BACKEND)
        check_health()

    _lifecycle.run_once(ENTRY, publish)
    check_health()


def extension_spec():
    return ExtensionSpec(
        name=ENTRY, api_version=1, priority=81,
        capabilities=frozenset({"hcu-diffkv-e5m2"}),
        activate=activate, check_health=check_health,
    )
