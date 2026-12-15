# SPDX-License-Identifier: Apache-2.0
"""Register Adapter's config-gated EP4 method independently of the IPC loader."""

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .adapter_api import adapter_module

ENTRY = "das_hcu_aiter_ep4"
_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action=ENTRY, error_type=ExtensionCommitError
)


def check_health():
    from hcu_adapter.bridges import vllm_moe_aiter

    _lifecycle.require_runtime_healthy()
    vllm_moe_aiter.check_ipc_method()


def activate(context):
    from hcu_adapter.bridges import vllm_moe_aiter
    from .extension import _require_vllm_033_release_line

    _require_vllm_033_release_line(context.vllm_version)
    _lifecycle.require_runtime_healthy()
    vllm_moe_aiter.check_ipc_slot()

    def publish():
        # Adapter defers backend, EP topology and geometry checks to layer creation.
        try:
            vllm_moe_aiter.install_ipc_method()
        except Exception as error:
            raise ExtensionCommitError("HCU EP4 method registration failed") from error

    _lifecycle.run_once(ENTRY, publish)
    check_health()


def extension_spec():
    return ExtensionSpec(
        name=ENTRY, api_version=1, priority=54,
        capabilities=frozenset({"hcu-aiter-ep4"}),
        activate=activate, check_health=check_health,
    )
