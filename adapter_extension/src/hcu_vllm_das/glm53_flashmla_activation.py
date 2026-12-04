# SPDX-License-Identifier: Apache-2.0
"""Publish the optional GLM-5.3 FlashMLA prefill implementation."""

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .extension import _require_vllm_033_release_line

CAPABILITY = "glm53-flashmla-prefill"


def activate(context):
    _require_vllm_033_release_line(context.vllm_version)
    if not {CAPABILITY, "glm53-gfx938-sparse-attention"} <= context.requested_capabilities:
        raise RuntimeError("GLM-5.3 FlashMLA prefill requires the explicit GLM sparse attention backend")
    from hcu_adapter.bridges.vllm_glm53_mla import register_prefill_implementation

    from .glm53_flashmla_prefill import Glm53FlashMLAPrefill

    register_prefill_implementation(Glm53FlashMLAPrefill)
    check_health()


def check_health():
    from hcu_adapter.bridges.vllm_glm53_mla import Glm53SparseMLABackend

    from .glm53_flashmla_prefill import Glm53FlashMLAPrefill

    if Glm53SparseMLABackend.get_impl_cls() is not Glm53FlashMLAPrefill:
        raise ExtensionCommitError("GLM-5.3 FlashMLA prefill implementation lost its registration")


def extension_spec():
    return ExtensionSpec(
        name="glm53_flashmla_prefill", api_version=1, priority=70,
        capabilities=frozenset({CAPABILITY}), activate=activate, check_health=check_health,
    )
