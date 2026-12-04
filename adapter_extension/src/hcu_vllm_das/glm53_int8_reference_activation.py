# SPDX-License-Identifier: Apache-2.0
"""Explicit GLM-5.3 IPC consumer using the vLLM CT W8A8 expert backend."""

import os
from threading import RLock

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .extension import _require_vllm_033_release_line
from .glm53_preload_activation import CAPABILITY as PRELOAD_CAPABILITY

CAPABILITY = "glm53-int8-reference"
PACKED_CAPABILITY = "glm53-hipc-experts"
_lock = RLock()
_owner = None
_failure = False


def _reset_lock():
    global _lock
    _lock = RLock()


os.register_at_fork(after_in_child=_reset_lock)


def check_health():
    with _lock:
        if _failure or _owner is None or _owner[0] != os.getpid():
            raise ExtensionCommitError("GLM-5.3 INT8 reference has no healthy local registry owner")
        _, registry, config = _owner
        if registry.get_quantization_config(config.get_name()) is not config:
            raise ExtensionCommitError("GLM-5.3 INT8 reference quantization registry owner changed")


def _activate(context, capability):
    global _owner, _failure
    _require_vllm_033_release_line(context.vllm_version)
    choices = context.requested_capabilities & {CAPABILITY, PACKED_CAPABILITY}
    if choices != {capability} or PRELOAD_CAPABILITY in context.requested_capabilities:
        raise RuntimeError("GLM-5.3 serving requires exactly one explicit expert provider")
    from hcu_adapter.bridges.vllm_model_load import register_post_model_load
    from vllm.model_executor.layers import quantization
    from .quantization.glm53_preload import METHOD
    from .quantization.glm53_int8_reference import (
        Glm53Int8ReferenceConfig,
        restore_ipc_router_biases,
    )

    config = Glm53Int8ReferenceConfig
    if capability == PACKED_CAPABILITY:
        from .quantization.glm53_packed_w4a8 import Glm53PackedW4A8Config
        config = Glm53PackedW4A8Config

    with _lock:
        if _failure:
            raise ExtensionCommitError("GLM-5.3 INT8 reference publication previously failed")
        if _owner is not None:
            check_health()
            if _owner[2] is not config:
                raise RuntimeError("GLM-5.3 expert provider is already fixed for this process")
            return
        if METHOD in quantization.QUANTIZATION_METHODS:
            raise RuntimeError("foreign GLM-5.3 quantization registry owner")
        try:
            quantization.register_quantization_config(METHOD)(config)
            register_post_model_load("glm53-int8-reference.router-bias", restore_ipc_router_biases)
            if capability == PACKED_CAPABILITY and os.environ.get("GLM53_DP8_ROUTER_GEMV") == "1":
                from .glm53_decode_router import bind_decode_router

                register_post_model_load("glm53-hipc-experts.decode-router", bind_decode_router)
            if capability == PACKED_CAPABILITY and os.environ.get("GLM53_DP8_SKINNY_HEAD") == "1":
                from .glm53_decode_lm_head import bind_skinny_heads

                register_post_model_load("glm53-hipc-experts.skinny-head", bind_skinny_heads)
            _owner = (os.getpid(), quantization, config)
            check_health()
        except BaseException as error:
            _failure = True
            raise ExtensionCommitError("GLM-5.3 INT8 reference registry publication failed") from error


def activate(context):
    _activate(context, CAPABILITY)


def activate_packed(context):
    _activate(context, PACKED_CAPABILITY)


def packed_extension_spec():
    return ExtensionSpec(
        name="glm53_hipc_experts", api_version=1, priority=60,
        capabilities=frozenset({PACKED_CAPABILITY}),
        activate=activate_packed, check_health=check_health,
    )


def extension_spec():
    return ExtensionSpec(
        name="glm53_int8_reference", api_version=1, priority=60,
        capabilities=frozenset({CAPABILITY}), activate=activate, check_health=check_health,
    )
