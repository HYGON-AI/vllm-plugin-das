# SPDX-License-Identifier: Apache-2.0
"""Register the eager GLM-5.3 PCP runner through the Adapter worker."""

import os

from hcu_adapter.bridges.vllm_model_runner import (
    register_model_runner_factory,
    require_model_runner_factory,
)
from hcu_adapter.extensions import ExtensionSpec

from .extension import _require_vllm_033_release_line

CAPABILITY = "glm53-pcp"
_registration = None


def activate(context):
    global _registration
    _require_vllm_033_release_line(context.vllm_version)
    if not {CAPABILITY, "glm53-gfx938-sparse-attention"} <= context.requested_capabilities:
        raise RuntimeError("GLM-5.3 PCP requires its sparse attention Adapter capability")
    from .glm53_pcp import Glm53PCPRunner, matches

    if os.environ.get("GLM53_PCP_KDA_SHARD_PAGE") == "1":
        if os.environ.get("GLM53_PCP_KDA_HEAD_SHARDS") != "1":
            raise RuntimeError("GLM-5.3 sharded page planning requires sharded KDA heads")
        from vllm.model_executor.models import ModelRegistry

        ModelRegistry.register_model(
            "Glm5NextForConditionalGeneration",
            "hcu_vllm_das.glm53_pcp_kda_heads:Glm53PCPForConditionalGeneration",
        )
    _registration = register_model_runner_factory(CAPABILITY, matches=matches, create=Glm53PCPRunner)
    check_health()


def check_health():
    require_model_runner_factory(_registration)


def extension_spec():
    return ExtensionSpec(
        name="glm53_pcp", api_version=1, priority=80,
        capabilities=frozenset({CAPABILITY}), activate=activate, check_health=check_health,
    )
