# SPDX-License-Identifier: Apache-2.0
"""Core 0.36 owns Hy4 model construction and decoder dispatch."""

from hcu_adapter.infra.native_namespace import bind_native
from vllm.models.hy_v4.nvidia.model import (
    HYV4ForCausalLM,
    HYV4Model as HYV4ModelWithFactories,
)

from .head30 import make_processor


class HYV4ForCausalLMWithFactories(HYV4ForCausalLM):
    """Use Core's factories, preserving the optional HCU vocabulary projection."""

    __init__ = bind_native(HYV4ForCausalLM.__init__, {"LogitsProcessor": make_processor})
