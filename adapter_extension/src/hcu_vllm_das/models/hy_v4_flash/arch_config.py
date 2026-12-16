# SPDX-License-Identifier: Apache-2.0
"""Describe Flash's replicated latent KV to Core's architecture consumers."""

from vllm.transformers_utils.model_arch_config_convertor import (
    ModelArchConfigConvertorBase,
)

from .configs import HYV4FlashConfig, HYV4FlashVLConfig


class FlashModelArchConfigConvertor(ModelArchConfigConvertorBase):
    def is_deepseek_mla(self) -> bool:
        if (type(self.hf_config) not in (HYV4FlashConfig, HYV4FlashVLConfig)
                or type(self.hf_text_config) is not HYV4FlashConfig):
            raise ValueError("Flash architecture conversion requires owned Flash configs")
        # Core's generic converter has a model-type allowlist which predates
        # Flash. Do not infer replication from equal byte lengths at transfer.
        rank = self.hf_text_config.kv_lora_rank
        return (self.hf_text_config.use_mla is True
                and type(rank) is int and rank > 0)
