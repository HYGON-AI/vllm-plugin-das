# SPDX-License-Identifier: Apache-2.0
"""Admit HY4 Flash on the public vLLM 0.33 EngramConfig path."""

from __future__ import annotations

from importlib import import_module

_FLASH_ARCHITECTURES = {
    "HYV4FlashForCausalLM": "engram_layer_ids",
    "HYV4FlashVLForConditionalGeneration": "engram_layer_ids",
}
_MARKER = "_hcu_hy4_flash_engram_config_applied"


def apply():
    """Register Flash Engram architectures and allow node-local table sharing."""
    module = import_module("vllm.config.engram")
    fields = getattr(module, "_NGRAM_LAYER_FIELDS", None)
    config_cls = getattr(module, "EngramConfig", None)
    if not isinstance(fields, dict) or config_cls is None:
        raise RuntimeError("vLLM 0.33 EngramConfig is unavailable")
    if getattr(config_cls, _MARKER, False):
        return False

    fields.update(_FLASH_ARCHITECTURES)
    original_verify_model = config_cls.verify_model_config
    original_resolve = config_cls.resolve_dp_shared_memory
    original_verify_parallel = config_cls.verify_parallel_config

    def verify_model_config(self, model_config):
        architecture = getattr(model_config, "architecture", None)
        if architecture in _FLASH_ARCHITECTURES:
            text = getattr(model_config, "hf_text_config", None)
            if not getattr(text, "engram_layer_ids", None):
                raise ValueError(
                    "EngramConfig requires a model with supported Engram "
                    "embeddings and non-empty n-gram layer ids."
                )
            if getattr(self, "embedding_across_dp", False):
                raise ValueError("Flash Engram does not support embedding_across_dp")
            if getattr(self, "disk_offload", False):
                raise ValueError("Flash Engram does not support disk_offload")
            return
        return original_verify_model(self, model_config)

    def resolve_dp_shared_memory(self, parallel_config):
        original_resolve(self, parallel_config)
        if (
            self.dp_shared_memory is False
            and self.cpu_offload
            and not self.use_thp
            and getattr(parallel_config, "prefill_context_parallel_size", 1) > 1
            and not getattr(parallel_config, "enable_elastic_ep", False)
        ):
            # 0.33 only defaults sharing for DP>1. Flash P is TP1/PCP8, so the
            # co-located PCP ranks hold identical full tables and must share.
            self.dp_shared_memory = True

    def verify_parallel_config(self, parallel_config):
        if (
            self.dp_shared_memory
            and parallel_config.data_parallel_size <= 1
            and getattr(parallel_config, "prefill_context_parallel_size", 1) > 1
            and not getattr(parallel_config, "enable_elastic_ep", False)
        ):
            return
        return original_verify_parallel(self, parallel_config)

    config_cls.verify_model_config = verify_model_config
    config_cls.resolve_dp_shared_memory = resolve_dp_shared_memory
    config_cls.verify_parallel_config = verify_parallel_config
    setattr(config_cls, _MARKER, True)
    return True
