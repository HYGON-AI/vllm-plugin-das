# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Convert the released Qwen4 config to the execution contract in Core 0.33."""

from transformers import PreTrainedConfig, Qwen4ExpConfig

MODEL_TYPE = "qwen4_moe"
RELEASED_ARCH = "Qwen4MoeForConditionalGeneration"
CORE_ARCH = "Qwen4ExpForConditionalGeneration"


class Qwen4MoeConfig(PreTrainedConfig):
    model_type = MODEL_TYPE

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # Keep the Core architecture and model types so its existing QSA,
        # Engram, hybrid cache, and MTP checks still apply.
        converted = {
            **config_dict,
            "model_type": Qwen4ExpConfig.model_type,
            "architectures": [
                CORE_ARCH if arch == RELEASED_ARCH else arch
                for arch in (config_dict.get("architectures") or [RELEASED_ARCH])
            ],
            "hcu_qwen4_native_chat": True,
        }
        for section in ("text", "vision"):
            key = f"{section}_config"
            if isinstance(config_dict.get(key), dict):
                converted[key] = {
                    **config_dict[key],
                    "model_type": f"qwen4_exp_{section}",
                }
        return Qwen4ExpConfig.from_dict(converted, **kwargs)
