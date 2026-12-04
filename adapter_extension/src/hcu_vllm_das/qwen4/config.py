# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load Qwen4-MoE checkpoints with the shared Qwen4Exp implementation."""

import copy

from transformers import Qwen4ExpConfig


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        config_dict = copy.deepcopy(config_dict)
        config_dict["model_type"] = "qwen4_exp"
        config_dict["architectures"] = [
            {
                "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
                "Qwen4MoeForCausalLM": "Qwen4ExpForCausalLM",
            }.get(arch, arch)
            for arch in config_dict.get("architectures", [])
        ]
        for key, model_type in (
            ("text_config", "qwen4_exp_text"),
            ("vision_config", "qwen4_exp_vision"),
        ):
            if isinstance(config_dict.get(key), dict):
                config_dict[key]["model_type"] = model_type
        return Qwen4ExpConfig.from_dict(config_dict, **kwargs)
