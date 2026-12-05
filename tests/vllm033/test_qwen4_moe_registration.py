# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

from transformers import AutoConfig, Qwen4ExpConfig


def test_released_qwen4_config_uses_core_qwen4exp(tmp_path):
    from hcu_vllm_das import qwen4_moe_activation as extension
    from vllm.config import ModelConfig
    from vllm.reasoning import ReasoningParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.tool_parsers import ToolParserManager

    metadata = Qwen4ExpConfig().to_dict()
    metadata.update(
        model_type="qwen4_moe",
        architectures=["Qwen4MoeForConditionalGeneration"],
    )
    for section in ("text", "vision"):
        metadata[f"{section}_config"]["model_type"] = f"qwen4_moe_{section}"
    (tmp_path / "config.json").write_text(json.dumps(metadata), encoding="utf-8")

    context = SimpleNamespace(vllm_version="0.33.0+dtk2610")
    extension.activate(context)
    extension.activate(context)

    config = AutoConfig.from_pretrained(tmp_path)
    assert type(config) is Qwen4ExpConfig
    assert config.architectures == ["Qwen4ExpForConditionalGeneration"]
    assert config.text_config.model_type == "qwen4_exp_text"
    assert config.vision_config.model_type == "qwen4_exp_vision"
    assert RENDERER_REGISTRY.load_renderer_cls("qwen4").__name__ == "Qwen4Renderer"
    assert TokenizerRegistry.load_tokenizer_cls("qwen4").__name__ == "CachedHfTokenizer"
    assert "qwen4" in ReasoningParserManager.list_registered()
    assert "qwen4" in ToolParserManager.list_registered()

    verify = ModelConfig._try_verify_and_update_model_config
    for hf_config, mode, expected in (
        (config, "auto", "qwen4"),
        (config, "hf", "hf"),
        (Qwen4ExpConfig(), "auto", "auto"),
    ):
        model = SimpleNamespace(
            architecture=None, hf_config=hf_config, tokenizer_mode=mode
        )
        verify(model)
        assert model.tokenizer_mode == expected
