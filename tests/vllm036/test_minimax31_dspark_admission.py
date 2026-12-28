# SPDX-License-Identifier: Apache-2.0
"""Use the registered Core MiniMax DSpark owner without rewriting functions."""
from types import SimpleNamespace

import pytest
from transformers import PretrainedConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.models.registry import ModelRegistry

from hcu_vllm_das.parallel.minimax31_decode_activation import _native_draft


def test_native_dspark_preserves_quantization_and_distinguishes_mtp():
    key = "DSparkMiniMaxDraftModel"
    alias = SpeculativeConfig.hf_config_override
    entry = _native_draft(ModelRegistry)
    text = PretrainedConfig(dspark_markov_rank=16)
    config = PretrainedConfig(architectures=[key], text_config=text)
    config.model_type = "minimax_m3_vl"
    config.quantization_config = {"quant_method": "minimax31_dspark_int8"}
    draft = alias(config)
    assert draft is text
    assert draft.architectures == [key]
    assert draft.model_type == "minimax_m3_dspark"
    assert draft.markov_rank == 16 and draft.dflash_config["causal"] is False
    assert draft.quantization_config == config.quantization_config
    ordinary = PretrainedConfig(architectures=["Qwen3ForCausalLM"], model_type="qwen3")
    assert alias(ordinary) is ordinary
    mtp = PretrainedConfig(architectures=["MiniMaxM3SparseForConditionalGeneration"],
                           text_config=PretrainedConfig(num_mtp_modules=1))
    assert alias(mtp).architectures == ["MiniMaxM3MTP"]
    assert alias is SpeculativeConfig.hf_config_override
    assert entry is ModelRegistry.models[key]


@pytest.mark.parametrize("owners", [{}, {"DSparkMiniMaxDraftModel": object()}])
def test_refuse_missing_or_foreign_draft(owners):
    with pytest.raises(RuntimeError, match="missing or foreign"):
        _native_draft(SimpleNamespace(models=owners))
