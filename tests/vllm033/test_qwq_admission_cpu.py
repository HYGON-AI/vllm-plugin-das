"""Real QwQ constructor admission with the Core allocation leaf isolated."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("model_name,custom_ops,admitted", [
    ("/models/QwQ-32B", "1", True),
    ("Qwen/QwQ-32B", "1", True),
    ("/mnt/qwq-experiments/DeepSeek-R1-Distill-Qwen-32B", "1", False),
    ("/mnt/qwq-experiments/Qwen2-32B", "1", False),
    ("/models/QwQ-32B", "0", False),
])
def test_lora_restriction_applies_only_to_the_exact_enabled_checkpoint(
    monkeypatch, model_name, custom_ops, admitted,
):
    from hcu_vllm_das import qwq_dense
    from vllm import envs

    constructed = []

    def initialize(model, *, vllm_config, prefix):
        torch.nn.Module.__init__(model)
        constructed.append((vllm_config, prefix))

    monkeypatch.setattr(qwq_dense.Qwen2ForCausalLM, "__init__", initialize)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", custom_ops)
    config = SimpleNamespace(
        model_config=SimpleNamespace(model=model_name, dtype=torch.bfloat16, hf_config=SimpleNamespace(
            architectures=["Qwen2ForCausalLM"], hidden_size=5120, intermediate_size=27648,
            num_hidden_layers=64, num_attention_heads=40, num_key_value_heads=8,
        )), quant_config=None, lora_config=object(),
    )
    if admitted:
        with pytest.raises(RuntimeError, match="no LoRA"):
            qwq_dense.HcuQwQForCausalLM(vllm_config=config, prefix="scope")
        assert not constructed
    else:
        qwq_dense.HcuQwQForCausalLM(vllm_config=config, prefix="scope")
        assert constructed == [(config, "scope")]
