"""Scoped Distill-Qwen providers with official model and checkpoint ownership."""

import copy

import torch

from vllm import envs
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.models.transformers import TransformersForCausalLM as Qwen2ForCausalLM

from .environment import distill_qwen_nn_enabled


def nn_gemm(layer, inputs, weight, bias=None):
    del layer
    if bias is not None and inputs.ndim == 2:
        return torch.addmm(bias, inputs, weight.t())
    output = torch.matmul(inputs, weight.t())
    return output if bias is None else output + bias


class DistillNNLinearMethod(UnquantizedLinearMethod):
    def process_weights_after_loading(self, layer):
        weight = layer.weight
        if weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise RuntimeError("Distill-Qwen NN requires a BF16 weight matrix")
        if getattr(weight, "_vllm_is_uva_offloaded", False):
            return
        with torch.no_grad():
            weight.data = weight.data.t().contiguous().t()
        weight._hcu_qwen2_nn_layout = True
        self._gemm_impl = nn_gemm


def is_target(vllm_config):
    model = vllm_config.model_config
    config = model.hf_config
    name = str(model.model).rstrip("/").rsplit("/", 1)[-1].lower()
    expected = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": 5120,
        "intermediate_size": 27648,
        "num_hidden_layers": 64,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "hidden_act": "silu",
    }
    return name == "deepseek-r1-distill-qwen-32b" and all(
        getattr(config, key, None) == value for key, value in expected.items()
    )


class HcuDistillQwenForCausalLM(Qwen2ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        target = is_target(vllm_config) and distill_qwen_nn_enabled()
        if target:
            if (
                vllm_config.quant_config is not None
                or vllm_config.model_config.dtype != torch.bfloat16
                or vllm_config.lora_config is not None
                or envs.VLLM_BATCH_INVARIANT
            ):
                raise RuntimeError(
                    "Distill-Qwen dense providers require unquantized BF16, "
                    "no LoRA and no batch-invariant mode"
                )
            from .nn_export import install
            install()
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if not target:
            return
        for module in self.modules():
            if not isinstance(module, LinearBase):
                continue
            if type(module.quant_method) is not UnquantizedLinearMethod:
                raise RuntimeError("Distill-Qwen found a foreign linear method")
            method = copy.copy(module.quant_method)
            method.__class__ = DistillNNLinearMethod
            module.quant_method = method
        from vllm.logger import init_logger

        init_logger("vllm.hcu.distill_qwen").info_once(
            "HCU Distill-Qwen: official Qwen2 and TP loaders; "
            "NN physical weights enabled; official SwiGLU and RMSNorm retained"
        )
