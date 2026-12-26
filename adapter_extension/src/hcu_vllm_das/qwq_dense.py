# SPDX-License-Identifier: Apache-2.0
"""QwQ-only dense providers; Core retains model, checkpoint and TP ownership."""
import copy
import torch
from .environment import optional_custom_ops_allowed
from vllm.model_executor.models.transformers import TransformersForCausalLM as Qwen2ForCausalLM
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.utils.torch_utils import direct_register_custom_op

def nn_gemm(layer, x, weight, bias=None):
    # Logical [N,K] preserves every official loader and parameter axis.
    # Physical backing is contiguous [K,N], matching the028 NN GEMM operands.
    if bias is not None and x.ndim == 2:
        return torch.addmm(bias, x, weight.t())
    result = torch.matmul(x, weight.t())
    return result if bias is None else result + bias

class QwQNNMethod(UnquantizedLinearMethod):
    def process_weights_after_loading(self, layer):
        if layer.weight.ndim != 2 or layer.weight.dtype != torch.bfloat16:
            raise RuntimeError("QwQ NN requires a BF16 matrix")
        if getattr(layer.weight, "_vllm_is_uva_offloaded", False):
            return
        # Retain Parameter identity, attributes, TP ranks and reload copy targets.
        with torch.no_grad():
            layer.weight.data = layer.weight.data.t().contiguous().t()
        layer.weight._hcu_qwen2_nn_layout = True
        self._gemm_impl = nn_gemm

def lightop_silu(x: torch.Tensor) -> torch.Tensor:
    from lightop.activation import silu_and_mul_opt
    out = torch.empty((*x.shape[:-1], x.shape[-1] // 2),
                      dtype=x.dtype, device=x.device)
    silu_and_mul_opt(out, x)
    return out

def fake_silu(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))

direct_register_custom_op(op_name="hcu_qwq_silu_and_mul",
                         op_func=lightop_silu, fake_impl=fake_silu, mutates_args=[])

class QwQSiluAndMul(SiluAndMul):
    def forward_cuda(self, x):
        return torch.ops.vllm.hcu_qwq_silu_and_mul(x)
    def forward_hip(self, x):
        return self.forward_cuda(x)

def is_target(config):
    m = config.model_config
    c = m.hf_config
    name = str(m.model).rstrip("/").rsplit("/", 1)[-1].lower()
    return (name == "qwq-32b"
            and c.architectures == ["Qwen2ForCausalLM"]
            and c.hidden_size == 5120 and c.intermediate_size == 27648
            and c.num_hidden_layers == 64 and c.num_attention_heads == 40
            and c.num_key_value_heads == 8)

class HcuQwQForCausalLM(Qwen2ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        target = is_target(vllm_config) and optional_custom_ops_allowed()
        from vllm import envs
        if target and envs.VLLM_BATCH_INVARIANT:
            raise RuntimeError("QwQ NN provider is not qualified for batch-invariant mode")
        if target and (vllm_config.quant_config is not None
                       or vllm_config.model_config.dtype != torch.bfloat16
                       or vllm_config.lora_config is not None):
            raise RuntimeError("QwQ dense provider requires BF16 unquantized, no LoRA")
        if target:
            from .nn_export import install
            install()
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if not target:
            return
        for module in self.modules():
            # Exact Core methods only; do not replace quantized/foreign providers.
            if isinstance(module, LinearBase):
                if type(module.quant_method) is not UnquantizedLinearMethod:
                    raise RuntimeError("QwQ NN found a foreign linear method")
                method = copy.copy(module.quant_method)
                method.__class__ = QwQNNMethod
                module.quant_method = method
        lightop_enabled = SiluAndMul.enabled()
        if lightop_enabled:
            for layer in self.model.layers:
                if hasattr(layer, "mlp"):
                    if type(layer.mlp.act_fn) is not SiluAndMul:
                        raise RuntimeError("QwQ found a foreign activation provider")
                    layer.mlp.act_fn = QwQSiluAndMul()
        from vllm.logger import init_logger
        init_logger(__name__).info_once(
            "HCU QwQ: Core TP loaders + NN physical weights + %s SwiGLU; "
            "Core compiled RMSNorm retained",
            "LightOp" if lightop_enabled else "Core native")
