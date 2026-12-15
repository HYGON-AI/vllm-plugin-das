"""Real QwQ constructor admission with the Core allocation leaf isolated."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def without_lightop(monkeypatch):
    import builtins

    original_import = builtins.__import__
    attempts = []

    def import_without_lightop(name, *args, **kwargs):
        if name == "lightop" or name.startswith("lightop."):
            attempts.append(name)
            raise ModuleNotFoundError("LightOp deliberately unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_lightop)
    return attempts


@pytest.mark.parametrize("custom_ops", [["all", "-silu_and_mul"], ["none"]])
@pytest.mark.parametrize("shape", [(1, 16), (7, 16), (2, 3, 16)])
def test_disabled_silu_uses_real_core_dispatch_without_lightop(
    custom_ops, shape, without_lightop,
):
    from hcu_vllm_das.qwq_dense import QwQSiluAndMul
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationMode
    from vllm.model_executor.layers.activation import SiluAndMul

    config = VllmConfig(compilation_config=CompilationConfig(
        mode=CompilationMode.NONE, custom_ops=custom_ops,
    ))
    with set_current_vllm_config(config):
        reference = SiluAndMul(compile_native=False)
        candidate = QwQSiluAndMul(compile_native=False)
        inputs = torch.randn(shape, dtype=torch.bfloat16)
        saved = inputs.clone()
        torch.testing.assert_close(candidate(inputs), reference(inputs), rtol=0, atol=0)
        torch.testing.assert_close(inputs, saved, rtol=0, atol=0)
        assert "silu_and_mul" in config.compilation_config.disabled_custom_ops
        assert candidate._forward_method is SiluAndMul.forward_native
    assert not without_lightop


@pytest.mark.parametrize("custom_ops", [["all"], ["none", "+silu_and_mul"]])
@pytest.mark.parametrize("device_route", ["cuda", "hip"])
def test_enabled_silu_retains_vendor_dispatch(monkeypatch, custom_ops, device_route):
    from hcu_vllm_das.qwq_dense import QwQSiluAndMul
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationMode
    from vllm.model_executor import custom_op

    monkeypatch.setattr(custom_op, "current_platform", SimpleNamespace(
        is_rocm=lambda: device_route == "hip", is_cpu=lambda: False,
        is_tpu=lambda: False, is_xpu=lambda: False, is_out_of_tree=lambda: False,
    ))
    calls = []

    def vendor(inputs):
        calls.append(inputs)
        return inputs[..., :inputs.shape[-1] // 2].clone()

    monkeypatch.setattr(torch.ops.vllm, "hcu_qwq_silu_and_mul", vendor)
    config = VllmConfig(compilation_config=CompilationConfig(
        mode=CompilationMode.NONE, custom_ops=custom_ops,
    ))
    with set_current_vllm_config(config):
        activation = QwQSiluAndMul(compile_native=False)
        inputs = torch.randn(3, 16, dtype=torch.bfloat16)
        output = activation(inputs)
        assert len(calls) == 1 and calls[0] is inputs
        torch.testing.assert_close(output, inputs[..., :8], rtol=0, atol=0)
        assert "silu_and_mul" in config.compilation_config.enabled_custom_ops


@pytest.mark.parametrize("custom_ops,enabled", [
    (["all", "-silu_and_mul"], False),
    (["none"], False),
    (["all"], True),
    (["none", "+silu_and_mul"], True),
])
def test_silu_opt_out_preserves_core_activation_and_nn_weights(
    monkeypatch, custom_ops, enabled, without_lightop,
):
    from hcu_vllm_das import qwq_dense
    from vllm import envs
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationMode
    from vllm.model_executor import parameter
    from vllm.model_executor.layers.linear import ReplicatedLinear

    compilation = VllmConfig(compilation_config=CompilationConfig(
        mode=CompilationMode.NONE, custom_ops=custom_ops,
    ))
    original_activations = []

    def initialize(model, *, vllm_config, prefix):
        torch.nn.Module.__init__(model)
        model.model = torch.nn.Module()
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.act_fn = qwq_dense.SiluAndMul(compile_native=False)
        original_activations.append(layer.mlp.act_fn)
        layer.mlp.proj = ReplicatedLinear(
            8, 4, params_dtype=torch.bfloat16, disable_tp=True,
        )
        model.model.layers = torch.nn.ModuleList([layer])

    monkeypatch.setattr(qwq_dense.Qwen2ForCausalLM, "__init__", initialize)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    config = SimpleNamespace(
        model_config=SimpleNamespace(model="/models/QwQ-32B", dtype=torch.bfloat16,
            hf_config=SimpleNamespace(architectures=["Qwen2ForCausalLM"],
                hidden_size=5120, intermediate_size=27648, num_hidden_layers=64,
                num_attention_heads=40, num_key_value_heads=8)),
        quant_config=None, lora_config=None,
    )
    with set_current_vllm_config(compilation):
        model = qwq_dense.HcuQwQForCausalLM(vllm_config=config)
        activation = model.model.layers[0].mlp.act_fn
        projection = model.model.layers[0].mlp.proj
        assert type(projection.quant_method) is qwq_dense.QwQNNMethod
        projection.weight.data.normal_()
        saved = projection.weight.detach().clone()
        projection.quant_method.process_weights_after_loading(projection)
        assert projection.weight._hcu_qwen2_nn_layout
        assert projection.weight.stride() == (1, 4)
        torch.testing.assert_close(projection.weight, saved, rtol=0, atol=0)
        if enabled:
            assert type(activation) is qwq_dense.QwQSiluAndMul
            assert activation is not original_activations[0]
            assert "silu_and_mul" in compilation.compilation_config.enabled_custom_ops
        else:
            assert activation is original_activations[0]
            inputs = torch.randn(3, 16, dtype=torch.bfloat16)
            torch.testing.assert_close(
                activation(inputs), qwq_dense.SiluAndMul.forward_native(inputs),
                rtol=0, atol=0,
            )
    assert not without_lightop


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
