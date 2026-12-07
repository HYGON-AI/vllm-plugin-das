# SPDX-License-Identifier: Apache-2.0
"""Qwen4 shared experts retain eager SiLU arithmetic under compilation."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def create_block(monkeypatch):
    from vllm.config import CompilationConfig
    from vllm.model_executor import custom_op
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpSparseMoeBlock
    from vllm.platforms import current_platform

    from hcu_vllm_das import qwen4_mtp_local_argmax, qwen4_qsa_activation
    from hcu_vllm_das.attention import qwen4_qsa, qwen4_qsa_bf16
    from hcu_vllm_das.moe import qwen4_softmax

    calls = []
    sentinel = torch.tensor([[123.0]])

    def hip(self, value):
        calls.append(value)
        return sentinel

    def initialize(self, vllm_config, prefix="", reduce_results=True):
        torch.nn.Module.__init__(self)
        original = SiluAndMul(compile_native=False)
        self.original_activation = original
        kind = vllm_config.fixture_shared_kind
        self.shared_expert = (
            None if kind == "absent" else SimpleNamespace(
                act_fn=torch.nn.Identity() if kind == "other" else original
            )
        )
        self.prefix = prefix
        self.reduce_results = reduce_results

    monkeypatch.setattr(Qwen4ExpSparseMoeBlock, "__init__", initialize)
    monkeypatch.setattr(SiluAndMul, "forward_hip", hip)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    for owner, name in (
        (qwen4_qsa, "install"),
        (qwen4_qsa_bf16, "install"),
        (qwen4_softmax, "install_qwen4_packed_dp_router"),
        (qwen4_mtp_local_argmax, "install"),
    ):
        monkeypatch.setattr(owner, name, lambda: None)

    def create(custom_ops=("none",), dtype=torch.bfloat16, quant_config=None, shared="normal"):
        compilation = CompilationConfig(custom_ops=list(custom_ops))
        monkeypatch.setattr(custom_op, "get_cached_compilation_config", lambda: compilation)
        config = SimpleNamespace(
            compilation_config=compilation,
            quant_config=quant_config,
            model_config=SimpleNamespace(dtype=dtype),
            fixture_shared_kind=shared,
        )
        qwen4_qsa_activation.activate(SimpleNamespace(vllm_version="0.33.0"))
        block = Qwen4ExpSparseMoeBlock(config, prefix="test.shared", reduce_results=False)
        return block, calls, sentinel

    return create


def test_compiled_shared_expert_uses_the_eager_hip_activation(create_block):
    block, calls, expected = create_block()
    value = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
    assert block.shared_expert.act_fn(value) is expected
    assert calls == [value]
    assert block.prefix == "test.shared" and block.reduce_results is False


@pytest.mark.parametrize("custom_ops", [("none", "-silu_and_mul"), ("all", "-silu_and_mul")])
def test_explicit_disable_preserves_the_original_activation(create_block, custom_ops):
    block, calls, _ = create_block(custom_ops)
    assert block.shared_expert.act_fn is block.original_activation
    block.shared_expert.act_fn(torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16))
    assert calls == []


@pytest.mark.parametrize("custom_ops", [("all",), ("none", "+silu_and_mul")])
def test_an_already_enabled_native_activation_keeps_its_owner(create_block, custom_ops):
    block, _, _ = create_block(custom_ops)
    assert block.shared_expert.act_fn is block.original_activation


@pytest.mark.parametrize("dtype,quant_config", [(torch.float32, None), (torch.bfloat16, object())])
def test_unqualified_dtype_or_quantization_keeps_the_original_activation(create_block, dtype, quant_config):
    block, _, _ = create_block(dtype=dtype, quant_config=quant_config)
    assert block.shared_expert.act_fn is block.original_activation


@pytest.mark.parametrize("shared", ["absent", "other"])
def test_missing_shared_or_another_activation_owner_is_preserved(create_block, shared):
    block, _, _ = create_block(shared=shared)
    if shared == "absent":
        assert block.shared_expert is None
    else:
        assert type(block.shared_expert.act_fn) is torch.nn.Identity


def test_repeated_activation_does_not_stack_constructor_wrappers(create_block):
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpSparseMoeBlock

    create_block()
    installed = Qwen4ExpSparseMoeBlock.__init__
    create_block()
    assert Qwen4ExpSparseMoeBlock.__init__ is installed
