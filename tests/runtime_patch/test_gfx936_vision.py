# SPDX-License-Identifier: Apache-2.0
"""Dynamic vision tracing must bypass all concrete row lookups."""

import functools
import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.fixtures.gfx936 import load_provider, stub_fusion_binaries


def test_dynamic_fullgraph_matches_native_block(monkeypatch):
    stub_fusion_binaries(monkeypatch)
    vision = load_provider(monkeypatch, "vision")
    lookups = []

    class Policy:
        def config(self, kind, rows):
            # Match the real lookup operations that fail on symbolic rows.
            lookups.append((kind, str(rows), (rows - 1).bit_length()))
            return None

    class Attention(torch.nn.Module):
        apply_rotary_emb = None

        def forward(self, x, rotary_pos_emb_cos, rotary_pos_emb_sin):
            if rotary_pos_emb_cos is not None:
                qk_reshaped = x
                q, k, v = qk_reshaped, rotary_pos_emb_cos, rotary_pos_emb_sin
            return q + k - v

    class MLP(torch.nn.Module):
        linear_fc1 = linear_fc2 = None

        def forward(self, x):
            return x * 2

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn, self.mlp = Attention(), MLP()

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            return self.mlp(self.attn(x, rotary_pos_emb_cos, rotary_pos_emb_sin))

    block = Block()
    # The attention rewriter adds its helper to the original function's globals.
    monkeypatch.setattr(sys.modules[__name__], "_gfx936_vision_rope", None, raising=False)
    hooks = vision.Vision(Policy(), "gelu_pytorch_tanh")
    hooks.install_vision(block)
    compiled = torch.compile(block, backend="eager", fullgraph=True, dynamic=True)
    for rows in (1344, 5184, 5376):
        x = torch.randn(rows, 1, 1152, dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(x, 0)
        args = (x, None, 1.0, 0.5, None, None)
        expected = (x + 1.0 - 0.5) * 2
        lookups.clear()
        torch.testing.assert_close(block(*args), expected, rtol=0, atol=0)
        assert [kind for kind, *_ in lookups] == ["norm_add", "rope"]
        lookups.clear()
        torch.testing.assert_close(compiled(*args), expected, rtol=0, atol=0)
        assert not lookups


@pytest.mark.parametrize("wrapper_first", [True, False])
@pytest.mark.parametrize("route", ["wrapper", "fusion", "native"])
def test_attention_preserves_existing_entry_and_fallback(monkeypatch, wrapper_first, route):
    stub_fusion_binaries(monkeypatch)
    vision = load_provider(monkeypatch, "vision")
    monkeypatch.setattr(sys.modules[__name__], "_gfx936_vision_rope", None, raising=False)

    class Attention:
        def forward(self, x, rotary_pos_emb_cos, rotary_pos_emb_sin):
            if rotary_pos_emb_cos is not None:
                qk_reshaped = x
                q, k, v = qk_reshaped, rotary_pos_emb_cos, rotary_pos_emb_sin
            return q + k + v

    class MLP:
        def forward(self, x):
            return x

    class Block:
        def forward(self, *args):
            return self.attn.forward(*args)

    block = Block()
    block.attn, block.mlp = Attention(), MLP()
    calls = []

    def install_wrapper():
        original = Attention.forward
        if getattr(original, "_wrapped_attention", False):
            return False

        @functools.wraps(original)
        def forward(*args):
            calls.append("wrapper")
            if route == "wrapper":
                return 100
            return original(*args)

        forward._wrapped_attention = True
        Attention.forward = forward
        return True

    def rope(*args):
        calls.append("fusion")
        return (10, 20, 30) if route == "fusion" else None

    hooks = vision.Vision(None, "")
    monkeypatch.setattr(hooks, "vision_rope", rope)
    if wrapper_first:
        assert install_wrapper()
    entry = Attention.forward
    hooks.install_vision(block)
    assert Attention.forward is entry
    if not wrapper_first:
        assert install_wrapper()
    installed = (Attention.forward, MLP.forward, Block.forward)
    hooks.install_vision(block)
    vision.Vision(None, "").install_vision(block)
    assert not install_wrapper()
    assert (Attention.forward, MLP.forward, Block.forward) == installed
    assert block.attn.forward(1, 2, 3) == {"wrapper": 100, "fusion": 60, "native": 6}[route]
    assert calls == (["wrapper"] if route == "wrapper" else ["wrapper", "fusion"])


def _customize(layer, kind, globally, seen):
    if kind == "forward":
        owner = type(layer) if globally else layer
        original = owner.forward

        @functools.wraps(original)
        def forward(*args):
            value = original(*args)
            if globally and args[0] is not layer:
                return value
            seen.append(layer)
            return value + 7

        return patch.object(owner, "forward", forward)

    pre = kind == "pre"

    def hook(module, inputs, *outputs):
        if module is layer:
            seen.append(module)
            return (inputs[0] + 7,) if pre else outputs[0] + 7

    if globally:
        api = torch.nn.modules.module
        register = api.register_module_forward_pre_hook if pre else api.register_module_forward_hook
    else:
        register = layer.register_forward_pre_hook if pre else layer.register_forward_hook
    return register(hook)


@pytest.mark.parametrize("wrapper_first", [True, False])
@pytest.mark.parametrize("globally", [True, False])
@pytest.mark.parametrize("kind", ["pre", "post", "forward"])
def test_rotary_customization_after_install(monkeypatch, wrapper_first, globally, kind):
    stub_fusion_binaries(monkeypatch)
    vision = load_provider(monkeypatch, "vision")
    kernels = load_provider(monkeypatch, "vision_kernels")
    monkeypatch.setitem(globals(), "_gfx936_vision_rope", None)
    monkeypatch.setattr(vision, "eager", lambda x: True)
    rotary = torch.nn.Identity()
    rotary.is_neox_style = True
    rotary.enable_fp32_compute = False
    rotary.apply_rotary_emb_flash_attn = object()

    class Attention:
        apply_rotary_emb = rotary

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            if rotary_pos_emb_cos is not None:
                qk_reshaped = x[..., :1152]
                q = self.apply_rotary_emb(qk_reshaped)
            return q

    def wrap():
        original = Attention.forward

        @functools.wraps(original)
        def forward(*args):
            # A strided-RoPE wrapper can decline and call its captured entry.
            return original(*args)

        Attention.forward = forward

    calls = []

    def pack(x, *args):
        calls.append("pack")
        return x.chunk(3, dim=-1)

    monkeypatch.setattr(kernels, "rope_pack", pack)
    policy = vision.Policy("vision", SimpleNamespace(observe=lambda *args: None))
    hooks = vision.Vision(policy, "")
    if wrapper_first:
        wrap()
    hooks._install_attention(Attention())
    if not wrapper_first:
        wrap()
    x = torch.zeros((1344, 1, 3456), dtype=torch.bfloat16)
    cos = torch.zeros((1344, 36), dtype=x.dtype)
    args = x, None, cos, cos, None, None
    seen = []
    with _customize(rotary, kind, globally, seen):
        output = Attention().forward(*args)
        assert seen == [rotary] and not calls
        assert torch.all(output == 7)
    assert torch.all(Attention().forward(*args) == 0)
    assert calls == ["pack"]
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert torch.all(Attention().forward(*args) == 0)
    assert calls == ["pack"]


@pytest.fixture
def unpatched_vision_block(monkeypatch):
    stub_fusion_binaries(monkeypatch)
    vision = load_provider(monkeypatch, "vision")
    kernels = load_provider(monkeypatch, "vision_kernels")
    monkeypatch.setattr(vision, "eager", lambda x: True)
    monkeypatch.setattr(vision, "_supports_packed", lambda layer: True)
    monkeypatch.setattr(vision, "_linear", lambda *a, **kw: pytest.fail("bypassed MLP"))
    monkeypatch.setattr(vision.Vision, "_install_attention", lambda *args: None)

    class Attention(torch.nn.Module):
        def forward(self, x, **kwargs):
            return torch.zeros_like(x)

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_fc1 = torch.nn.Identity()
            self.linear_fc1.skip_bias_add = False
            self.linear_fc1.return_bias = False
            self.linear_fc1.bias = torch.zeros(4304, dtype=torch.bfloat16)
            self.linear_fc2 = torch.nn.Identity()
            self.linear_fc2.return_bias = False
            self.act_fn = torch.nn.Identity()

        def forward(self, x):
            return self.linear_fc2(self.act_fn(self.linear_fc1(x)))

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1, self.norm2 = torch.nn.Identity(), torch.nn.LayerNorm(1152).bfloat16()
            self.attn, self.mlp = Attention(), MLP()

        def forward(self, x, *args):
            return x + self.mlp(self.norm2(x))

    block = Block()
    policy = vision.Policy("vision", SimpleNamespace(observe=lambda *args: None))
    return block, kernels, vision.Vision(policy, "gelu_pytorch_tanh")


@pytest.fixture
def vision_block(unpatched_vision_block):
    block, kernels, hooks = unpatched_vision_block
    hooks.install_vision(block)
    return block, kernels


@pytest.mark.parametrize("custom", [None, "decorated", "wraps_native", "plain"])
@pytest.mark.parametrize("enabled", [False, True])
def test_existing_gelu_patch_and_later_decorator(monkeypatch, unpatched_vision_block, custom, enabled):
    # Keep the real GELU callback isolated from vLLM and native operators.
    monkeypatch.setitem(sys.modules, "vllm.logger", SimpleNamespace(init_logger=Mock()))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", SimpleNamespace(
        ColumnParallelLinear=torch.nn.Identity, RowParallelLinear=torch.nn.Identity,
    ))
    spec = importlib.util.find_spec("vllm_hcu.patch.worker.op_opt.patch_qwen3_vision_gelu_quant")
    gelu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gelu)

    block, kernels, hooks = unpatched_vision_block
    calls = []

    def pack(*args):
        calls.append("norm")
        raise kernels.BinaryUnavailable()

    def quantize(x):
        calls.append("gelu")
        return x, None

    monkeypatch.setattr(kernels, "norm_add_quant", pack)
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_QUANT", str(int(enabled)))
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_GELU_QUANT", "0")
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_PADDING", "0")
    monkeypatch.setitem(sys.modules, "vllm_hcu.ops.gelu_quant", SimpleNamespace(gelu_quant_int8=quantize))
    monkeypatch.setattr(gelu, "_supports_fusion", lambda *_: True)
    block.mlp.linear_fc1.skip_bias_add = True
    block.mlp.linear_fc2._forward_with_hcu_quanted = lambda x, pair: pair[0]
    target = ModuleType(gelu.TARGET_MODULE)
    target.Qwen3_VisionMLP = cls = type(block.mlp)
    native = cls.forward
    assert gelu.apply_to_module(target)
    if custom:
        installed = cls.forward

        def wrapped(self, x):
            calls.append("custom")
            return installed(self, x) + 7

        if custom != "plain":
            functools.update_wrapper(wrapped, native if custom == "wraps_native" else installed)
        cls.forward = wrapped
    hooks.install_vision(block)
    x = torch.zeros((1344, 1, 1152), dtype=torch.bfloat16)
    result = block(x, None, None, None, None, None)
    assert torch.all(result == (7 if custom else 0))
    assert calls == ["custom" if custom else "norm"] + (["gelu"] if enabled else [])


@pytest.mark.parametrize("globally", [True, False])
@pytest.mark.parametrize("target", ["norm2", "mlp", "linear_fc1", "linear_fc2", "act_fn"])
@pytest.mark.parametrize("kind", ["pre", "post", "forward"])
def test_norm_and_mlp_preserve_customizations(monkeypatch, vision_block, target, kind, globally):
    block, kernels = vision_block
    if target == "norm2":
        # A norm hook does not preclude the subsequent independent GELU path.
        block.mlp.linear_fc1.skip_bias_add = True
    layer = getattr(block if target in ("norm2", "mlp") else block.mlp, target)
    packed = []

    def pack(*args):
        packed.append(True)
        raise kernels.BinaryUnavailable()

    monkeypatch.setattr(kernels, "norm_add_quant", pack)
    x = torch.zeros((1344, 1, 1152), dtype=torch.bfloat16)
    seen = []
    with _customize(layer, kind, globally, seen):
        result = block(x, None, None, None, None, None)
        assert seen == [layer] and not packed
        assert torch.all(result == (0 if target == "norm2" and kind == "pre" else 7))
        if target != "norm2":
            assert torch.all(block.mlp(x) == 7)
            assert seen == [layer, layer]
    block.mlp.linear_fc1.skip_bias_add = True
    torch.testing.assert_close(block(x, None, None, None, None, None), x)
    assert packed == [True]


def test_late_fc1_hook_discards_packed_residual(monkeypatch, vision_block):
    block, kernels = vision_block
    seen, handles = [], []

    def pack(x, attention, *args):
        handles.append(_customize(block.mlp.linear_fc1, "post", False, seen))
        return x + attention, object()

    monkeypatch.setattr(kernels, "norm_add_quant", pack)
    x = torch.full((1344, 1, 1152), 3, dtype=torch.bfloat16)
    try:
        output = block(x, None, None, None, None, None)
        assert seen == [block.mlp.linear_fc1]
        torch.testing.assert_close(output, x + block.norm2(x) + 7, rtol=0, atol=0)
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("missing", ["library", "symbol"])
def test_hip_norm_unavailable_uses_native_block(monkeypatch, vision_block, missing, caplog):
    block, kernels = vision_block
    attempted = []

    def load(path):
        attempted.append(path)
        if missing == "library":
            raise OSError("missing library")
        return SimpleNamespace()

    monkeypatch.setattr(kernels.ctypes, "CDLL", load)
    # Isolate norm fallback from the independent GELU fusion.
    block.mlp.linear_fc1.skip_bias_add = True
    x = torch.randn((5184, 1, 1152), dtype=torch.bfloat16)
    for _ in range(3):
        actual = block(x, None, None, None, None, None)
        torch.testing.assert_close(actual, x + block.norm2(x), rtol=0, atol=0)
    assert attempted == [str(kernels._NORM_LIBRARY)]
    assert caplog.text.count("Skipping gfx936 HIP LayerNorm") == 1


def test_master_off_after_install_uses_native_norm_mlp_and_int8(monkeypatch, vision_block):
    from vllm_hcu.gfx936_fusions import vision

    block, kernels = vision_block
    monkeypatch.setattr(kernels, "norm_add_quant", lambda *a: pytest.fail("fused norm"))
    x = torch.randn(1344, 1, 1152, dtype=torch.bfloat16)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    torch.testing.assert_close(block(x, None, None, None, None, None), x + block.norm2(x))
    assert block.mlp(x) is x
    packed = object()
    context = [x, packed, False]
    token = vision._PREQUANT.set(context)
    try:
        assert not vision._use_prequant(x, packed)
        assert not context[2]
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
        assert vision._use_prequant(x, packed)
    finally:
        vision._PREQUANT.reset(token)


def test_master_off_after_norm_discards_packed_residual(monkeypatch, vision_block):
    block, kernels = vision_block

    def pack(x, attention, *args):
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
        return x + attention, object()

    monkeypatch.setattr(kernels, "norm_add_quant", pack)
    x = torch.randn(1344, 1, 1152, dtype=torch.bfloat16)
    actual = block(x, None, None, None, None, None)
    torch.testing.assert_close(actual, x + block.norm2(x))
