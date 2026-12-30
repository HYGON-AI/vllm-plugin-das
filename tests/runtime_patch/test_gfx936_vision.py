# SPDX-License-Identifier: Apache-2.0
"""Dynamic vision tracing must bypass all concrete row lookups."""

import functools
import importlib.util
import sys
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.fixtures.gfx936 import load_provider, stub_fusion_binaries


def _block_provider(monkeypatch):
    vision = load_provider(monkeypatch, "vision")
    # CPU blocks below use Identity in place of both projections and GELU.
    monkeypatch.setattr(vision, "_mlp_types", lambda: (torch.nn.Identity,) * 3)
    return vision


@pytest.mark.parametrize("wrapped", [False, True])
def test_int8_runtime_preserves_entry_and_imported_alias(monkeypatch, wrapped):
    stub_fusion_binaries(monkeypatch)
    vision = load_provider(monkeypatch, "vision")
    monkeypatch.setitem(globals(), "_gfx936_vision_use_prequant", None)

    def apply_int8_linear(input, x_and_scale_quanted=None):
        use_fused_input = False
        return input + int(use_fused_input)

    alias = apply_int8_linear
    module = SimpleNamespace(__name__=__name__, apply_int8_linear=alias)
    if wrapped:
        # A module-level decorator can have no closure at all.
        @functools.wraps(alias)
        def proxy(x, original=alias):
            return original(x) + 7

        module.apply_int8_linear = proxy
    entry = module.apply_int8_linear
    original_code = entry.__code__
    for _ in range(2):
        assert vision._patch_int8_runtime(module) is not wrapped
        assert module.apply_int8_linear is entry
        assert entry(2) == (9 if wrapped else 2)
        assert alias(2) == 2
    if wrapped:
        assert entry.__code__ is original_code
        assert globals()["_gfx936_vision_use_prequant"] is None
        assert not hasattr(entry, "_gfx936_prequant_installed")
    else:
        assert alias.__code__ is not original_code
        assert globals()["_gfx936_vision_use_prequant"] is vision._use_prequant


def test_dynamic_fullgraph_matches_native_block(monkeypatch):
    stub_fusion_binaries(monkeypatch)
    vision = _block_provider(monkeypatch)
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


def test_attention_keeps_same_module_forward_proxy(monkeypatch):
    stub_fusion_binaries(monkeypatch)
    vision = load_provider(monkeypatch, "vision")

    class Attention:
        def forward(self, x):
            return x

    # Same module and name as Core, no closure or __wrapped__ attribute.
    def forward(self, x):
        return x + 7

    Attention.forward = forward
    vision.Vision(None, "")._install_attention(Attention())
    assert Attention.forward is forward and Attention().forward(0) == 7


@pytest.mark.parametrize("wrapper_first", [True, False])
@pytest.mark.parametrize("route", ["wrapper", "fusion", "native"])
def test_attention_preserves_existing_entry_and_fallback(monkeypatch, wrapper_first, route):
    stub_fusion_binaries(monkeypatch)
    vision = _block_provider(monkeypatch)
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


_CUSTOMIZATIONS = [
    (kind, globally) for kind in ("pre", "post", "forward", "_call_impl") for globally in (True, False)
] + [("__call__", True), ("_compiled_call_impl", False)]


def _customize(layer, kind, globally, seen):
    if kind not in ("pre", "post"):
        owner = type(layer) if globally else layer
        original = owner._call_impl if kind == "_compiled_call_impl" else getattr(owner, kind)

        @functools.wraps(original)
        def forward(*args):
            value = original(*args)
            if globally and args[0] is not layer:
                return value
            seen.append(layer)
            return value + 7

        return patch.object(owner, kind, forward)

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
@pytest.mark.parametrize("kind,globally", _CUSTOMIZATIONS + [
    (kind, False) for kind in ("dispatch", "foreign", "class_hip", "flash",
                               "preinstalled_helper", "late_helper", "preprocess", "postprocess")])
def test_rotary_customization(monkeypatch, wrapper_first, globally, kind):
    stub_fusion_binaries(monkeypatch)
    vision = load_provider(monkeypatch, "vision")
    kernels = load_provider(monkeypatch, "vision_kernels")
    monkeypatch.setitem(globals(), "_gfx936_vision_rope", None)
    monkeypatch.setattr(vision, "eager", lambda x: True)
    vendor = ModuleType("flash_attn.ops.triton.rotary")
    exec("def apply_rotary(x): return x", vars(vendor))
    vendor.rotary_kernel = {}
    monkeypatch.setattr("vllm_hcu.patch.worker.op_opt._vision_rotary._native_kernel",
                        lambda module, kernel: kernel is vendor.rotary_kernel)
    original_helper = vendor.apply_rotary
    seen = []

    @functools.wraps(original_helper)
    def decorated(x):
        seen.append(rotary)
        return original_helper(x) + 7

    if kind == "preinstalled_helper":
        vendor.apply_rotary = decorated

    class CustomOp(torch.nn.Module):
        def forward(self, x):
            return self._forward_method(x)

    class ApplyRotaryEmb(CustomOp):
        is_neox_style = True
        enable_fp32_compute = False

        def __init__(self):
            super().__init__()
            self.apply_rotary_emb_flash_attn = vendor.apply_rotary
            self._forward_method = self.forward_hip

        def _pre_process(self, x):
            return x

        def _post_process(self, x):
            return x

        def forward_hip(self, x):
            return self._post_process(self.apply_rotary_emb_flash_attn(self._pre_process(x)))

    monkeypatch.setitem(sys.modules, "vllm.model_executor.custom_op",
                        SimpleNamespace(CustomOp=CustomOp))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.rotary_embedding.common",
                        SimpleNamespace(ApplyRotaryEmb=ApplyRotaryEmb))
    monkeypatch.setitem(sys.modules, vendor.__name__, vendor)
    rotary = ApplyRotaryEmb()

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

    def custom(x):
        seen.append(rotary)
        return x + 7

    with ExitStack() as stack:
        if kind == "preinstalled_helper":
            assert rotary.apply_rotary_emb_flash_attn is decorated
        elif kind == "late_helper":
            stack.enter_context(patch.object(vendor, "apply_rotary", decorated))
            stack.enter_context(patch.object(rotary, "apply_rotary_emb_flash_attn", decorated))
        elif kind in ("preprocess", "postprocess"):
            name = "_pre_process" if kind == "preprocess" else "_post_process"
            stack.enter_context(patch.object(rotary, name, custom))
        elif kind == "class_hip":
            stack.enter_context(patch.object(ApplyRotaryEmb, "forward_hip", lambda self, x: custom(x)))
            stack.enter_context(patch.object(rotary, "_forward_method", rotary.forward_hip))
        elif kind == "foreign":
            other = ApplyRotaryEmb()
            other.apply_rotary_emb_flash_attn = custom
            stack.enter_context(patch.object(rotary, "_forward_method", other.forward_hip))
        elif kind in ("dispatch", "flash"):
            attr = "_forward_method" if kind == "dispatch" else "apply_rotary_emb_flash_attn"
            stack.enter_context(patch.object(rotary, attr, custom))
        else:
            stack.enter_context(_customize(rotary, kind, globally, seen))
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
        assert torch.all(Attention().forward(*args) == 7)
        assert seen == [rotary] and not calls
        seen.clear()
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
        output = Attention().forward(*args)
        assert seen == [rotary] and not calls
        assert torch.all(output == 7)
    if kind == "preinstalled_helper":
        return
    assert torch.all(Attention().forward(*args) == 0)
    assert calls == ["pack"]
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert torch.all(Attention().forward(*args) == 0)
    assert calls == ["pack"]


@pytest.fixture
def unpatched_vision_block(monkeypatch):
    stub_fusion_binaries(monkeypatch)
    vision = _block_provider(monkeypatch)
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

        def forward(self, x, *args, **kwargs):
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    block = Block()
    policy = vision.Policy("vision", SimpleNamespace(observe=lambda *args: None))
    return block, kernels, vision.Vision(policy, "gelu_pytorch_tanh")


@pytest.fixture
def vision_block(unpatched_vision_block):
    block, kernels, hooks = unpatched_vision_block
    hooks.install_vision(block)
    return block, kernels


@pytest.mark.parametrize("rows", [1343, 1344, 5184, 5376])
def test_second_block_with_mlp_proxy(monkeypatch, vision_block, rows):
    first, kernels = vision_block
    block = type(first)()
    inner = block.mlp
    inner.linear_fc1.skip_bias_add = True  # Isolate norm_add from GELU fusion.
    calls = []

    class Proxy(torch.nn.Module):
        def forward(self, x):
            calls.append(x)
            return self.inner(x) + 7

    block.mlp = Proxy()
    block.mlp.inner = inner
    monkeypatch.setattr(kernels, "norm_add_quant", lambda *a: pytest.fail("packed a proxy"))
    x = torch.full((rows, 1, 1152), 3, dtype=torch.bfloat16)
    for enabled in ("0", "1"):
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", enabled)
        calls.clear()
        out = block(x, None, None, None, None, None)
        assert len(calls) == 1 and torch.equal(calls[0], block.norm2(x))
        assert torch.equal(out, x + 7)


def test_attention_hook_replaces_mlp_before_packing(vision_block):
    block, _ = vision_block
    calls = []

    class ProxyMeta(type):
        __hash__ = None  # Even a type lookup in a dispatch dict is unsafe.

    class Proxy(torch.nn.Module, metaclass=ProxyMeta):
        @property
        def linear_fc1(self):
            pytest.fail("inspected an opaque proxy")

        def forward(self, x):
            calls.append("mlp")
            return x + 7

    def replace_mlp(*args):
        calls.append("attention")
        block.mlp = Proxy()

    x = torch.full((1344, 1, 1152), 3, dtype=torch.bfloat16)
    with block.attn.register_forward_hook(replace_mlp):
        assert torch.equal(block(x, None, None, None, None, None), x + 7)
    assert calls == ["attention", "mlp"]


@pytest.mark.parametrize("rows", [1343, 1344, 5184, 5376])
@pytest.mark.parametrize("change", ["no_bias", "no_weight", "replace", "drop_bias", "drop_weight",
                                    "reshape", "fp32", "strided", "negative"])
def test_norm_add_uses_current_affine_parameters(monkeypatch, vision_block, rows, change):
    block, kernels = vision_block
    block.mlp.linear_fc1.skip_bias_add = True  # Isolate norm_add from GELU.
    monkeypatch.setattr(kernels, "norm_add_quant", lambda *a: pytest.fail("unsafe norm operands"))
    x = torch.randn(rows, 1, 1152, dtype=torch.bfloat16)
    calls = []

    def update_norm(*args):
        calls.append("attention")
        if change == "replace":
            block.norm2 = torch.nn.LayerNorm(1152, bias=False).bfloat16()
        elif change == "drop_bias":
            block.norm2.bias = None
        elif change == "drop_weight":
            block.norm2.weight = None
        elif change == "reshape":
            block.norm2 = torch.nn.LayerNorm((1, 1152)).bfloat16()
        elif change == "fp32":
            block.norm2.float()
        elif change == "strided":
            block.norm2.weight = torch.nn.Parameter(torch.ones(2304, dtype=x.dtype)[::2])
        elif change == "negative":
            block.norm2.weight = torch.nn.Parameter(block.norm2.weight._neg_view())
        return torch.ones_like(x)

    with block.attn.register_forward_hook(update_norm):
        for enabled in ("0", "1"):
            monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", enabled)
            block.norm2 = torch.nn.LayerNorm(1152).bfloat16()
            if change in ("no_weight", "no_bias"):
                setattr(block.norm2, change[3:], None)
            calls.clear()
            out = block(x, None, None, None, None, None)
            assert calls == ["attention"]
            residual = x + 1
            assert torch.equal(out, residual + block.norm2(residual))


@pytest.mark.parametrize("change", ["stride", "negative", "shape", "projection", "dense"])
def test_gelu_checks_raw_operands(monkeypatch, unpatched_vision_block, change):
    block, kernels, hooks = unpatched_vision_block
    vision = sys.modules[type(hooks).__module__]
    hooks.install_vision(block)
    fc1 = block.mlp.linear_fc1
    x = torch.zeros(1344, 1, 4304, dtype=torch.bfloat16)
    if change == "stride":
        fc1.bias = torch.tensor([0., 7.], dtype=x.dtype).repeat(4304)[::2]
    elif change == "negative":
        fc1.bias = torch._neg_view(fc1.bias)
    elif change == "shape":
        fc1.bias = fc1.bias[None]
    projected = torch._neg_view(x) if change == "projection" else x
    monkeypatch.setattr(vision, "_linear", lambda layer, x, *a, **kw: projected if layer is fc1 else x)
    pack = Mock(return_value=(x, None))
    monkeypatch.setattr(kernels, "gelu_quant", pack)
    assert torch.equal(block.mlp(x), x)
    assert pack.call_count == int(change == "dense")


def test_gelu_table_tracks_approximation(monkeypatch):
    stub_fusion_binaries(monkeypatch)
    kernels = load_provider(monkeypatch, "vision_kernels")
    launch = Mock()
    monkeypatch.setattr(kernels, "_bias_gelu_int8", {(1,): launch})
    monkeypatch.setattr(kernels, "triton", SimpleNamespace(
        cdiv=lambda m, r: m // r, next_power_of_2=lambda n: n))
    cfg = dict(rows=1, table=True, warps=4, fma=False)
    x = torch.tensor([[2.078125]], dtype=torch.bfloat16)
    activation = torch.nn.GELU()
    tables = {}
    for mode in ("tanh", "none", "tanh", "none"):
        activation.approximate = mode
        kernels.gelu_quant(x, torch.zeros_like(x), activation, cfg)
        args = launch.call_args.args
        table = args[2]
        assert args[10] is (mode == "none")
        assert torch.equal(table[x.view(torch.int16).long()], activation(x))
        assert table is tables.setdefault(mode, table)


@pytest.mark.parametrize("wrapper", ["alone", "under_residual", "over_residual",
                                     "plain", "plain_under_residual", None])
def test_block_wrapper_before_gfx936(monkeypatch, unpatched_vision_block, wrapper):
    block, kernels, hooks = unpatched_vision_block
    block.mlp.linear_fc1.skip_bias_add = True
    cls = type(block)
    calls = []

    def wrap(original):
        def forward(self, x, **kwargs):
            calls.append("wrapper")
            return original(self, x, **kwargs) + 7

        return forward if wrapper.startswith("plain") else functools.wraps(original)(forward)

    if wrapper in ("alone", "under_residual", "plain", "plain_under_residual"):
        cls.forward = wrap(cls.forward)
    if wrapper not in ("alone", "plain"):
        original = cls.forward

        @functools.wraps(original)
        def residual(*args, **kwargs):
            return original(*args, **kwargs)

        cls._vllm_hcu_original_vision_block_forward = original
        cls._vllm_hcu_vision_block_entry = cls.forward = residual
    if wrapper == "over_residual":
        cls.forward = wrap(cls.forward)

    def pack(*args):
        calls.append("pack")
        raise kernels.BinaryUnavailable()

    monkeypatch.setattr(kernels, "norm_add_quant", pack)
    hooks.install_vision(block)
    x = torch.zeros(1344, 1, 1152, dtype=torch.bfloat16)
    result = block(x, cu_seqlens=None, rotary_pos_emb_cos=None, rotary_pos_emb_sin=None,
                   max_seqlen=None, sequence_lengths=None)
    assert torch.all(result == (7 if wrapper else 0))
    assert calls == ["wrapper" if wrapper else "pack"]


@pytest.mark.parametrize("target", ["linear_fc1", "linear_fc2", "act_fn"])
def test_custom_mlp_child_type_before_install(monkeypatch, unpatched_vision_block, target):
    block, kernels, hooks = unpatched_vision_block

    class Shifted(torch.nn.Identity):
        def forward(self, x):
            return super().forward(x) + 7

    custom = Shifted()
    if target == "linear_fc1":
        custom.skip_bias_add = False
        custom.bias = block.mlp.linear_fc1.bias
    custom.return_bias = False
    setattr(block.mlp, target, custom)
    monkeypatch.setattr(kernels, "norm_add_quant", lambda *a: pytest.fail("bypassed child subclass"))
    x = torch.zeros(1344, 1, 1152, dtype=torch.bfloat16)
    hooks.install_vision(block)
    assert torch.all(block(x, None, None, None, None, None) == 7)
    assert torch.all(block.mlp(x) == 7)


@pytest.mark.parametrize("target", ["norm2", "act_fn", "linear_fc1", "linear_fc2"])
def test_plain_child_proxy_before_install(monkeypatch, unpatched_vision_block, target):
    block, kernels, hooks = unpatched_vision_block
    layer = block.norm2 if target == "norm2" else getattr(block.mlp, target)
    original = type(layer).forward

    def proxy(self, x):
        return original(self, x) + (7 if self is layer else 0)

    if target == "norm2":
        block.mlp.linear_fc1.skip_bias_add = True
    monkeypatch.setattr(type(layer), "forward", proxy)
    monkeypatch.setattr(kernels, "norm_add_quant", lambda *a: pytest.fail("bypassed child proxy"))
    hooks.install_vision(block)
    x = torch.zeros(1344, 1, 1152, dtype=torch.bfloat16)
    assert torch.all(block(x, None, None, None, None, None) == 7)


def test_restored_mlp_proxy_keeps_control(monkeypatch, unpatched_vision_block):
    block, kernels, hooks = unpatched_vision_block
    cls = type(block.mlp)

    def proxy(self, x):
        return x + 7

    cls.forward = proxy
    monkeypatch.setattr(kernels, "norm_add_quant", lambda *a: pytest.fail("bypassed MLP proxy"))
    hooks.install_vision(block)
    x = torch.zeros(1344, 1, 1152, dtype=torch.bfloat16)
    assert torch.all(block(x, None, None, None, None, None) == 7)
    cls.forward = proxy
    assert torch.all(block(x, None, None, None, None, None) == 7)


@pytest.fixture
def gelu_callback(monkeypatch):
    # Keep the real GELU callback isolated from vLLM and native operators.
    monkeypatch.setitem(sys.modules, "vllm.logger", SimpleNamespace(init_logger=Mock()))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", SimpleNamespace(
        ColumnParallelLinear=torch.nn.Identity, RowParallelLinear=torch.nn.Identity,
    ))
    spec = importlib.util.find_spec("vllm_hcu.patch.worker.op_opt.patch_qwen3_vision_gelu_quant")
    gelu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gelu)
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_GELU_QUANT", "0")
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_PADDING", "0")
    return gelu


@pytest.mark.parametrize("order,enabled", [
    ("gelu", False), ("gelu", True), ("gfx", False),
    ("gelu-gfx", False), ("gelu-gfx", True), ("gfx-gelu", False), ("gfx-gelu", True),
])
@pytest.mark.parametrize("decorated", [False, True])
def test_mlp_preserves_hook_arguments(
    monkeypatch, unpatched_vision_block, gelu_callback, order, enabled, decorated,
):
    block, kernels, hooks = unpatched_vision_block
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_QUANT", str(int(enabled)))
    monkeypatch.setattr(kernels, "norm_add_quant", lambda *a: pytest.fail("bypassed MLP hook"))
    module = ModuleType(gelu_callback.TARGET_MODULE)
    module.Qwen3_VisionMLP = cls = type(block.mlp)
    native = cls.forward
    calls = []

    def wrapped(self, x, offset=0, *, gain=0):
        calls.append((offset, gain))
        return native(self, x) + offset + gain

    def inject_gain(layer, args, kwargs):
        return args, dict(kwargs, gain=7)

    cls.forward = functools.wraps(native)(wrapped) if decorated else wrapped
    x = torch.zeros(1344, 1, 1152, dtype=torch.bfloat16)
    with block.mlp.register_forward_pre_hook(inject_gain, with_kwargs=True):
        assert torch.all(block.mlp(x) == 7)
        for provider in order.split("-"):
            if provider == "gelu":
                assert gelu_callback.apply_to_module(module)
                assert not gelu_callback.apply_to_module(module)
            else:
                hooks.install_vision(block)

        assert torch.all(block(x, None, None, None, None, None) == 7)
        assert torch.all(block.mlp(x, 3) == 10)
        assert torch.all(block.mlp(x=x) == 7)
        if order == "gelu-gfx" and enabled and decorated:
            compiled = torch.compile(block.mlp, backend="eager", fullgraph=True)
            assert torch.all(compiled(x, 3) == 10)
            assert calls.pop() == (3, 7)
    assert torch.all(block.mlp(x, 2, gain=5) == 7)
    assert calls == [(0, 7), (0, 7), (3, 7), (0, 7), (2, 5)]


@pytest.mark.parametrize("custom", [None, "decorated", "wraps_native", "plain"])
@pytest.mark.parametrize("enabled", [False, True])
def test_existing_gelu_patch_and_later_decorator(
    monkeypatch, unpatched_vision_block, gelu_callback, custom, enabled,
):
    gelu = gelu_callback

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

        def wrapped(self, x, *, gain=7):
            calls.append("custom")
            return installed(self, x) + gain

        if custom != "plain":
            functools.update_wrapper(wrapped, native if custom == "wraps_native" else installed)
        cls.forward = wrapped
    hooks.install_vision(block)
    x = torch.zeros((1344, 1, 1152), dtype=torch.bfloat16)
    result = block(x, None, None, None, None, None)
    assert torch.all(result == (7 if custom else 0))
    assert calls == ["custom" if custom else "norm"] + (["gelu"] if enabled else [])
    if custom:
        assert torch.all(block.mlp(x, gain=9) == 9)


@pytest.mark.parametrize("target", ["norm2", "mlp", "linear_fc1", "linear_fc2", "act_fn"])
@pytest.mark.parametrize("kind,globally", _CUSTOMIZATIONS)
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


@pytest.mark.parametrize("target", ["linear_fc1", "linear_fc2"])
@pytest.mark.parametrize("reason", ["no_method", "missing_capability", "declined", "changed"])
def test_packed_linear_requires_method_support(monkeypatch, unpatched_vision_block, target, reason):
    block, kernels, hooks = unpatched_vision_block
    # Reload the provider to exercise the actual admission and consumption
    # logic, which the customization fixture replaces with sentinels.
    vision = _block_provider(monkeypatch)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(vision, "eager", lambda x: True)
    monkeypatch.setattr(vision.Vision, "_install_attention", lambda *args: None)
    consumed = []

    def apply(layer, x, bias, *, x_and_scale_quanted):
        assert vision._use_prequant(x, x_and_scale_quanted)
        consumed.append(layer)
        value = x_and_scale_quanted[0]
        if layer is fc1 and bias is None:
            return torch.nn.functional.pad(value, (0, 4304 - 1152))
        return value[..., :1152]

    fc1, fc2 = block.mlp.linear_fc1, block.mlp.linear_fc2
    fc2.bias = None
    capable = SimpleNamespace(supports_quanted_inputs=lambda: True, apply=apply)
    for layer in (fc1, fc2):
        layer.tp_size, layer.skip_bias_add = 1, False
        layer.weight = torch.ones(1, dtype=torch.int8)
        layer.scheme = SimpleNamespace(supports_quanted_inputs=lambda: True)
        layer.quant_method = capable
    monkeypatch.setattr(
        kernels, "norm_add_quant", lambda x, a, *_: (x + a, (block.norm2(x + a), None))
    )
    monkeypatch.setattr(kernels, "gelu_quant", lambda x, *_: (x, None))
    vision.Vision(hooks.policy, hooks.activation_name).install_vision(block)
    x = torch.randn(1344, 1, 1152, dtype=torch.bfloat16)
    expected = x + block.norm2(x)

    # A legacy method only accepts the three positional arguments.
    legacy = SimpleNamespace(apply=lambda layer, value, bias: value)
    if reason == "declined":
        legacy.supports_quanted_inputs = lambda: False
    layer = getattr(block.mlp, target)
    if reason == "changed":
        def pack(x, a, *_):
            layer.quant_method = legacy
            return x + a, (block.norm2(x + a), None)

        with patch.object(kernels, "norm_add_quant", pack):
            torch.testing.assert_close(block(x, None, None, None, None, None), expected)
        assert consumed == ([] if layer is fc1 else [fc1])
        return
    layer.quant_method = None if reason == "no_method" else legacy
    torch.testing.assert_close(block(x, None, None, None, None, None), expected)
    assert consumed == ([] if layer is fc1 else [fc1])

    layer.quant_method = capable
    consumed.clear()
    torch.testing.assert_close(block(x, None, None, None, None, None), expected)
    assert consumed == [fc1, fc2]
