import functools
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
import weakref

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_qwen_vision_strided_rope as patch


@pytest.mark.parametrize("wrapper", [None, "before", "plain", "after"])
@pytest.mark.parametrize("enabled", [False, True])
def test_compiled_attention_keeps_residual_projection(monkeypatch, wrapper, enabled):
    from vllm_hcu.ops import vision_strided_rotary

    monkeypatch.setenv("VLLM_HCU_VISION_STRIDED_ROPE", str(int(enabled)))
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY", "0")
    monkeypatch.setattr(patch, "_supports", lambda *_: True)

    def rotate(packed, *_):
        qk = packed[:, :, :2304].reshape(-1, 2, 16, 72)
        return qk.transpose(0, 1).contiguous()

    monkeypatch.setattr(vision_strided_rotary, "vision_strided_rotary", rotate)
    # Distinguish residual projection from ordinary projection in the graph.
    monkeypatch.setattr(patch, "_project_with_residual", lambda _, x, r: x + r + 7)

    class Attention(torch.nn.Module):
        def qkv(self, x):
            return x.repeat(1, 1, 3), None

        def attn(self, query, **kwargs):
            return query

        def proj(self, x):
            return x, None

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            return x + 1

    def decorate():
        original = Attention.forward

        def wrapped(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            return original(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                            max_seqlen, sequence_lengths) + 11

        Attention.forward = wrapped if wrapper == "plain" else functools.wraps(original)(wrapped)

    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    if wrapper in ("before", "plain"):
        decorate()
    assert patch.apply_to_module(module)
    if wrapper == "after":
        decorate()
    assert not patch.apply_to_module(module)
    attention = Attention()

    def run(x):
        direct = attention(x, None, None, None, None, None)
        residual = attention._vllm_hcu_vision_attention_with_residual(
            x, None, None, None, None, None, residual=x
        )
        return direct, residual

    x = torch.ones(2, 1, 1152, dtype=torch.bfloat16)
    # A later wrapper delegates to the ordinary optimized attention and
    # retains its own output adjustment before the residual addition.
    direct = x if enabled and wrapper not in ("before", "plain") else x + 1
    if wrapper:
        direct = direct + 11
    residual = x + direct + (7 if enabled and not wrapper else 0)
    torch.testing.assert_close(run(x), (direct, residual))
    compiled = torch.compile(run, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), (direct, residual))


@pytest.mark.parametrize("name", ["forward", "_call_impl"])
def test_compiled_call_guard_tracks_instance_replacement(name):
    from vllm_hcu.patch.worker.op_opt._common import has_vision_call_override

    attention = torch.nn.Identity()

    @torch.compile(backend="eager", fullgraph=True)
    def run(x):
        return x + 7 if has_vision_call_override(attention) else x * 2

    x = torch.ones(1)
    torch.testing.assert_close(run(x), x * 2)
    setattr(attention, name, lambda x: x + 7)
    torch.testing.assert_close(run(x), x + 7)
    delattr(attention, name)
    torch.testing.assert_close(run(x), x * 2)


@pytest.mark.parametrize("override", ["subclass", "instance", "wrapper", "preinstalled", "proxy"])
@pytest.mark.parametrize("enabled", [False, True])
def test_residual_honors_replaced_attention_forward(monkeypatch, override, enabled):
    from types import MethodType

    monkeypatch.setenv("VLLM_HCU_VISION_STRIDED_ROPE", str(int(enabled)))
    monkeypatch.setenv("VLLM_HCU_VISION_NORM_QUANT", "0")
    calls = []

    class Attention(torch.nn.Module):
        qkv = None

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            calls.append("base")
            return x

    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    if override not in ("preinstalled", "proxy"):
        patch.apply_to_module(module)
    previous = Attention.forward

    def custom_forward(self, x, **kwargs):
        calls.append("override")
        return previous(self, x, **kwargs) + 7

    if override == "subclass":
        class CustomAttention(Attention):
            forward = custom_forward

        attention = CustomAttention()
    else:
        attention = Attention()
        if override == "instance":
            attention.forward = MethodType(custom_forward, attention)
        elif override in ("preinstalled", "proxy"):
            # The decorator need not expose a projection for fused norm.
            del Attention.qkv
            Attention.forward = (custom_forward if override == "proxy"
                                 else functools.wraps(previous)(custom_forward))
            patch.apply_to_module(module)
        else:
            Attention.forward = custom_forward

    def normalize(x):
        calls.append("norm")
        return x * 2

    monkeypatch.setattr(patch, "_supports", lambda *_: False)
    x = torch.ones(2, 1, 1152)
    direct = attention(x, cu_seqlens=None, rotary_pos_emb_cos=None,
                       rotary_pos_emb_sin=None, max_seqlen=None, sequence_lengths=None)
    torch.testing.assert_close(direct, x + 7)
    assert calls == ["override", "base"]
    calls.clear()
    out = attention._vllm_hcu_vision_attention_with_residual(
        x, None, None, None, None, None, residual=x, input_norm=normalize
    )
    torch.testing.assert_close(out, x + (x * 2 + 7))
    assert calls == ["norm", "override", "base"]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("change", [
    "pre", "post", "global_pre", "global_post", "instance", "class",
    "__call__", "_call_impl", "_compiled_call_impl",
])
def test_norm_can_customize_current_attention(monkeypatch, enabled, inside, change):
    monkeypatch.setenv("VLLM_HCU_VISION_STRIDED_ROPE", str(int(enabled)))
    monkeypatch.setenv("VLLM_HCU_VISION_NORM_QUANT", str(int(inside)))
    monkeypatch.setattr(patch, "_supports", lambda *_: False)
    calls = []

    class Attention(torch.nn.Module):
        qkv = None

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            calls.append("attention")
            return x

    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    assert patch.apply_to_module(module)
    attention = Attention()
    original = attention.forward

    def shift(value):
        calls.append("shift")
        return value + 7

    def normalize(x):
        calls.append("norm")
        if change == "instance":
            attention.forward = lambda x, **kw: shift(original(x, **kw))
        elif change == "class":
            Attention.forward = lambda self, x, **kw: shift(original(x, **kw))
        elif change == "__call__":
            call = Attention.__call__
            Attention.__call__ = lambda self, *a, **kw: shift(call(self, *a, **kw))
        elif change in ("_call_impl", "_compiled_call_impl"):
            call = attention._call_impl
            setattr(attention, change, lambda *a, **kw: shift(call(*a, **kw)))
        elif change.endswith("pre"):
            register = (torch.nn.modules.module.register_module_forward_pre_hook
                        if change == "global_pre" else attention.register_forward_pre_hook)
            stack.enter_context(register(lambda layer, args: (shift(args[0]),)))
        else:
            register = (torch.nn.modules.module.register_module_forward_hook
                        if change == "global_post" else attention.register_forward_hook)
            stack.enter_context(register(lambda layer, args, out: shift(out)))
        return x

    x = torch.ones(2, 1, 1152, dtype=torch.bfloat16)
    with ExitStack() as stack:
        out = attention._vllm_hcu_vision_attention_with_residual(
            x if inside else normalize(x), None, None, None, None, None,
            residual=x, input_norm=normalize if inside else None,
        )
    assert torch.equal(out, x + x + 7)
    assert calls == (["norm", "shift", "attention"] if change.endswith("pre")
                     else ["norm", "attention", "shift"])


@pytest.mark.parametrize("eligible", [False, True])
def test_output_projection_preserves_bias_rounding_and_fallback(monkeypatch, eligible):
    from vllm_hcu.ops import vision_bias_residual

    calls = []
    raw = torch.tensor([1.0, 128.0, -128.0], dtype=torch.bfloat16)
    bias = torch.tensor([.003, .51, -.51], dtype=torch.bfloat16)
    residual = torch.tensor([-1., -128., 128.], dtype=torch.bfloat16)

    class Projection:
        def __call__(self, x):
            calls.append("original_projection")
            return raw + bias, None

    proj = Projection()
    proj.bias = bias

    def apply(layer, x, bias):
        assert layer is proj and bias is None
        calls.append("original_gemm_without_bias")
        return raw

    def fused(x, b, r):
        assert x is raw and b is bias and r is residual
        calls.append("fused_bias_residual")
        return (x + b) + r

    proj.quant_method = SimpleNamespace(apply=apply)
    monkeypatch.setattr(patch, "_supports_output_residual", lambda *_: eligible)
    monkeypatch.setattr(vision_bias_residual, "vision_bias_residual", fused)
    value = patch._project_with_residual(SimpleNamespace(proj=proj), raw, residual)
    assert torch.equal(value.view(torch.int16), ((raw + bias) + residual).view(torch.int16))
    assert calls == (["original_gemm_without_bias", "fused_bias_residual"] if eligible else ["original_projection"])


@pytest.mark.parametrize("unsupported", [None, "master", "tp", "return_bias", "skip_bias", "hook", "method", "bias_shape", "bias_dtype", "residual_shape"])
def test_projection_guard_is_narrow(monkeypatch, unsupported):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm_hcu.platforms import envs as henvs

    monkeypatch.setattr(henvs, "custom_quantization_gemm_enabled", lambda: unsupported != "master")
    proj = object.__new__(RowParallelLinear)
    torch.nn.Module.__init__(proj)
    proj.tp_size = 2 if unsupported == "tp" else 1
    proj.return_bias = unsupported != "return_bias"
    proj.skip_bias_add = unsupported == "skip_bias"
    if unsupported == "hook":
        proj._forward_hooks[1] = object()
    cls = type("SlimQuantW4A8Int8LinearMethod", (), {"__module__": "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8"})
    proj.quant_method = object() if unsupported == "method" else cls()
    with FakeTensorMode():
        proj.bias = torch.empty(1024 if unsupported == "bias_shape" else 1152, dtype=torch.float32 if unsupported == "bias_dtype" else torch.bfloat16, device="cuda")
        x = torch.empty(8, 1, 1152, dtype=torch.bfloat16, device="cuda")
        residual = torch.empty(4 if unsupported == "residual_shape" else 8, 1, 1152, dtype=torch.bfloat16, device="cuda")
        assert patch._supports_output_residual(SimpleNamespace(proj=proj), x, residual) is (unsupported is None)
        if unsupported is None:
            # The inner attention can register a global hook after entry.
            module = torch.nn.modules.module
            for register in (module.register_module_forward_pre_hook, module.register_module_forward_hook):
                with register(lambda *_: None):
                    assert not patch._supports_output_residual(SimpleNamespace(proj=proj), x, residual)


def test_consumed_qkv_storage_released_before_output_projection(monkeypatch):
    from vllm_hcu.ops import vision_bias_rotary

    monkeypatch.setenv("VLLM_HCU_VISION_STRIDED_ROPE", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY_AUDIT", "0")
    monkeypatch.setattr(patch, "_supports", lambda *_: True)
    monkeypatch.setattr(patch, "_supports_bias_projection", lambda *_: True)
    refs = []

    def rotate(*_):
        qk = torch.zeros(2, 1, 2, 16, 72, dtype=torch.bfloat16)
        v = torch.zeros(1, 2, 16, 72, dtype=torch.bfloat16)
        refs.extend([weakref.ref(qk), weakref.ref(v)])
        return qk, v

    monkeypatch.setattr(vision_bias_rotary, "vision_bias_rotary", rotate)

    class Attention:
        def __init__(self):
            self.qkv = SimpleNamespace(
                bias=torch.zeros(3456, dtype=torch.bfloat16),
                quant_method=SimpleNamespace(apply=lambda *_args, **_kwargs: torch.zeros(2, 1, 3456, dtype=torch.bfloat16)),
            )

        def attn(self, **kwargs):
            assert all(ref() is not None for ref in refs)
            return torch.zeros(1, 2, 16, 72, dtype=torch.bfloat16)

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen, sequence_lengths):
            raise AssertionError("qualified path should be selected")

    def project(attn, context, residual):
        assert len(refs) == 2 and all(ref() is None for ref in refs)
        return residual + context

    monkeypatch.setattr(patch, "_project_with_residual", project)
    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    patch.apply_to_module(module)
    x = torch.zeros(2, 1, 1152, dtype=torch.bfloat16)
    value = Attention()._vllm_hcu_vision_attention_with_residual(x, None, None, None, None, None, residual=x)
    assert torch.equal(value, x)
