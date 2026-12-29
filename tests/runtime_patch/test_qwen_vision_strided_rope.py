import functools
import sys
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import patch as mock_patch

import pytest
import torch

from vllm_hcu.ops import vision_strided_rotary as rotary_op
from vllm_hcu.patch.worker.op_opt import patch_qwen_vision_strided_rope as patch


def _stub_rotary(monkeypatch):
    # Dispatch checks callable identity and kernel indexing without launching.
    rotary = ModuleType("flash_attn.ops.triton.rotary")
    exec("def apply_rotary(x, *args, **kwargs): return x", vars(rotary))

    class Kernel:
        def __getitem__(self, grid):
            pytest.fail("dispatch tests must not launch FlashAttention")

    rotary.rotary_kernel = Kernel()
    monkeypatch.setattr("vllm_hcu.patch.worker.op_opt._vision_rotary._native_kernel",
                        lambda module, kernel: type(kernel) is Kernel)
    monkeypatch.setitem(sys.modules, rotary.__name__, rotary)
    return rotary


@pytest.mark.parametrize(
    "unsupported",
    [
        None,
        "master",
        "package",
        "submodule",
        "binary",
        "apply_rotary",
        "decorated_helper",
        "plain_helper",
        "rotary_kernel",
        "inactive",
        "tp",
        "heads",
        "dim",
        "rope_style",
        "fp32",
        "rope_dispatch",
        "rope_hook",
        "qkv_hook",
        "qkv_proxy",
        "dispatcher_proxy",
        "batch",
        "dtype",
        "cos_none",
        "cos_dtype",
        "cos_shape",
    ],
)
def test_strict_guard_preserves_unqualified_paths(monkeypatch, unsupported):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    from vllm_hcu.platforms import envs as henvs

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if unsupported == "master" else "1")
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_CUSTOM_OPS", unsupported != "master")
    monkeypatch.setattr(torch.version, "hip", "qualified-test")
    qkv = object.__new__(QKVParallelLinear)
    torch.nn.Module.__init__(qkv)
    qkv.tp_size = 1
    proj = object.__new__(RowParallelLinear)
    torch.nn.Module.__init__(proj)
    proj.tp_size = 1
    rope = object.__new__(ApplyRotaryEmb)
    torch.nn.Module.__init__(rope)
    rope.is_neox_style = unsupported != "rope_style"
    rope.enable_fp32_compute = unsupported == "fp32"
    rotary = _stub_rotary(monkeypatch)
    if unsupported in ("decorated_helper", "plain_helper"):
        original = rotary.apply_rotary

        def proxy(x, *args, **kwargs):
            return original(x, *args, **kwargs) + 7

        if unsupported == "decorated_helper":
            functools.update_wrapper(proxy, original)
        rotary.apply_rotary = proxy
    rope.apply_rotary_emb_flash_attn = rotary.apply_rotary
    rope._forward_method = MethodType(
        ApplyRotaryEmb.forward_native
        if unsupported == "rope_dispatch"
        else ApplyRotaryEmb.forward_hip,
        rope,
    )
    if unsupported == "rope_hook":
        rope._forward_hooks[1] = object()
    if unsupported == "qkv_hook":
        qkv._forward_hooks[1] = object()
    if unsupported in ("qkv_proxy", "dispatcher_proxy"):
        from vllm.model_executor.custom_op import CustomOp

        owner = QKVParallelLinear if unsupported == "qkv_proxy" else CustomOp
        original = owner.forward
        monkeypatch.setattr(owner, "forward", lambda *a, **kw: original(*a, **kw) + 7)
    calls = []

    class Attention(SimpleNamespace):
        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            calls.append(x)
            return original_output

    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    monkeypatch.setenv("VLLM_HCU_VISION_STRIDED_ROPE", "1")

    def import_rotary(name):
        assert name == rotary.__name__
        if unsupported == "master":
            pytest.fail("master-disabled patch imported rotary")
        if unsupported == "package":
            raise ModuleNotFoundError(name="flash_attn")
        if unsupported == "binary":
            raise OSError("missing FlashAttention shared library")
        return rotary

    monkeypatch.setattr("vllm_hcu.patch.worker.op_opt._vision_rotary.import_module", import_rotary)
    assert patch.apply_to_module(module)
    original_output = torch.tensor([2.0])
    residual = torch.tensor([3.0])
    attention = Attention(
        qkv=qkv,
        proj=proj,
        apply_rotary_emb=rope,
        tp_size=2 if unsupported == "tp" else 1,
        num_attention_heads_per_partition=8 if unsupported == "heads" else 16,
        hidden_size_per_attention_head=64 if unsupported == "dim" else 72,
    )
    with FakeTensorMode():
        x = torch.empty(
            8,
            2 if unsupported == "batch" else 1,
            1152,
            device="cuda",
            dtype=torch.float32 if unsupported == "dtype" else torch.bfloat16,
        )
        cos = torch.empty(
            8,
            18 if unsupported == "cos_shape" else 36,
            device="cuda",
            dtype=torch.float32 if unsupported == "cos_dtype" else torch.bfloat16,
        )
        sin = torch.empty(8, 36, device="cuda", dtype=torch.bfloat16)
        target = rotary.__name__
        if unsupported == "inactive":
            rope.apply_rotary_emb_flash_attn = None
        if unsupported in ("apply_rotary", "rotary_kernel"):
            monkeypatch.delattr(rotary, unsupported)
        if unsupported == "submodule":
            monkeypatch.delitem(sys.modules, target)
        assert patch._supports(
            attention, x, None if unsupported == "cos_none" else cos, sin
        ) is (unsupported is None)
    if unsupported in ("master", "tp", "inactive", "package", "submodule", "binary",
                       "decorated_helper", "plain_helper",
                       "apply_rotary", "rotary_kernel"):
        args = (x, None, cos, sin, None, None)
        assert attention.forward(*args) is original_output
        assert len(calls) == 1 and calls.pop() is x
        output = attention._vllm_hcu_vision_attention_with_residual(*args, residual=residual)
        torch.testing.assert_close(output, residual + original_output)
        assert len(calls) == 1 and calls[0] is x


@pytest.mark.parametrize("enabled", [False, True])
def test_forward_keeps_qkv_attention_projection_and_v_stride(monkeypatch, enabled):
    monkeypatch.setenv("VLLM_HCU_VISION_STRIDED_ROPE", "1" if enabled else "0")
    monkeypatch.setattr(patch, "_supports", lambda *args: True)
    calls = []
    projected = torch.arange(2 * 3456).reshape(2, 1, 3456).to(torch.bfloat16)

    def rotary(x, cos, sin):
        assert x is projected
        calls.append("rotary")
        return x.view(2, 3, 16, 72)[:, :2].permute(1, 0, 2, 3).contiguous()

    monkeypatch.setattr(rotary_op, "vision_strided_rotary", rotary)

    class Attention:
        def forward(
            self,
            x,
            cu_seqlens,
            rotary_pos_emb_cos,
            rotary_pos_emb_sin,
            max_seqlen,
            sequence_lengths,
        ):
            calls.append("original")
            return x

        def qkv(self, x):
            calls.append("qkv")
            return projected, None

        def attn(self, **kwargs):
            calls.append("attention")
            assert (
                kwargs["query"].shape
                == kwargs["key"].shape
                == kwargs["value"].shape
                == (1, 2, 16, 72)
            )
            assert kwargs["value"].stride()[-3:] == (3456, 72, 1)
            assert torch.equal(
                kwargs["value"][0, 0], projected[0, 0, 2304:].reshape(16, 72)
            )
            return kwargs["query"]

        def proj(self, x):
            calls.append("projection")
            assert x.shape == (2, 1, 1152) and x.is_contiguous()
            return x, None

    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    assert patch.apply_to_module(module)
    assert not patch.apply_to_module(module)
    x = torch.zeros(2, 1, 1152, dtype=torch.bfloat16)
    result = Attention().forward(x, None, None, None, None, None)
    if enabled:
        assert calls == ["qkv", "rotary", "attention", "projection"]
        assert torch.equal(result[0, 0], projected[0, 0, :1152])
    else:
        assert calls == ["original"] and result is x


def test_fake_contiguous_qk_output_is_independent_of_v():
    x = torch.empty(8, 1, 3456, device="meta", dtype=torch.bfloat16)
    result = rotary_op._fake(x, None, None)
    assert result.shape == (2, 8, 16, 72) and result.is_contiguous()


@pytest.fixture
def rotary_inputs(monkeypatch, request):
    from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    from vllm_hcu.platforms import envs as henvs

    # Keep the actual admission guards and nn.Module dispatch on CPU.
    class CPUWithCudaAdmission(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    monkeypatch.setenv("VLLM_HCU_VISION_STRIDED_ROPE", "1")
    monkeypatch.setattr(torch.version, "hip", "qualified-test")
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_CUSTOM_OPS", True)

    qkv = object.__new__(QKVParallelLinear)
    torch.nn.Module.__init__(qkv)
    qkv.tp_size = 1
    projection = object.__new__(RowParallelLinear)
    torch.nn.Module.__init__(projection)
    projection.tp_size = 1
    rope = object.__new__(ApplyRotaryEmb)
    torch.nn.Module.__init__(rope)
    rope.is_neox_style, rope.enable_fp32_compute = True, False
    if getattr(request, "param", None) == "flash_attn":
        vendor = pytest.importorskip("flash_attn.ops.triton.rotary")
    else:
        vendor = _stub_rotary(monkeypatch)
    rope.apply_rotary_emb_flash_attn = vendor.apply_rotary
    rope._forward_method = MethodType(ApplyRotaryEmb.forward_hip, rope)
    x = torch.zeros(2, 1, 1152, dtype=torch.bfloat16).as_subclass(CPUWithCudaAdmission)
    cos = torch.zeros(2, 36, dtype=x.dtype)
    return qkv, projection, rope, x, cos, torch.zeros_like(cos)


@pytest.mark.parametrize("dispatch", [
    "hip", "native", "callable", "foreign", "class_hip", "instance_hip",
    "preinstalled_hip", "preinstalled_forward",
])
def test_compiled_guard_preserves_rotary_dispatch(monkeypatch, rotary_inputs, dispatch):
    qkv, proj, rope, x, cos, sin = rotary_inputs

    class Attention(SimpleNamespace):
        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            return x

    if dispatch == "preinstalled_hip":
        monkeypatch.setattr(type(rope), "forward_hip", lambda self, x: x + 7)
        rope._forward_method = rope.forward_hip
    elif dispatch == "preinstalled_forward":
        monkeypatch.setattr(type(rope), "forward", lambda self, x: x + 7)
    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    assert patch.apply_to_module(module)
    attention = Attention(
        qkv=qkv, proj=proj, apply_rotary_emb=rope, tp_size=1,
        num_attention_heads_per_partition=16, hidden_size_per_attention_head=72,
    )
    if dispatch == "native":
        rope._forward_method = rope.forward_native
    elif dispatch == "callable":
        rope._forward_method = lambda *args: None
    elif dispatch == "foreign":
        other = object.__new__(type(rope))
        torch.nn.Module.__init__(other)
        rope._forward_method = other.forward_hip
    elif dispatch == "class_hip":
        monkeypatch.setattr(type(rope), "forward_hip", lambda self, x: x + 7)
        rope._forward_method = rope.forward_hip
    elif dispatch == "instance_hip":
        rope.forward_hip = lambda x: x + 7

    def select(value):
        return value + 1 if patch._supports(attention, x, cos, sin) else value - 1

    compiled = torch.compile(select, backend="eager", fullgraph=True)
    value = torch.zeros(1)
    assert select(value).item() == (1 if dispatch == "hip" else -1)
    torch.testing.assert_close(compiled(value), select(value))


@pytest.mark.parametrize("rotary_inputs", ["stub", "flash_attn"], indirect=True)
def test_compiled_rotary_helper_identity(monkeypatch, rotary_inputs):
    from vllm_hcu.patch.worker.op_opt._vision_rotary import supports_rotary_dispatch

    class Attention:
        pass

    attention = Attention()
    rope = attention.apply_rotary_emb = rotary_inputs[2]
    vendor = sys.modules["flash_attn.ops.triton.rotary"]
    original = vendor.apply_rotary

    def adjust(x, *args, **kwargs):
        return x + 7

    def select(value):
        return value + 1 if supports_rotary_dispatch(attention) else value - 1

    class KernelProxy:
        def __getitem__(self, grid):
            return adjust

    with monkeypatch.context() as changes:
        changes.setattr(vendor, "rotary_kernel", KernelProxy())

        class Prewrapped:
            apply_rotary_emb = rope

        patch.record_rotary_dispatch(Prewrapped)
        assert not supports_rotary_dispatch(Prewrapped())

    # Each vendor runs a complete sequence of guard invalidations.
    torch._dynamo.reset_code(select.__code__)
    compiled = torch.compile(select, backend="eager", fullgraph=True)
    value = torch.zeros(1)
    patch.record_rotary_dispatch(Attention)
    assert compiled(value).item() == 1
    for change in ("kernel", "missing", "code", "decorator",
                   "_pre_process", "_post_process", "forward_hip"):
        with monkeypatch.context() as changes:
            if change in ("_pre_process", "_post_process", "forward_hip"):
                # Older pytest versions restore inherited methods as instance
                # attributes, forcing Dynamo to recompile after each undo.
                changes.setitem(vars(rope), change, adjust)
            elif change == "code":
                changes.setattr(original, "__code__", adjust.__code__)
            elif change == "kernel":
                changes.setattr(vendor, "rotary_kernel", KernelProxy())
            elif change == "missing":
                changes.delattr(vendor, "rotary_kernel")
            else:
                functools.update_wrapper(adjust, original)
                changes.setattr(vendor, "apply_rotary", adjust)
                changes.setattr(rope, "apply_rotary_emb_flash_attn", adjust)
            patch.record_rotary_dispatch(Attention)
            assert select(value).item() == compiled(value).item() == -1, change
        assert compiled(value).item() == 1


@pytest.fixture
def rotary_calls(monkeypatch, rotary_inputs):
    """Stub device math while keeping the actual linear and CustomOp forwards."""
    from vllm.model_executor.custom_op import CustomOp
    from vllm.model_executor.layers.rotary_embedding import common

    class Rotary(CustomOp):
        def _pre_process(self, x):
            return x

        def _post_process(self, x):
            return x

        def forward_hip(self, *args):
            return self.compute(*args)

    monkeypatch.setattr(common, "ApplyRotaryEmb", Rotary)
    qkv, proj, original, x, cos, sin = rotary_inputs
    rope = object.__new__(Rotary)
    torch.nn.Module.__init__(rope)
    rope.is_neox_style, rope.enable_fp32_compute = True, False
    rope.apply_rotary_emb_flash_attn = original.apply_rotary_emb_flash_attn
    rope._forward_method = rope.forward_hip
    qkv.gather_output, qkv.return_bias, qkv.skip_bias_add, qkv.bias = False, True, False, None
    proj.tp_rank, proj.input_is_parallel, proj.reduce_results = 0, True, False
    return qkv, proj, rope, x, cos, sin


@pytest.mark.parametrize("bias_rotary", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_qkv_installs_rotary_helper(monkeypatch, rotary_inputs, bias_rotary, strided):
    from vllm_hcu.ops import vision_bias_rotary

    qkv, proj, rope, x, cos, sin = rotary_inputs
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY", "1" if bias_rotary else "0")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY_AUDIT", "0")
    monkeypatch.setattr(patch, "_supports_bias_projection", lambda *_: True)
    calls = []

    def adjust(qk, *args, **kwargs):
        calls.append("helper")
        assert qk.shape == (2, 2, 16, 72) and qk.is_contiguous()
        return qk + 7

    def project(layer, value, bias):
        calls.append("qkv")
        assert (bias is None) == bias_rotary
        rope.apply_rotary_emb_flash_attn = adjust
        packed = value.repeat(1, 1, 3)
        if bias is not None:
            packed = packed + bias
        return packed.repeat_interleave(2, dim=-1)[..., ::2] if strided else packed

    def forbidden(*args):
        pytest.fail("rotary dispatch changed during QKV projection")

    monkeypatch.setattr(rotary_op, "vision_strided_rotary", forbidden)
    monkeypatch.setattr(vision_bias_rotary, "vision_bias_rotary", forbidden)
    qkv.gather_output, qkv.return_bias, qkv.skip_bias_add = False, True, False
    qkv.bias = torch.tensor([2, 3, 5], dtype=x.dtype).repeat_interleave(1152)
    qkv.quant_method = SimpleNamespace(apply=project)
    proj.tp_rank, proj.input_is_parallel, proj.reduce_results = 0, True, False
    proj.return_bias, proj.skip_bias_add, proj.bias = True, False, None
    proj.quant_method = SimpleNamespace(apply=lambda layer, value, bias: value)

    class Attention:
        tp_size, num_attention_heads_per_partition, hidden_size_per_attention_head = 1, 16, 72

        def attn(self, query, key, value, **kwargs):
            return query + key + value

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            pytest.fail("fallback must reuse the projected QKV")

    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    assert patch.apply_to_module(module)
    attention = Attention()
    attention.qkv, attention.proj, attention.apply_rotary_emb = qkv, proj, rope
    result = attention.forward(x, None, cos, sin, None, None)
    assert calls == ["qkv", "helper"]
    torch.testing.assert_close(result, torch.full_like(x, (2 + 7) + (3 + 7) + 5))


@pytest.mark.parametrize("target", ["qkv", "apply_rotary_emb", "proj"])
@pytest.mark.parametrize("scope", ["instance", "class"])
def test_inner_forward_override_and_removal(monkeypatch, rotary_calls, target, scope):
    from vllm_hcu.ops import vision_bias_residual, vision_bias_rotary
    from vllm_hcu.platforms import envs as henvs

    qkv, proj, rope, x, cos, sin = rotary_calls
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY_AUDIT", "0")
    monkeypatch.setattr(henvs, "custom_quantization_gemm_enabled", lambda: True)
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_FUSED_SILU_MUL_QUANT", True)
    method = type("SlimQuantW4A8Int8LinearMethod", (), {
        "__module__": "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8",
    })
    for layer, width in ((qkv, 3456), (proj, 1152)):
        layer.return_bias, layer.skip_bias_add = True, False
        layer.bias = torch.zeros(width, dtype=x.dtype)
        layer.quant_method = method()
    qkv.quant_method.apply = lambda layer, x, bias: x.repeat(1, 1, 3)
    proj.quant_method.apply = lambda layer, x, bias: x
    rope.compute = lambda x, cos, sin: x
    calls = []

    def rotate(packed, *_):
        calls.append("rotate")
        values = packed.view(2, 3, 16, 72)
        return values[:, :2].transpose(0, 1).contiguous(), values[:, 2].unsqueeze(0)

    def add(raw, bias, residual):
        calls.append("add")
        return residual + (raw + bias)

    monkeypatch.setattr(vision_bias_rotary, "vision_bias_rotary", rotate)
    monkeypatch.setattr(vision_bias_residual, "vision_bias_residual", add)

    class Attention(torch.nn.Module):
        tp_size, num_attention_heads_per_partition, hidden_size_per_attention_head = 1, 16, 72

        def attn(self, query, **kwargs):
            return query

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            packed, _ = self.qkv(x)
            query = self.apply_rotary_emb(packed[..., :1152], rotary_pos_emb_cos, rotary_pos_emb_sin)
            return self.proj(query)[0]

    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    assert patch.apply_to_module(module)
    attention = Attention()
    attention.qkv, attention.proj, attention.apply_rotary_emb = qkv, proj, rope
    child = getattr(attention, target)
    owner = type(child) if scope == "class" else child
    original = owner.forward

    def override(*args):
        calls.append(target)
        output = original(*args)
        return output + 7 if child is rope else (output[0] + 7, output[1])

    def check(increment, expected_calls):
        calls.clear()
        out = attention._vllm_hcu_vision_attention_with_residual(
            x, None, cos, sin, None, None, residual=x
        )
        torch.testing.assert_close(out, x + x + increment)
        assert calls == expected_calls

    x.fill_(1)
    check(0, ["rotate", "add"])
    with mock_patch.object(owner, "forward", override):
        check(7, ["rotate", target] if child is proj else [target])
    check(0, ["rotate", "add"])


@pytest.mark.parametrize("bias_rotary", [False, True])
@pytest.mark.parametrize("target_name", ["qkv", "apply_rotary_emb"])
@pytest.mark.parametrize("hook_kind", ["pre", "forward", "observer"])
def test_global_hooks_keep_original_qkv_and_rotary_calls(
    monkeypatch, rotary_calls, bias_rotary, target_name, hook_kind
):
    from vllm_hcu.ops import vision_bias_rotary as bias_op

    qkv, projection, rope, x, cos, sin = rotary_calls
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY", "1" if bias_rotary else "0")

    def forbidden(*args, **kwargs):
        raise AssertionError("a global hook must retain the original module calls")

    monkeypatch.setattr(rotary_op, "vision_strided_rotary", forbidden)
    monkeypatch.setattr(bias_op, "vision_bias_rotary", forbidden)
    monkeypatch.setattr(patch, "_supports_bias_projection", lambda *_: True)
    qkv.quant_method = SimpleNamespace(apply=lambda layer, value, bias: value + 1)
    rope.compute = lambda q, k, cos, sin: (q * 2, k + 3)

    class Attention:
        def __init__(self):
            self.qkv, self.proj, self.apply_rotary_emb = qkv, projection, rope
            self.tp_size = 1
            self.num_attention_heads_per_partition = 16
            self.hidden_size_per_attention_head = 72

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            projected, _ = self.qkv(x)
            q, k = self.apply_rotary_emb(
                projected, projected, rotary_pos_emb_cos, rotary_pos_emb_sin
            )
            return q + k

    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    attention = Attention()
    assert patch.apply_to_module(module)
    assert patch._supports(attention, x, cos, sin)
    target = getattr(attention, target_name)
    observed = []

    def pre_hook(child, args):
        if child is target:
            observed.append("pre")
            return (args[0] + 5, *args[1:])

    def forward_hook(child, args, output):
        if child is target:
            observed.append(hook_kind)
            if hook_kind == "forward":
                return (output[0] + 7, output[1])

    register = torch.nn.modules.module.register_module_forward_pre_hook
    callback = pre_hook
    if hook_kind != "pre":
        register = torch.nn.modules.module.register_module_forward_hook
        callback = forward_hook
    handle = register(callback)
    try:
        assert not patch._supports(attention, x, cos, sin)
        result = attention.forward(x, None, cos, sin, None, None)
        increment = 0
        if hook_kind == "pre":
            increment = 15 if target_name == "qkv" else 10
        elif hook_kind == "forward":
            increment = 21 if target_name == "qkv" else 7
        torch.testing.assert_close(result, torch.full_like(x, 6 + increment))
        assert observed == [hook_kind]
    finally:
        handle.remove()
    assert patch._supports(attention, x, cos, sin)
