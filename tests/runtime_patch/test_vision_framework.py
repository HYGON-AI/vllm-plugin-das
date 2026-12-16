# SPDX-License-Identifier: Apache-2.0
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_qwen35_vision_framework as patch


def target():
    module = ModuleType(patch.TARGET_MODULE)

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(12.).reshape(3, 4))
            self.calls = []

        def fast_pos_embed_interpolate(self, grid_thw):
            self.calls.append([list(g) for g in grid_thw])
            return torch.cat([
                (self.weight[0] * t + self.weight[1] * h + self.weight[2] * w)
                .expand(t*h*w, -1).clone() for t, h, w in grid_thw
            ])

    module.Qwen3_VisionTransformer = Vision
    return module


def test_disabled_does_not_require_vision_target(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_VISION_POS_EMBED_REUSE", raising=False)
    monkeypatch.delenv("VLLM_HCU_VISION_COMPILE_BLOCK", raising=False)
    monkeypatch.setenv("VLLM_HCU_VISION_AUTOTUNE_NORM", "1")
    assert patch.apply_to_module(ModuleType(patch.TARGET_MODULE)) is False


@pytest.mark.parametrize("training,grad", [(True, False), (False, True), (False, False)])
def test_repeated_grids_keep_order_and_values(monkeypatch, training, grad):
    monkeypatch.setenv("VLLM_HCU_VISION_POS_EMBED_REUSE", "1")
    module = target()
    cls = module.Qwen3_VisionTransformer
    original = cls.fast_pos_embed_interpolate
    impl = cls().train(training)
    grids = [[1, 2, 4], [2, 4, 2], [1, 2, 4], [2, 4, 2]]
    with torch.set_grad_enabled(grad):
        expected = original(impl, grids)
        assert patch.apply_to_module(module)
        assert not patch.apply_to_module(module)
        actual = impl.fast_pos_embed_interpolate(grids)
        assert torch.equal(actual, expected)
        assert impl.calls[-1] == (grids if training or grad else grids[:2])
        if grad:
            expected_grad = torch.autograd.grad(expected.sum(), impl.weight)[0]
            actual_grad = torch.autograd.grad(actual.sum(), impl.weight)[0]
            assert torch.equal(actual_grad, expected_grad)


def test_no_cache_survives_weight_update_or_new_grid_order(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_VISION_POS_EMBED_REUSE", "1")
    module = target()
    cls = module.Qwen3_VisionTransformer
    original = cls.fast_pos_embed_interpolate
    impl = cls().eval()
    patch.apply_to_module(module)
    with torch.inference_mode():
        first = impl.fast_pos_embed_interpolate([[1, 2, 4]] * 3)
        impl.weight.add_(1)
        grids = [[2, 4, 2], [1, 2, 4], [2, 4, 2]]
        actual = impl.fast_pos_embed_interpolate(grids)
        expected = original(impl, grids)
    assert torch.equal(actual, expected)
    assert not torch.equal(first[:8], actual[16:24])


def test_unique_grids_call_original_once(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_VISION_POS_EMBED_REUSE", "1")
    module = target()
    impl = module.Qwen3_VisionTransformer().eval()
    patch.apply_to_module(module)
    grids = [[1, 2, 4], [2, 4, 2]]
    with torch.inference_mode():
        impl.fast_pos_embed_interpolate(grids)
    assert impl.calls == [grids]


@pytest.mark.parametrize("case,expected", [
    ("eligible", True), ("cpu", False), ("fp32", False), ("training", False),
    ("grad", False), ("capture", False), ("vllm_compile", False),
    ("outer_compile", False),
])
@pytest.mark.parametrize("autotune", [None, "0", "1"])
def test_block_compile_admission_is_cpu_portable(monkeypatch, case, expected, autotune):
    if autotune is None:
        monkeypatch.delenv("VLLM_HCU_VISION_AUTOTUNE_NORM", raising=False)
    else:
        monkeypatch.setenv("VLLM_HCU_VISION_AUTOTUNE_NORM", autotune)
    monkeypatch.setenv("VLLM_HCU_VISION_POS_EMBED_REUSE", "0")
    monkeypatch.setenv("VLLM_HCU_VISION_COMPILE_BLOCK", "1")
    module = ModuleType(patch.TARGET_MODULE)
    calls = []

    class Block(torch.nn.Module):
        do_not_compile = True

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            calls.append((x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                          max_seqlen, sequence_lengths))
            return x

    compile_calls = []
    compiled_calls = []

    def compile_fn(fn, **options):
        compile_calls.append(options)

        def run(*args):
            compiled_calls.append(args)
            return fn(*args)
        return run

    monkeypatch.setattr(patch.torch, "compile", compile_fn)
    monkeypatch.setattr(patch.torch.compiler, "is_compiling", lambda: case == "outer_compile")

    def capturing():
        assert case not in {"cpu", "fp32", "training", "grad", "vllm_compile", "outer_compile"}
        return case == "capture"
    monkeypatch.setattr(patch.torch.cuda, "is_current_stream_capturing", capturing)
    module.Qwen3_VisionBlock = Block
    assert patch.apply_to_module(module)
    assert not patch.apply_to_module(module)
    impl = Block().train(case == "training")
    if case == "vllm_compile":
        impl.do_not_compile = False
    x = SimpleNamespace(device=SimpleNamespace(type="cpu" if case == "cpu" else "cuda"),
                        dtype=torch.float32 if case == "fp32" else torch.bfloat16)
    args = (x, object(), object(), object(), object(), None)
    with torch.set_grad_enabled(case == "grad"):
        assert impl(*args) is x
    assert calls == [args]
    assert bool(compiled_calls) is expected
    assert len(compile_calls) == 1
    assert compile_calls[0]["options"]["emulate_precision_casts"] is True
    assert compile_calls[0]["options"].get("triton.multi_kernel") == (
        1 if autotune == "1" else None
    )
    for key in ("fx_graph_cache", "fx_graph_remote_cache"):
        if autotune == "1":
            assert compile_calls[0]["options"][key] is False
        else:
            assert key not in compile_calls[0]["options"]


@pytest.mark.parametrize("tokens", [1, 7, 130])
@pytest.mark.parametrize("trig_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("split", [False, True])
def test_inline_rope_bf16(tokens, trig_dtype, split):
    g = torch.Generator().manual_seed(792)
    y = torch.randn(tokens, 1, 3456, generator=g).bfloat16()
    phase = torch.randn(tokens, 36, generator=g)
    cos, sin = (fn(phase).to(trig_dtype) for fn in (torch.cos, torch.sin))
    rotate = patch._split_rope_qkv if split else patch._rope_qkv
    q, k, v = rotate(y, cos, sin)
    raw = y.view(tokens, 3, 16, 72)
    for i, projected in enumerate((q, k)):
        src = raw[:, i].float()
        rotated = torch.cat((-src[..., 36:], src[..., :36]), dim=-1)
        ref = (src * cos.float().repeat(1, 2)[:, None, :]
               + rotated * sin.float().repeat(1, 2)[:, None, :])
        assert projected.is_contiguous()
        assert torch.equal(projected[0], ref.bfloat16())
    assert torch.equal(v[0], raw[:, 2])
    assert v.data_ptr() == raw[:, 2].data_ptr()


def test_inline_rope_contract():
    class Attention(torch.nn.Module):
        num_attention_heads_per_partition = 16
        hidden_size_per_attention_head = 72
        qkv = SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16))
        apply_rotary_emb = SimpleNamespace(is_neox_style=True,
            enable_fp32_compute=False, apply_rotary_emb_flash_attn=object())
    a = Attention()
    block = SimpleNamespace(attn=a)
    x = torch.empty(9, 1, 1152, dtype=torch.bfloat16)
    cs = torch.empty(9, 36)
    def valid(x=x, c=cs, s=cs):
        return patch._can_inline_rope(block, Attention, x, c, s)
    assert valid()
    assert not valid(c=None)
    assert not valid(s=cs[:, :18])
    assert not valid(x=x.expand(9, 2, 1152))
    assert not valid(x=x[:8])
    a.apply_rotary_emb.is_neox_style = False
    assert not valid()
    a.apply_rotary_emb.is_neox_style = True
    a.apply_rotary_emb.apply_rotary_emb_flash_attn = None
    assert not valid()
    a.apply_rotary_emb.apply_rotary_emb_flash_attn = object()
    h = a.register_forward_hook(lambda *args: None)
    assert not valid()
    h.remove()
    a.qkv = SimpleNamespace()
    assert not valid()
