# SPDX-License-Identifier: Apache-2.0
"""FP32 product parity for the gfx946 vision rotary kernel."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize("lengths", [(784, 196), (196, 784)])
def test_vision_rope_dynamic_length(monkeypatch, lengths):
    import vllm  # noqa: F401
    from vllm_hcu.ops import vision_rope

    # Trace the production launch path on CPU. Expose its tile through the
    # output so both eager and compiled execution have observable results.
    class Kernel:
        def __getitem__(self, grid):
            def launch(x, cos, sin, out, length, *, BLOCK, num_warps):
                out.fill_(BLOCK)
                out[0, 0, 0, 0] = num_warps

            return launch

    monkeypatch.setattr(vision_rope, "_vision_rope", Kernel())
    monkeypatch.setattr(
        vision_rope, "triton", SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d)
    )
    graphs = []

    def backend(graph, inputs, **kwargs):
        graphs.append(graph)
        return graph.forward

    run = vision_rope.HcuApplyRotaryEmb._apply_vision_rope
    compiled = torch.compile(run, backend=backend, fullgraph=True, dynamic=False)
    for length in lengths:
        x = torch.empty(2, length, 16, 72, dtype=torch.bfloat16)
        cos, sin = (torch.empty(length, 36, dtype=x.dtype) for _ in range(2))
        for tensor, dim in ((x, 1), (cos, 0), (sin, 0)):
            torch._dynamo.mark_dynamic(tensor, dim)
        eager = run(x, cos, sin)
        result = compiled(x, cos, sin)
        assert result.shape == x.shape
        assert result[0, 0, 0, :2].tolist() == [8, 2048]
        assert eager[0, 0, 0, :2].tolist() == (
            [2, 512] if length == 784 else [8, 2048]
        )
    assert len(graphs) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU")
@pytest.mark.parametrize("length", [4, 17, 196, 784, 3136])
@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_vision_rope(length, table_dtype):
    from vllm.config import CompilationConfig, set_current_vllm_config

    from vllm_hcu.platforms.hcu import on_gfx946

    if not on_gfx946():
        pytest.skip("requires gfx946")

    from vllm_hcu.ops.vision_rope import HcuApplyRotaryEmb

    x = torch.randn(2, length, 16, 72, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(length, 36, device="cuda")
    cos, sin = angles.cos().to(table_dtype), angles.sin().to(table_dtype)
    # A product rounded before the addition yields -4.3125 instead.
    # Check both halves of the alternating memory layout even without FA.
    x[0, 0, :2, 0] = -0.96875
    x[0, 0, :2, 36] = -4.28125
    cos[0, 0], sin[0, 0] = 0.99609375, 0.07177734375
    native = HcuApplyRotaryEmb.forward_static(x, cos, sin)
    # Preserve the model's BF16 table conversion, round at the final store.
    a, b = x.float().chunk(2, dim=-1)
    c = cos.bfloat16().float()[None, :, None, :]
    s = sin.bfloat16().float()[None, :, None, :]
    expected = torch.cat((a * c - b * s, b * c + a * s), dim=-1).bfloat16()
    # CustomOp dispatch only needs the compilation settings.
    config = SimpleNamespace(
        compilation_config=CompilationConfig(),
        additional_config={"hcu": {"vision_rope": True}},
    )
    with set_current_vllm_config(config):
        op = HcuApplyRotaryEmb(enforce_enable=True)
    # Exercise CustomOp dispatch with and without FlashAttention rotary.
    op._apply_vision_rope = Mock(wraps=op._apply_vision_rope)
    flash = Mock(return_value=expected)
    op.apply_rotary_emb_flash_attn = flash
    out = op(x, cos, sin)
    flash.assert_not_called()
    op._apply_vision_rope.assert_called_once()
    assert (out[0, 0, :2, 36] == -4.34375).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    op.apply_rotary_emb_flash_attn = None
    out = op(x, cos, sin)
    assert op._apply_vision_rope.call_count == 2
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    # Noncontiguous inputs must still work through the parent implementation.
    strided = x[:, ::2]
    fallback = op(strided, cos[::2], sin[::2])
    assert op._apply_vision_rope.call_count == 2
    torch.testing.assert_close(fallback, native[:, ::2], rtol=0, atol=0)

    op.apply_rotary_emb_flash_attn = flash
    op.forward_hip(strided, cos[::2], sin[::2])
    flash.assert_called_once()


@pytest.mark.parametrize(
    "options,enforce,model,width,expected_path",
    [
        (["all", "-apply_rotary_emb"], False, "qwen3_vl", 72, "native"),
        (["none", "+apply_rotary_emb"], False, "qwen3_vl", 72, "fused"),
        (["none"], False, "qwen3_vl", 72, "fused"),
        (["none"], True, "qwen3_vl", 72, "fused"),
        (["all", "-apply_rotary_emb"], True, "qwen3_vl", 72, "hip"),
        (["all"], False, "qwen3_vl", 64, "hip"),
        (["none"], False, "qwen3_vl", 64, "native"),
        (["none", "+apply_rotary_emb"], False, "llama", 72, "hip"),
        (["all", "-apply_rotary_emb"], False, "llama", 72, "native"),
    ],
)
@torch.no_grad()
def test_vision_rope_oot_dispatch(
    monkeypatch, options, enforce, model, width, expected_path
):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.model_executor import custom_op
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
    from vllm_hcu.ops import vision_rope

    # Use the actual registries, constructor, enabled() and dispatch_forward().
    name = "apply_rotary_emb"
    cls = vision_rope.HcuApplyRotaryEmb
    assert custom_op.op_registry[name] is ApplyRotaryEmb
    assert custom_op.op_registry_oot[ApplyRotaryEmb.__name__] is cls
    assert cls.name == ApplyRotaryEmb.name == name
    monkeypatch.setattr(
        custom_op, "current_platform", SimpleNamespace(is_rocm=lambda: True)
    )
    monkeypatch.setattr(vision_rope, "on_gfx946", lambda: True)
    compilation = CompilationConfig(custom_ops=options)
    config = SimpleNamespace(
        compilation_config=compilation,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model)),
        additional_config={"hcu": {"vision_rope": True}},
    )
    with set_current_vllm_config(config):
        assert cls.enabled() is ApplyRotaryEmb.enabled()
        enabled = enforce or ApplyRotaryEmb.enabled()
        op = ApplyRotaryEmb(enforce_enable=enforce)
    assert type(op) is cls
    assert compilation.enabled_custom_ops.get(name, 0) == int(enabled)
    assert compilation.disabled_custom_ops.get(name, 0) == int(not enabled)
    assert "ApplyRotaryEmb" not in compilation.enabled_custom_ops
    assert "ApplyRotaryEmb" not in compilation.disabled_custom_ops
    assert op._forward_method == (op.forward_hip if enabled else op.forward_native)

    with FakeTensorMode():
        x = torch.empty(2, 4, 16, width, device="cuda:0", dtype=torch.bfloat16)
        table = torch.empty(4, width // 2, device=x.device, dtype=x.dtype)
        paths = {path: Mock(return_value=x) for path in ("native", "hip", "fused")}
        op.forward_static = paths["native"]
        op.apply_rotary_emb_flash_attn = paths["hip"]
        op._apply_vision_rope = paths["fused"]
        op(x, table, table)
        assert [path for path, spy in paths.items() if spy.called] == [expected_path]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU")
@pytest.mark.parametrize("side", [14, 28], ids=["196", "784"])
@torch.inference_mode()
def test_vision_rope_flash_attn_reference(side):
    """Require exact BF16 agreement with upstream HIP using real FA rotary."""
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    from vllm_hcu.platforms.hcu import on_gfx946

    if not on_gfx946():
        pytest.skip("requires gfx946")
    rotary = pytest.importorskip(
        "flash_attn.ops.triton.rotary", reason="FlashAttention rotary unavailable"
    )
    from vllm_hcu.ops.vision_rope import HcuApplyRotaryEmb

    # Qwen3-VL packs each 2x2 spatial group together before the vision tower.
    grid = torch.arange(side)
    pos = torch.cartesian_prod(grid, grid).reshape(side // 2, 2, side // 2, 2, 2)
    pos = pos.transpose(1, 2).reshape(-1, 2)
    inv_freq = 10000.0 ** (-torch.arange(18) / 18)
    angles = (pos[..., None] * inv_freq).flatten(1).cuda()
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    gen = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(
        2, side * side, 16, 72, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    config = SimpleNamespace(
        compilation_config=CompilationConfig(custom_ops=["all"]),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_vl")),
        additional_config={"hcu": {"vision_rope": True}},
    )
    with set_current_vllm_config(config):
        op = ApplyRotaryEmb(enforce_enable=True)
    assert isinstance(op, HcuApplyRotaryEmb)
    assert op._forward_method == op.forward_hip
    assert op.apply_rotary_emb_flash_attn is rotary.apply_rotary
    # Call the unmodified parent first. A fallback through self.forward_native
    # must never accidentally compare the fused kernel against itself.
    op._apply_vision_rope = Mock(wraps=op._apply_vision_rope)
    reference = ApplyRotaryEmb.forward_hip(op, x, cos, sin)
    op._apply_vision_rope.assert_not_called()
    actual = op(x, cos, sin)
    op._apply_vision_rope.assert_called_once()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
