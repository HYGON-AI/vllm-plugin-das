from types import MethodType, ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.ops import vision_strided_rotary as rotary_op
from vllm_hcu.patch.worker.op_opt import patch_qwen_vision_strided_rope as patch


@pytest.mark.parametrize(
    "unsupported",
    [
        None,
        "master",
        "tp",
        "heads",
        "dim",
        "rope_style",
        "fp32",
        "rope_dispatch",
        "rope_hook",
        "qkv_hook",
        "batch",
        "dtype",
        "cos_none",
        "cos_dtype",
        "cos_shape",
    ],
)
def test_strict_guard_preserves_unqualified_paths(monkeypatch, unsupported):
    from flash_attn.ops.triton.rotary import apply_rotary
    from torch._subclasses.fake_tensor import FakeTensorMode
    from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
    from vllm_hcu.platforms import envs as henvs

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
    rope.apply_rotary_emb_flash_attn = apply_rotary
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
    attention = SimpleNamespace(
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
        assert patch._supports(
            attention, x, None if unsupported == "cos_none" else cos, sin
        ) is (unsupported is None)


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
