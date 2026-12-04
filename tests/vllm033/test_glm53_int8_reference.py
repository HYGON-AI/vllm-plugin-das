# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from hcu_vllm_das.quantization.glm53_int8_reference import unpack_low_nibble_first


def test_signed_low_nibble_expansion_keeps_raw_bytes():
    packed = torch.tensor([[[0xF8, 0x70, 0xB3, 0x1E]]], dtype=torch.uint8)
    expected = torch.tensor([[[-8, -1, 0, 7, 3, -5, -2, 1]]], dtype=torch.int8)
    before = packed.clone()
    actual = unpack_low_nibble_first(packed)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(packed, before, rtol=0, atol=0)


def test_reference_refuses_a_non_packed_tensor():
    with pytest.raises(ValueError, match="rank-3 uint8"):
        unpack_low_nibble_first(torch.zeros((1, 2), dtype=torch.int8))


def test_ipc_router_uses_loaded_bias():
    from types import SimpleNamespace

    import torch

    from hcu_vllm_das.quantization.glm53_int8_reference import _restore_router_bias
    from hcu_vllm_das.quantization.glm53_preload import NUM_EXPERTS

    class Moe(torch.nn.Module):
        pass

    model = Moe()
    old = torch.nn.Parameter(torch.empty(NUM_EXPERTS, device="meta"))
    loaded = torch.nn.Parameter(torch.arange(NUM_EXPERTS, dtype=torch.float32))
    model.gate = SimpleNamespace(e_score_correction_bias=loaded)
    model.experts = SimpleNamespace(
        router=SimpleNamespace(e_score_correction_bias=old),
        routed_experts=SimpleNamespace(e_score_correction_bias=old),
    )

    assert _restore_router_bias(model, Moe) == 1
    assert model.experts.router.e_score_correction_bias is loaded
    assert model.experts.routed_experts.e_score_correction_bias is loaded
    assert old.is_meta and loaded[-1] == NUM_EXPERTS - 1


def test_glm53_hipc_pack_preserves_ipc_and_uses_hipc_scale():
    import torch

    from hcu_vllm_das.quantization.glm53_packed_w4a8 import pack_glm53_hipc

    raw = torch.arange(1024, dtype=torch.int32).to(torch.uint8).reshape(1, 32, 32)
    before = raw.clone()
    scale = torch.full((1, 32, 1), .125, dtype=torch.float16)

    def mimic_vendor_inplace(weight):
        assert weight.dtype == torch.int8
        assert torch.equal(weight.view(torch.uint8), (before << 4) | (before >> 4))
        weight.view(torch.uint8).bitwise_xor_(3)
        return weight

    packed, hipc_scale = pack_glm53_hipc(raw, scale, mimic_vendor_inplace)
    assert torch.equal(raw, before)
    expected = ((before << 4) | (before >> 4)) ^ 3
    assert torch.equal(packed.view(torch.uint8).view_as(expected), expected)
    assert packed.shape == (1, 1, 1024)
    assert hipc_scale.dtype == torch.float32
    assert torch.equal(hipc_scale, scale.float() / 16)
    assert hipc_scale.untyped_storage().nbytes() - hipc_scale.nbytes == 2 * 1024 * 1024


def test_glm53_cached_hipc_reuses_weight_and_scale_storage():
    import torch

    from hcu_vllm_das.quantization.glm53_packed_w4a8 import pack_glm53_hipc, reuse_glm53_hipc

    raw = torch.arange(1024, dtype=torch.int32).to(torch.uint8).reshape(1, 32, 32)
    scale = torch.full((1, 32, 1), 0.125, dtype=torch.float16)
    packed, scaled = pack_glm53_hipc(raw, scale, lambda weight: weight)
    restored, restored_scale = reuse_glm53_hipc(packed.view_as(raw).view(torch.uint8), scaled)
    assert restored.data_ptr() == packed.data_ptr()
    assert restored_scale.data_ptr() == scaled.data_ptr()
    torch.testing.assert_close(restored, packed)
    torch.testing.assert_close(restored_scale, scaled)


def test_glm53_pcp_mtp_bounds_large_swiglu_launch(monkeypatch):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from hcu_vllm_das.quantization.glm53_int8_reference import Glm53PCPMtpTritonExperts

    expert = object.__new__(Glm53PCPMtpTritonExperts)
    limit = expert.max_clamp_rows
    source = torch.empty((2 * limit + 1, 32), device="meta")
    output = torch.empty((source.shape[0], 16), device="meta")
    calls = []

    def observe(_expert, activation, dst, src):
        assert activation == MoEActivation.SILU
        assert dst.shape[0] == src.shape[0]
        calls.append((src.shape[0], src.storage_offset(), dst.storage_offset()))

    monkeypatch.setattr(TritonExperts, "activation", observe)
    expert.activation(MoEActivation.SILU, output, source)
    assert calls == [(limit, 0, 0), (limit, limit * 32, limit * 16),
                     (1, 2 * limit * 32, 2 * limit * 16)]


def test_int8_reference_validates_both_weights_before_rebinding(monkeypatch):
    from types import SimpleNamespace

    from hcu_vllm_das.quantization import glm53_int8_reference as reference

    monkeypatch.setattr(reference, "is_weights_pre_processed", lambda: True)
    provider = object.__new__(reference.Glm53Int8ReferenceExperts)
    provider.raw = SimpleNamespace(mtp=False)
    w13 = torch.nn.Parameter(torch.ones((1, 1, 1), dtype=torch.uint8), requires_grad=False)
    scale = torch.nn.Parameter(torch.ones((1, 1, 1), dtype=torch.float16), requires_grad=False)
    layer = SimpleNamespace(
        w13_weight=w13, w13_weight_scale=scale,
        w2_weight=w13.clone(), w2_weight_scale=scale.float(),
    )
    original = w13.data_ptr()
    with pytest.raises(ValueError, match="raw expert weight"):
        provider.process_weights_after_loading(layer)
    assert layer.w13_weight.data_ptr() == original
    assert layer.w13_weight.dtype == torch.uint8
    assert layer.w13_weight_scale.dtype == torch.float16
