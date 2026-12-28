# SPDX-License-Identifier: Apache-2.0
"""Only eligible W4A8 decoders may hand both norms to the mHC seam."""
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def decoder(monkeypatch):
    import torch
    from hcu_vllm_das import rms_int8 as rms

    # Only the host admission logic runs. No device allocation or HIP extension.
    device = torch.device("cuda:0")
    original = SimpleNamespace(
        weight=SimpleNamespace(device=device, dtype=torch.bfloat16),
        hidden_size=5120, variance_epsilon=1e-6, variance_size_override=None,
        has_weight=True, pass_weight=True,
    )
    scheme = SimpleNamespace(strategy="channel", is_static_input_scheme=False,
                             input_symmetric=True, kernel=object())
    decoder = SimpleNamespace(ffn_norm=original)
    decoder.attn_norm = original
    decoder.attn = SimpleNamespace(
        fused_wqa_wkv=SimpleNamespace(scheme=scheme, quant_method=object()),
        prefix="model.layers.1.attn",
    )
    decoder.use_sequence_parallel = False
    decoder.fuse_seam_norm = False
    decoder.mono = None

    monkeypatch.setattr(rms, "HcuRMSNorm", SimpleNamespace)
    monkeypatch.setattr(rms, "CompressedTensorsW8A8Int8", SimpleNamespace)
    monkeypatch.setattr(rms, "TritonInt8ScaledMMLinearKernel", object)
    monkeypatch.setattr(rms, "HcuDSV41Int8LinearMethod", object)
    monkeypatch.setattr(rms, "rms_norm_enabled", lambda: False)
    monkeypatch.setattr(rms, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=False))
    monkeypatch.setattr(rms, "torch", SimpleNamespace(
        bfloat16=torch.bfloat16, version=SimpleNamespace(hip="test"),
        cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(gcnArchName="gfx938"),
                             OutOfMemoryError=torch.cuda.OutOfMemoryError),
    ))
    monkeypatch.setattr(rms, "ir", Mock())
    rms.ir.ops.rms_norm.get_priority.return_value = ["vllm_c"]
    config = SimpleNamespace(compilation_config=SimpleNamespace(mode=rms.CompilationMode.NONE))
    monkeypatch.setattr(rms, "get_current_vllm_config", lambda: config)

    monkeypatch.setattr(rms, "fp8_fusions_enabled", lambda: True)
    monkeypatch.setattr(rms, "_op_disabled", lambda _: False)
    return decoder


@pytest.mark.parametrize("existing_seam,paired,provider,enabled,ffn_ok", [
    (False, True, True, True, True),
    (False, True, False, True, True),
    (False, True, True, False, True),
    (False, True, True, True, False),
    (True, True, True, True, True),
    (False, False, True, True, True),
])
def test_paired_attention_seam(monkeypatch, decoder, existing_seam, paired, provider, enabled, ffn_ok):
    from hcu_vllm_das import rms_int8 as rms

    original = decoder.attn_norm
    decoder.fuse_seam_norm = existing_seam
    if not ffn_ok:
        decoder.ffn_norm = None
    monkeypatch.setattr(rms, "_op_disabled", lambda name: not enabled and name == "vllm_mhc_seam_norm")
    probe = Mock(return_value=provider)
    monkeypatch.setattr(rms, "_fuse_mhc_available", probe)
    fused = object() if paired else None
    load = Mock(return_value=fused)
    pair = Mock()
    monkeypatch.setattr(rms, "_load_fused", load)
    monkeypatch.setattr(rms, "PairedAttentionRMSNorm", pair)
    installed = rms.install_owned_decoder(decoder)
    should_probe = not existing_seam and paired and enabled and ffn_ok
    assert probe.call_count == int(should_probe)
    assert decoder.fuse_seam_norm is (existing_seam or (should_probe and provider))
    if existing_seam:
        load.assert_not_called()
    if paired and not existing_seam:
        assert installed
        pair.assert_called_once_with(original, fused)
        assert decoder.attn_norm is pair.return_value
    else:
        assert not installed
        pair.assert_not_called()
        assert decoder.attn_norm is original


@pytest.mark.parametrize("available", [True, False])
def test_fuse_mhc_uses_adapter_capability(monkeypatch, available):
    from hcu_adapter.bridges import vllm_mhc
    from hcu_vllm_das import rms_int8 as rms

    probe = Mock(return_value=available)
    monkeypatch.setattr(vllm_mhc, "fuse_mhc_available", probe, raising=False)
    assert rms._fuse_mhc_available() is available
    probe.assert_called_once_with()


def test_missing_adapter_fuse_mhc_keeps_separate_norm(monkeypatch):
    from hcu_adapter.bridges import vllm_mhc
    from hcu_vllm_das import rms_int8 as rms

    monkeypatch.delattr(vllm_mhc, "fuse_mhc_available", raising=False)
    assert rms._fuse_mhc_available() is False


@pytest.mark.parametrize("missing", ["project", "tilelang_pre", "tilelang_enabled"])
@pytest.mark.parametrize("rows,mega", [(1, True), (63, True), (32, False)])
def test_unavailable_boundary_keeps_one_paired_norm(monkeypatch, decoder, missing, rows, mega):
    """Run installation and the Adapter dispatch together, replacing device ops."""
    import torch
    from hcu_adapter import rms_int8_scope as scope
    from hcu_adapter.bridges import vllm_mhc as bridge
    from hcu_adapter.kernels import mhc_aiter, mhc_boundary_triton as boundary
    from hcu_vllm_das import rms_int8 as rms

    provider = mhc_aiter.MhcAiterProvider(
        project=None if missing == "project" else object(),
        tilelang_enabled=missing != "tilelang_enabled",
        tilelang_pre=None if missing == "tilelang_pre" else object(),
    )
    publication = SimpleNamespace(pid=os.getpid(), mode="aiter", split_k="auto", provider=provider)
    monkeypatch.setattr(bridge, "_publication", publication)
    monkeypatch.setattr(bridge, "_failure", None)
    probe = Mock(return_value=(object(), object()))
    monkeypatch.setattr(boundary, "load_fuse_mhc", probe, raising=False)
    monkeypatch.setattr(boundary, "supported", lambda *_: True)
    monkeypatch.setattr(scope, "supported", lambda *_: True)

    layer = torch.zeros(rows, 5120, dtype=torch.bfloat16)
    codes = torch.ones_like(layer, dtype=torch.int8)
    scales = torch.ones(rows, 1)
    fused = Mock(return_value=(layer + 1, codes, scales))
    monkeypatch.setattr(rms, "_load_fused", lambda: fused)
    forward = rms.PairedAttentionRMSNorm.forward

    def pair(original, apply):
        # Keep the real forward and scoped handoff without constructing a GPU layer.
        original._fused = apply
        return forward.__get__(original)

    monkeypatch.setattr(rms, "PairedAttentionRMSNorm", pair)
    assert rms.install_owned_decoder(decoder)
    assert not decoder.fuse_seam_norm
    probe.assert_not_called()

    class Delayed:
        def _maybe_post(self, residual, *_):
            return residual

    ops = SimpleNamespace(
        mhc_pre_mix_triton=None, hc_collapse_triton=None,
        hcu_adapter_mhc_mega_seam=Mock(return_value=("updated", "post", "comb", layer, "pre")),
        hcu_adapter_mhc_delayed=Mock(return_value=("post", "comb", layer, "pre")),
    )
    monkeypatch.setattr(torch.ops, "vllm", ops)
    monkeypatch.setattr(bridge, "torch", torch, raising=False)
    mhc = SimpleNamespace(MHCPreOp=object, MHCFusedPostPreOp=object,
                          MHCPreDelayedOp=Delayed, MHCPostOp=object)
    declarations, _ = bridge._declare_aiter(
        mhc, None, rms.ir, mhc_aiter, provider, "auto",
        mega=SimpleNamespace(supported=lambda *_: True) if mega else None)
    op = declarations[2][2]()
    with scope.attention_norm_scope():
        result = op.forward_hip(
            SimpleNamespace(shape=(rows, 4, 5120)), object(), object(), object(),
            1e-6, 1e-6, 1e-6, 2.0, 20, pre_mix=object(), sublayer_out=object(),
            post_layer_mix=object(), comb_res_mix=object())
        assert ops.hcu_adapter_mhc_mega_seam.call_count == int(mega)
        assert ops.hcu_adapter_mhc_delayed.call_count == int(not mega)
        assert result[3] is layer and scope.lookup(layer) is None
        y = decoder.attn_norm(result[3])
        fused.assert_called_once_with(layer, decoder.ffn_norm.weight, 1e-6)
        q, sf = scope.lookup(y)
        assert q is codes and sf is scales
    assert scope.lookup(y) is None
