# SPDX-License-Identifier: Apache-2.0
"""Only eligible W4A8 decoders may hand both norms to the mHC seam."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("existing_seam,paired,provider,enabled,ffn_ok", [
    (False, True, True, True, True),
    (False, True, False, True, True),
    (False, True, True, False, True),
    (False, True, True, True, False),
    (True, True, True, True, True),
    (False, False, True, True, True),
])
def test_paired_attention_seam(monkeypatch, existing_seam, paired, provider, enabled, ffn_ok):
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
    decoder = SimpleNamespace(ffn_norm=original if ffn_ok else None)
    decoder.attn_norm = original
    decoder.attn = SimpleNamespace(
        fused_wqa_wkv=SimpleNamespace(scheme=scheme, quant_method=object()),
        prefix="model.layers.1.attn",
    )
    decoder.use_sequence_parallel = False
    decoder.fuse_seam_norm = existing_seam
    decoder.mono = None

    monkeypatch.setattr(rms, "HcuRMSNorm", SimpleNamespace)
    monkeypatch.setattr(rms, "CompressedTensorsW8A8Int8", SimpleNamespace)
    monkeypatch.setattr(rms, "TritonInt8ScaledMMLinearKernel", object)
    monkeypatch.setattr(rms, "HcuDSV41Int8LinearMethod", object)
    monkeypatch.setattr(rms, "rms_norm_enabled", lambda: False)
    monkeypatch.setattr(rms, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=False))
    monkeypatch.setattr(rms, "torch", SimpleNamespace(
        bfloat16=torch.bfloat16, version=SimpleNamespace(hip="test"),
        cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(gcnArchName="gfx938")),
    ))
    monkeypatch.setattr(rms, "ir", Mock())
    rms.ir.ops.rms_norm.get_priority.return_value = ["vllm_c"]
    config = SimpleNamespace(compilation_config=SimpleNamespace(mode=rms.CompilationMode.NONE))
    monkeypatch.setattr(rms, "get_current_vllm_config", lambda: config)

    monkeypatch.setattr(rms, "fp8_fusions_enabled", lambda: True)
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


@pytest.mark.parametrize("mode,split,expected", [
    ("aiter", "auto", True), ("aiter", "1", False), ("stock", "auto", False),
])
def test_fuse_mhc_respects_runtime_mode(monkeypatch, mode, split, expected):
    from hcu_adapter.bridges import vllm_mhc
    from hcu_adapter.kernels import mhc_boundary_triton as boundary
    from hcu_vllm_das import rms_int8 as rms

    monkeypatch.setattr(vllm_mhc, "selected_mode", lambda: mode)
    monkeypatch.setattr(vllm_mhc, "selected_split_k", lambda _: split)
    probe = Mock(return_value=(object(), object()))
    monkeypatch.setattr(boundary, "load_fuse_mhc", probe, raising=False)
    assert rms._fuse_mhc_available() is expected
    assert probe.call_count == int(expected)


def test_missing_adapter_fuse_mhc_keeps_separate_norm(monkeypatch):
    from hcu_adapter.kernels import mhc_boundary_triton as boundary
    from hcu_vllm_das import rms_int8 as rms

    monkeypatch.delattr(boundary, "load_fuse_mhc", raising=False)
    assert rms._fuse_mhc_available() is False
