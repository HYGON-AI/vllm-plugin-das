# SPDX-License-Identifier: Apache-2.0
"""Portable checks for opt-in Qwen prefill layout selection."""
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.ops import gdn_layout, rms_norm_gated


@pytest.mark.parametrize("lens", [(32,), (1, 31, 65), (2, 20, 1088, 17842)])
def test_schedule(lens):
    d = 3
    bounds = (0, *torch.tensor(lens).cumsum(0).tolist())
    ids, offsets = gdn_layout._blocks(d, bounds)
    pairs = [(i, j) for i, n in enumerate((1,) * d + lens) for j in range(0, n, 32)]
    assert list(zip(ids, [32 * off for off in offsets])) == pairs


def test_launch_abi_and_device():
    assert not gdn_layout._compatible(SimpleNamespace(arg_names=("x", "state")))
    assert not gdn_layout._compatible(SimpleNamespace())
    assert gdn_layout._compatible(SimpleNamespace(arg_names=gdn_layout._EXPECTED_ARGS))
    assert gdn_layout.mixed_conv(None, torch.zeros(1), None, None, None, None, ()) is None


@pytest.mark.parametrize("enabled", [False, True])
def test_preserve_ordinary_norm(monkeypatch, enabled):
    monkeypatch.setattr(gdn_layout, "ENABLED", enabled)
    x = torch.randn(3, 32, 128)
    z = torch.randn(3, 12288)[:, 8192:].view_as(x)
    weight = torch.randn(128)

    def reference(x, z, weight, eps):
        assert x.ndim == (2 if enabled else 3)
        assert z.is_contiguous() == enabled
        return torch.nn.functional.rms_norm(x, (128,), weight, eps) * torch.nn.functional.silu(z)

    monkeypatch.setattr(rms_norm_gated, "_vllm_qwen_rmsnorm_gated_fallback", reference)
    y = rms_norm_gated._hcu_lightop_qwen_rmsnorm_gated_impl(x, z, weight, 1e-6)
    expected = torch.nn.functional.rms_norm(x, (128,), weight, 1e-6) * torch.nn.functional.silu(z)
    torch.testing.assert_close(y, expected)


def test_unsupported_projection_api():
    class Other:
        def _output_projection(self, different):
            return different

    original = Other._output_projection
    rms_norm_gated.install_grouped_projection(Other)
    assert Other._output_projection is original


@pytest.mark.parametrize("enabled", [True, False])
def test_weight_layout(monkeypatch, enabled):
    from vllm_hcu.platforms import envs

    monkeypatch.setattr(envs, "VLLM_USE_NN", enabled)
    w = torch.arange(8192 * 4).view(8192, 1, 4)
    assert gdn_layout._conv_weight(w) is w
    assert gdn_layout._conv_weight(w.transpose(0, 2)) is None
    assert gdn_layout._conv_weight(w[:, :, :3].contiguous()) is None
    adapted = gdn_layout._conv_weight(w.transpose(0, 2).contiguous())
    if enabled:
        assert torch.equal(adapted, w) and adapted.is_contiguous()
    else:
        assert adapted is None
