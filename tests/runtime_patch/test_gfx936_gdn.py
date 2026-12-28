# SPDX-License-Identifier: Apache-2.0
"""Check ownership of the GDN mixed-output rewrite without HCU binaries."""

import functools
import sys
from unittest.mock import Mock

import pytest
import torch

from tests.fixtures.gfx936 import load_provider, stub_fusion_binaries


@pytest.fixture
def fusion(monkeypatch):
    stub_fusion_binaries(monkeypatch)
    gdn = load_provider(monkeypatch, "gdn")
    monkeypatch.setattr(gdn.henvs, "optional_custom_op_enabled", lambda: True)
    monkeypatch.setattr(gdn, "eager", lambda tensor: True)
    monkeypatch.setattr(sys.modules[__name__], "_gfx936_gdn_join", None, raising=False)
    return gdn.Gdn(gdn.Policy("gdn", Mock()))


@pytest.mark.parametrize("wrapped", [False, True])
def test_gdn_preserves_existing_wrapper(fusion, wrapped):
    class Attention:
        def _forward_core(self, core_attn_out_decode, core_attn_out_non_spec,
                          core_attn_out, num_actual_tokens, spec_sequence_masks=None):
            core_attn_out_non_spec = torch.cat(
                [core_attn_out_decode, core_attn_out_non_spec], dim=1
            )
            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)

    native = Attention._forward_core
    if wrapped:
        @functools.wraps(native)
        def wrapper(self, decode, prefill, output, count):
            native(self, decode, prefill, output, count)
            output.add_(7)

        Attention._forward_core = wrapper

    fusion.install_gdn(Attention)
    # The packaged 37-row policy uses native_cat and runs directly on CPU.
    expected = torch.arange(37).view(37, 1, 1)
    output = torch.empty_like(expected)
    decode, prefill = expected.unsqueeze(0).split([1, 36], dim=1)
    Attention()._forward_core(decode, prefill, output, 37)
    if wrapped:
        assert Attention._forward_core is wrapper
        torch.testing.assert_close(output, expected + 7)
        fusion.policy.audit.observe.assert_not_called()
    else:
        assert Attention._forward_core is not native
        torch.testing.assert_close(output, expected)
        fusion.policy.audit.observe.assert_called_once_with("gdn_join", 37, "")


def test_gdn_rejects_changed_call_sites(fusion):
    class Attention:
        def _forward_core(self):
            pass

    with pytest.raises(RuntimeError, match="GDN mixed-output call sites changed"):
        fusion.install_gdn(Attention)
