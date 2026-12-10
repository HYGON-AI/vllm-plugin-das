# SPDX-License-Identifier: Apache-2.0
"""Real Plugin activation remains healthy across GDN qualification scopes."""
import pytest
import torch

from tests.vllm033.gdn_device_utils import canonical_gdn_runtime

pytestmark = pytest.mark.hcu


def test_activated_plugin_survives_gdn_qualification_scope(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("HCU GPU required")
    from vllm.plugins import load_general_plugins

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "hcu-aiter")
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "hcu-aiter")
    load_general_plugins()
    from hcu_vllm_das import extension, gdn_decode, gdn_prefill
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qwen
    from vllm.third_party.flash_linear_attention.ops import chunk

    assert gdn_prefill.install()
    assert gdn_decode.install()
    extension.check_health()
    incoming = (
        gdn_prefill._installed, gdn_decode._installed,
        qwen._resolve_gdn_prefill_backend,
        qwen.fused_sigmoid_gating_delta_rule_update,
        chunk.chunk_gated_delta_rule_fwd_h,
        op_registry_oot["ChunkGatedDeltaRule"],
        op_registry_oot["QwenGatedDeltaNetAttention"],
    )
    with canonical_gdn_runtime():
        assert gdn_prefill._installed is None
        assert gdn_decode._installed is None
        assert gdn_prefill.install()
        assert gdn_decode.install()
        extension.check_health()
    restored = (
        gdn_prefill._installed, gdn_decode._installed,
        qwen._resolve_gdn_prefill_backend,
        qwen.fused_sigmoid_gating_delta_rule_update,
        chunk.chunk_gated_delta_rule_fwd_h,
        op_registry_oot["ChunkGatedDeltaRule"],
        op_registry_oot["QwenGatedDeltaNetAttention"],
    )
    assert all(before is after for before, after in zip(incoming, restored))
    extension.check_health()
