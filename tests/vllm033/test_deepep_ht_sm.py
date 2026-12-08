# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU unit tests for DeepEP HT non-DBO SM budget binding on vLLM 0.33."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from hcu_vllm_das import deepep_ht_sm
from hcu_vllm_das import environment as env
from hcu_vllm_das import prefill_dp_activation as activation


def test_deepep_num_sms_env_parsing_and_validation(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_DEEPEP_NUM_SMS", raising=False)
    assert env.deepep_num_sms() is None

    monkeypatch.setenv("VLLM_HCU_DEEPEP_NUM_SMS", "   ")
    assert env.deepep_num_sms() is None

    monkeypatch.setenv("VLLM_HCU_DEEPEP_NUM_SMS", "48")
    assert env.deepep_num_sms() == 48

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert env.deepep_num_sms() is None

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    for invalid in ("0", "-6", "20", "21", "abc"):
        monkeypatch.setenv("VLLM_HCU_DEEPEP_NUM_SMS", invalid)
        with pytest.raises(ValueError, match="VLLM_HCU_DEEPEP_NUM_SMS"):
            env.deepep_num_sms()


def test_deepep_ht_binds_buffer_num_sms_before_shared_buffer_creation(monkeypatch):
    events = []

    class FakeBuffer:
        num_sms = 24

        @staticmethod
        def set_num_sms(new_num_sms: int):
            FakeBuffer.num_sms = new_num_sms
            events.append(("set_num_sms", new_num_sms))

        def __init__(self, **kwargs):
            events.append(("Buffer.__init__", FakeBuffer.num_sms, dict(kwargs)))

    fake_deep_ep = ModuleType("deep_ep")
    fake_deep_ep.Buffer = FakeBuffer
    monkeypatch.setitem(sys.modules, "deep_ep", fake_deep_ep)

    class FakeHTManager:
        def __init__(self, internode=False):
            self.internode = internode
            self.num_sms = 20

        def _make_all2all_kwargs(self):
            return {
                "group": "g",
                "num_nvl_bytes": 1024,
                "num_rdma_bytes": 512 if self.internode else 0,
                "low_latency_mode": False,
                "num_qps_per_rank": self.num_sms // 2 if self.internode else 1,
                "explicitly_destroy": True,
            }

        def get_handle(self):
            kwargs = self._make_all2all_kwargs()
            return FakeBuffer(**kwargs)

        def set_num_sms(self, num_sms: int):
            if num_sms > self.num_sms:
                num_sms = self.num_sms
            FakeBuffer.set_num_sms(num_sms)

    mod = ModuleType(deepep_ht_sm.TARGET_MODULE)
    mod.DeepEPHTAll2AllManager = FakeHTManager

    assert deepep_ht_sm.apply_to_module(mod) is True
    assert deepep_ht_sm.apply_to_module(mod) is False

    # Unset env preserves default 24 SMs (no Buffer.set_num_sms call).
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_DEEPEP_NUM_SMS", raising=False)
    mgr_default = FakeHTManager(internode=False)
    mgr_default.get_handle()
    assert events == [("Buffer.__init__", 24, mgr_default._make_all2all_kwargs())]
    events.clear()

    # Intranode explicit override binds Buffer.num_sms BEFORE Buffer.__init__.
    monkeypatch.setenv("VLLM_HCU_DEEPEP_NUM_SMS", "48")
    mgr_intra = FakeHTManager(internode=False)
    mgr_intra.get_handle()
    assert mgr_intra.num_sms == 48
    assert events[0] == ("set_num_sms", 48)
    assert events[1][0] == "Buffer.__init__"
    assert events[1][1] == 48
    assert events[1][2]["num_qps_per_rank"] == 1
    events.clear()

    # Internode explicit override also updates num_qps_per_rank = sms // 2.
    monkeypatch.setenv("VLLM_HCU_DEEPEP_NUM_SMS", "36")
    mgr_inter = FakeHTManager(internode=True)
    mgr_inter.get_handle()
    assert mgr_inter.num_sms == 36
    assert events[0] == ("set_num_sms", 36)
    assert events[1][1] == 36
    assert events[1][2]["num_qps_per_rank"] == 18
    events.clear()

    # Manager.set_num_sms does not clamp override down to upstream's 20.
    mgr_inter.set_num_sms(20)
    assert events == [("set_num_sms", 36)]


def test_extension_activation_gates_deepep_ht_sm(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_PREFILL_DELAYER", raising=False)
    monkeypatch.delenv("VLLM_HCU_PREFILL_EP_IDLE", raising=False)
    monkeypatch.delenv("VLLM_HCU_DEEPEP_NUM_SMS", raising=False)

    applied = []
    monkeypatch.setattr(deepep_ht_sm, "apply", lambda: applied.append(True))

    spec = activation.extension_spec()
    assert "deepep-ht-sm" in spec.capabilities

    spec.activate(SimpleNamespace(vllm_version="0.33.0", requested_capabilities=frozenset()))
    assert applied == []

    with pytest.raises(ValueError, match="VLLM_HCU_DEEPEP_NUM_SMS"):
        spec.activate(
            SimpleNamespace(
                vllm_version="0.33.0",
                requested_capabilities=frozenset({"deepep-ht-sm"}),
            )
        )

    monkeypatch.setenv("VLLM_HCU_DEEPEP_NUM_SMS", "48")
    spec.activate(
        SimpleNamespace(
            vllm_version="0.33.0",
            requested_capabilities=frozenset({"deepep-ht-sm"}),
        )
    )
    assert applied == [True]


def test_deepep_ht_receiver_honors_per_act_token_quant(monkeypatch):
    import torch

    quant_calls = []

    def fake_quantize(x, scale, *, quant_dtype, per_act_token_quant, block_shape, is_scale_swizzled):
        quant_calls.append((quant_dtype, per_act_token_quant, block_shape))
        return x.to(torch.int8), torch.ones((x.shape[0], 1), dtype=torch.float32)

    orig_defer_flags = []

    class FakePrepare:
        def _receiver(
            self,
            event,
            has_scales,
            token_data,
            expert_topk_ids,
            num_experts,
            expert_num_tokens_per_expert_list,
            expert_topk_weights,
            a1_scale,
            quant_config,
            defer_input_quant,
        ):
            orig_defer_flags.append(defer_input_quant)
            return token_data, None, "meta", expert_topk_ids, expert_topk_weights

    mod = ModuleType(deepep_ht_sm.HT_PREPARE_MODULE)
    mod.DeepEPHTPrepareAndFinalize = FakePrepare
    mod.moe_kernel_quantize_input = fake_quantize

    assert deepep_ht_sm.apply_ht_per_token_quant_to_module(mod) is True
    assert deepep_ht_sm.apply_ht_per_token_quant_to_module(mod) is False

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    x = torch.randn((4, 16), dtype=torch.bfloat16)
    qc_per_token = SimpleNamespace(
        is_block_quantized=False,
        per_act_token_quant=True,
        quant_dtype=torch.int8,
        block_shape=None,
        is_scale_swizzled=False,
    )
    out_x, out_scale, meta, ids, weights = FakePrepare()._receiver(
        None, False, x, "ids", 8, [4], "w", None, qc_per_token, False
    )
    assert orig_defer_flags == [True]
    assert quant_calls == [(torch.int8, True, None)]
    assert out_x.dtype == torch.int8
    assert out_scale.dtype == torch.float32
    assert meta == "meta" and ids == "ids" and weights == "w"

    # Non-per-token quant falls straight through unchanged.
    qc_per_tensor = SimpleNamespace(
        is_block_quantized=False,
        per_act_token_quant=False,
        quant_dtype=torch.int8,
        block_shape=None,
        is_scale_swizzled=False,
    )
    FakePrepare()._receiver(None, False, x, "ids", 8, [4], "w", None, qc_per_tensor, False)
    assert orig_defer_flags == [True, False]
    assert len(quant_calls) == 1

