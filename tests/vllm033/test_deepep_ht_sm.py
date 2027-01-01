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


@pytest.fixture(autouse=True)
def clear_normal_mnvl(monkeypatch):
    monkeypatch.delenv("DEEP_EP_NORMAL_MNVL", raising=False)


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
            x, scale = token_data if has_scales else (token_data, None)
            return x, scale, "meta", expert_topk_ids, expert_topk_weights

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
    assert out_scale.shape == (4, 1)
    assert torch.equal(out_x, x.to(torch.int8))
    assert meta == "meta" and ids == "ids" and weights == "w"

    empty = x[:0]
    out_x, out_scale, meta, ids, weights = FakePrepare()._receiver(
        None, False, empty, "ids", 8, [0], "w", None, qc_per_token, False
    )
    assert out_x is empty and out_scale is None
    assert meta == "meta" and ids == "ids" and weights == "w"
    assert len(quant_calls) == 1

    assert orig_defer_flags == [True, True]

    # The wrapper asks Core to defer even when the caller didn't: otherwise
    # Core would requantize the transported int8 tokens and discard the scales.
    q = torch.arange(64, dtype=torch.int8).reshape(4, 16)
    scales = torch.tensor([[0.25], [0.5], [1.0], [2.0]])
    for enabled, caller_defer, core_defer in (
        ("1", False, True),
        ("1", True, True),
        ("0", False, False),
    ):
        with monkeypatch.context() as env:
            env.setenv("VLLM_HCU_USE_CUSTOM_OPS", enabled)
            for rows in (4, 0):
                orig_defer_flags.clear()
                tokens = q[:rows], scales[:rows]
                rx, rx_scale, meta, ids, weights = FakePrepare()._receiver(
                    None, True, tokens, "ids", 8, [rows], "w", None,
                    qc_per_token, defer_input_quant=caller_defer,
                )
                assert orig_defer_flags == [core_defer]
                assert rx is tokens[0] and rx_scale is tokens[1]
                assert meta == "meta" and ids == "ids" and weights == "w"
                assert len(quant_calls) == 1

    # Non-per-token quant falls straight through unchanged.
    orig_defer_flags.clear()
    qc_per_tensor = SimpleNamespace(
        is_block_quantized=False,
        per_act_token_quant=False,
        quant_dtype=torch.int8,
        block_shape=None,
        is_scale_swizzled=False,
    )
    FakePrepare()._receiver(None, False, x, "ids", 8, [4], "w", None, qc_per_tensor, False)
    assert orig_defer_flags == [False]
    assert len(quant_calls) == 1


def test_deepep_ht_raises_nvl_and_rdma_buffer_capacity_for_high_sms(monkeypatch):
    class FakeConfig:
        def __init__(self, nvl_bytes: int, rdma_bytes: int):
            self._nvl = nvl_bytes
            self._rdma = rdma_bytes

        def get_nvl_buffer_size_hint(self, hidden_bytes: int, num_ranks: int):
            assert hidden_bytes == 8192 * 2 and num_ranks == 16
            return self._nvl

        def get_rdma_buffer_size_hint(self, hidden_bytes: int, num_ranks: int):
            assert hidden_bytes == 8192 * 2 and num_ranks == 16
            return self._rdma

    class FakeBuffer:
        num_sms = 24

        @staticmethod
        def set_num_sms(new_num_sms: int):
            FakeBuffer.num_sms = new_num_sms

        @staticmethod
        def get_dispatch_config(num_ranks: int):
            assert num_ranks == 16
            # Mirrors EP16/SM48 BF16 hidden=8192 exceeding default 1 GiB.
            return FakeConfig(1_174_932_992 if FakeBuffer.num_sms >= 48 else 587_466_496, 1_300_000_000)

        @staticmethod
        def get_combine_config(num_ranks: int):
            assert num_ranks == 16
            return FakeConfig(512_000_000, 147_002_368)

    fake_deep_ep = ModuleType("deep_ep")
    fake_deep_ep.Buffer = FakeBuffer
    monkeypatch.setitem(sys.modules, "deep_ep", fake_deep_ep)

    class FakeHTManager:
        def __init__(self):
            self.internode = True
            self.num_sms = 20
            self.world_size = 16
            self.hidden_bytes = 8192 * 2

        def _make_all2all_kwargs(self):
            return {
                "group": "g",
                "num_nvl_bytes": 1024 * 1024 * 1024,
                "num_rdma_bytes": 1024 * 1024 * 1024,
                "low_latency_mode": False,
                "num_qps_per_rank": 10,
                "explicitly_destroy": True,
            }

        def set_num_sms(self, num_sms: int):
            FakeBuffer.set_num_sms(num_sms)

    mod = ModuleType(deepep_ht_sm.TARGET_MODULE)
    mod.DeepEPHTAll2AllManager = FakeHTManager
    assert deepep_ht_sm.apply_to_module(mod) is True

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setenv("VLLM_HCU_DEEPEP_NUM_SMS", "48")
    kwargs = FakeHTManager()._make_all2all_kwargs()
    assert FakeBuffer.num_sms == 48
    assert kwargs["num_qps_per_rank"] == 24
    assert kwargs["num_nvl_bytes"] == 1_174_932_992
    assert kwargs["num_rdma_bytes"] == 1_300_000_000


def test_agrs_ep_idle_activation_succeeds_without_deep_ep(monkeypatch):
    from hcu_adapter.bridges import vllm_model_load
    from vllm.platforms import current_platform

    class _BlockDeepEP:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "deep_ep" or fullname.startswith("deep_ep."):
                raise ModuleNotFoundError("No module named 'deep_ep'", name="deep_ep")
            return None

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_PREFILL_DELAYER", raising=False)
    monkeypatch.delenv("VLLM_HCU_DEEPEP_NUM_SMS", raising=False)
    monkeypatch.setenv("VLLM_HCU_PREFILL_EP_IDLE", "1")

    # Remove cached modules so import_module(HT_PREPARE_MODULE) actually triggers import deep_ep.
    for mod_name in list(sys.modules):
        if (
            mod_name == "deep_ep"
            or mod_name.startswith("deep_ep.")
            or mod_name == deepep_ht_sm.HT_PREPARE_MODULE
        ):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    blocker = _BlockDeepEP()
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])

    registered = []
    monkeypatch.setattr(
        vllm_model_load,
        "register_post_model_load",
        lambda owner, cb: registered.append((owner, cb)),
    )

    spec = activation.extension_spec()
    spec.activate(SimpleNamespace(vllm_version="0.33.0", requested_capabilities=frozenset()))
    assert len(registered) == 1 and registered[0][0] == "das-hcu-prefill-ep-idle"

    registered.clear()
    spec.activate(
        SimpleNamespace(
            vllm_version="0.33.0",
            requested_capabilities=frozenset({"prefill-ep-idle"}),
        )
    )
    assert len(registered) == 1 and registered[0][0] == "das-hcu-prefill-ep-idle"


def _nvl_only_manager(monkeypatch, initial_mib, *, ranks, hidden_size, sms, hint):
    from vllm.distributed.device_communicators import all2all

    class Config:
        def get_nvl_buffer_size_hint(self, hidden_bytes, num_ranks):
            assert (hidden_bytes, num_ranks) == (hidden_size * 2, ranks)
            assert Buffer.num_sms == sms
            return hint

    class Buffer:
        num_sms = 24

        @classmethod
        def set_num_sms(cls, sms):
            cls.num_sms = sms

        get_dispatch_config = staticmethod(lambda ranks: Config())
        get_combine_config = staticmethod(lambda ranks: Config())

    class Manager:
        world_size = ranks
        hidden_bytes = hidden_size * 2
        top_k = 8
        num_sms = 20
        internode = ranks > 8
        cpu_group = object()
        _make_all2all_kwargs = all2all.DeepEPHTAll2AllManager._make_all2all_kwargs
        set_num_sms = all2all.DeepEPHTAll2AllManager.set_num_sms

    monkeypatch.setattr(all2all.envs, "VLLM_DEEPEP_BUFFER_SIZE_MB", initial_mib)
    monkeypatch.setattr(
        all2all.envs, "VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE", False
    )
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_DEEPEP_NUM_SMS", raising=False)
    monkeypatch.setitem(sys.modules, "deep_ep", SimpleNamespace(Buffer=Buffer))
    module = ModuleType(deepep_ht_sm.TARGET_MODULE)
    module.DeepEPHTAll2AllManager = Manager
    manager = Manager()
    baseline = manager._make_all2all_kwargs()
    assert baseline["num_nvl_bytes"] == initial_mib << 20
    assert deepep_ht_sm.apply_to_module(module)
    monkeypatch.setenv("VLLM_HCU_DEEPEP_NUM_SMS", str(sms))
    return manager, Buffer, baseline


@pytest.mark.parametrize("initial_mib", [1024, 2048])
def test_ep8_sm48_preserves_intranode_nvl_capacity(monkeypatch, initial_mib):
    manager, Buffer, baseline = _nvl_only_manager(
        monkeypatch, initial_mib, ranks=8, hidden_size=8192, sms=48, hint=768 << 20
    )
    assert baseline["num_rdma_bytes"] == 0
    assert manager._make_all2all_kwargs() == baseline
    assert Buffer.num_sms == 48


@pytest.mark.parametrize("initial_mib", [1024, 3072])
def test_ep16_sm84_mnvl_non_block_bf16_capacity(monkeypatch, initial_mib):
    monkeypatch.setenv("DEEP_EP_NORMAL_MNVL", "1")
    manager, Buffer, baseline = _nvl_only_manager(
        monkeypatch, initial_mib, ranks=16, hidden_size=3072, sms=84, hint=2_819_960_320
    )
    assert baseline["num_rdma_bytes"] == initial_mib << 20
    if initial_mib == 1024:
        with pytest.raises(
            ValueError, match=r"dispatch num_nvl_bytes.*hint=2819960320.*sms=84"
        ):
            manager._make_all2all_kwargs()
        assert manager.num_sms == 20
        assert Buffer.num_sms == 24
    else:
        assert manager._make_all2all_kwargs() == baseline
        assert manager.num_sms == Buffer.num_sms == 84


@pytest.mark.parametrize(
    ("raw", "expected_uses_rdma"),
    [
        ("1", False),
        ("true", False),
        ("t", False),
        ("T", False),
        ("yes", False),
        ("y", False),
        ("Y", False),
        ("on", False),
        (" t ", False),
        ("0", True),
        ("false", True),
        ("f", True),
        ("F", True),
        ("no", True),
        ("n", True),
        ("N", True),
        ("off", True),
        ("", True),
        ("   ", True),
    ],
)
def test_uses_rdma_matches_deepep_mnvl_bool_parser(
    monkeypatch, raw, expected_uses_rdma
):
    monkeypatch.setenv("DEEP_EP_NORMAL_MNVL", raw)
    assert deepep_ht_sm._uses_rdma({"num_rdma_bytes": 256 << 20}) is expected_uses_rdma
    assert (
        deepep_ht_sm._uses_rdma(
            {"num_rdma_bytes": 256 << 20, "low_latency_mode": True}
        )
        is True
    )


@pytest.mark.parametrize("raw", ["2", "maybe", "enabled"])
def test_uses_rdma_rejects_invalid_deepep_mnvl_bool(monkeypatch, raw):
    monkeypatch.setenv("DEEP_EP_NORMAL_MNVL", raw)
    with pytest.raises(ValueError, match="DEEP_EP_NORMAL_MNVL"):
        deepep_ht_sm._uses_rdma({"num_rdma_bytes": 256 << 20})


@pytest.mark.parametrize("key", ["num_nvl_bytes", "num_rdma_bytes"])
def test_internode_rejects_oversized_configured_buffers(key):
    config = _EP16Config(48, 128)
    buffer = SimpleNamespace(
        get_dispatch_config=lambda ranks: config,
        get_combine_config=lambda ranks: config,
    )
    manager = SimpleNamespace(world_size=16, hidden_bytes=16384, top_k=8)
    kwargs = {"num_nvl_bytes": 1024 << 20, "num_rdma_bytes": 256 << 20}
    kwargs[key] = 2048 << 20
    with pytest.raises(ValueError, match=rf"{key}=.*below INT_MAX"):
        deepep_ht_sm._ensure_buffer_capacity(
            manager, SimpleNamespace(Buffer=buffer), kwargs, 48
        )


class _EP16Config:
    def __init__(self, sms, recv_tokens=512, rdma_bytes=256 << 20):
        self.sms = sms
        self.recv_tokens = recv_tokens
        self.rdma_bytes = rdma_bytes

    def get_nvl_buffer_size_hint(self, hidden_bytes, num_ranks):
        assert num_ranks == 16
        per_lane = self.recv_tokens * (hidden_bytes + 1544) + 28
        return ((self.sms // 3 * 8 * per_lane + 127) // 128) * 128

    def get_rdma_buffer_size_hint(self, hidden_bytes, num_ranks):
        return self.rdma_bytes


@pytest.mark.parametrize("initial_mib", [1024, 2000])
def test_ep16_sm90_conservative_hint_still_fits(initial_mib):
    dispatch = _EP16Config(90)
    assert dispatch.get_nvl_buffer_size_hint(16384, 16) == 2_202_999_424
    buffer = SimpleNamespace(
        get_dispatch_config=lambda ranks: dispatch,
        get_combine_config=lambda ranks: _EP16Config(90, 128),
    )
    manager = SimpleNamespace(world_size=16, hidden_bytes=16384, top_k=8)
    kwargs = {"num_nvl_bytes": initial_mib << 20, "num_rdma_bytes": 256 << 20}
    deepep_ht_sm._ensure_buffer_capacity(
        manager, SimpleNamespace(Buffer=buffer), kwargs, 90
    )
    assert 2_022_119_040 <= kwargs["num_nvl_bytes"] < (1 << 31) - 1
    assert kwargs["num_nvl_bytes"] == (2000 if initial_mib == 2000 else 2046) << 20
    assert kwargs["num_rdma_bytes"] == 256 << 20


@pytest.mark.parametrize(
    ("phase", "required"), [("dispatch", 2_156_926_976), ("combine", 2_152_732_672)]
)
def test_ep16_sm96_rejected_before_buffer_creation(monkeypatch, phase, required):
    class Buffer:
        num_sms = 24

        @classmethod
        def set_num_sms(cls, sms):
            cls.num_sms = sms

        @classmethod
        def get_dispatch_config(cls, ranks):
            return _EP16Config(cls.num_sms, 512 if phase == "dispatch" else 128)

        @classmethod
        def get_combine_config(cls, ranks):
            return _EP16Config(cls.num_sms, 512 if phase == "combine" else 128)

    class Manager:
        world_size = 16
        hidden_bytes = 16384
        top_k = 8
        num_sms = 20

        def _make_all2all_kwargs(self):
            return {"num_nvl_bytes": 2000 << 20, "num_rdma_bytes": 256 << 20}

        def set_num_sms(self, sms):
            Buffer.set_num_sms(sms)

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setenv("VLLM_HCU_DEEPEP_NUM_SMS", "96")
    monkeypatch.setitem(sys.modules, "deep_ep", SimpleNamespace(Buffer=Buffer))
    module = ModuleType(deepep_ht_sm.TARGET_MODULE)
    module.DeepEPHTAll2AllManager = Manager
    deepep_ht_sm.apply_to_module(module)
    manager = Manager()
    with pytest.raises(
        ValueError, match=rf"{phase} num_nvl_bytes.*required={required}.*sms=96"
    ):
        manager._make_all2all_kwargs()
    assert manager.num_sms == 20
    assert Buffer.num_sms == 24


@pytest.mark.parametrize("rdma_bytes", [0, 256 << 20])
def test_unverified_oversized_hint_is_not_silently_clamped(rdma_bytes):
    config = _EP16Config(90, rdma_bytes=2_300_000_000)
    buffer = SimpleNamespace(
        get_dispatch_config=lambda ranks: config,
        get_combine_config=lambda ranks: config,
    )
    manager = SimpleNamespace(world_size=16, hidden_bytes=16384, top_k=8)
    kwargs = {"num_nvl_bytes": 1024 << 20, "num_rdma_bytes": rdma_bytes}
    kind = "num_rdma_bytes" if rdma_bytes else "num_nvl_bytes"
    with pytest.raises(ValueError, match=rf"{kind}.*VLLM_HCU_DEEPEP_NUM_SMS"):
        deepep_ht_sm._ensure_buffer_capacity(
            manager, SimpleNamespace(Buffer=buffer), kwargs, 90
        )
    assert kwargs == {"num_nvl_bytes": 1024 << 20, "num_rdma_bytes": rdma_bytes}
