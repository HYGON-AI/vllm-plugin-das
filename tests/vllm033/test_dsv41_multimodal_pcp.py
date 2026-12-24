"""Admission tests for DeepSeek V4.1 multimodal PCP."""


def test_multimodal_pcp_only_relaxes_the_upstream_mm_guard(monkeypatch):
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    from hcu_vllm_das.dsv41.pcp_replay import (
        MultimodalPCPManager,
        WindowBalancedPCPManager,
    )

    calls = []

    def record(config, supports_mm_inputs):
        calls.append((config, supports_mm_inputs))

    monkeypatch.setattr(PCPManager, "validate_config", staticmethod(record))

    config = object()
    WindowBalancedPCPManager.validate_config(config, True)
    MultimodalPCPManager.validate_config(config, True)

    assert calls == [(config, False), (config, False)]
