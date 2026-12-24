"""Admission tests for DeepSeek V4.1 multimodal PCP."""

from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def config(monkeypatch):
    from vllm import envs
    from vllm.config import CUDAGraphMode

    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", True)
    monkeypatch.setenv("VLLM_HCU_DSV41_PCP_ATTENTION", "1")
    monkeypatch.setenv("VLLM_HCU_DSV41_PCP_PROFILE_WORKER", "1")
    return NS(
        parallel_config=NS(
            prefill_context_parallel_size=8, tensor_parallel_size=1, data_parallel_size=1,
            pipeline_parallel_size=1, decode_context_parallel_size=1,
            enable_expert_parallel=True, all2all_backend="deepep_high_throughput",
        ),
        model_config=NS(
            hf_config=NS(model_type="deepseek_v41", kv_source_layer_ids=[0, 2]),
            hf_text_config=NS(), supports_multimodal_inputs=True, enforce_eager=True,
            use_mla=True, is_encoder_decoder=False, quantization=None,
        ),
        kernel_config=NS(moe_backend="deep_gemm"), additional_config={},
        compilation_config=NS(cudagraph_mode=CUDAGraphMode.NONE),
        kv_transfer_config=None, speculative_config=None, lora_config=None,
    )


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_multimodal_runner_factory(config, monkeypatch, profile, split):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    from hcu_vllm_das import dsa_prefill_runner as runners
    from hcu_vllm_das.dsv41.w4a8_profile import W4A8ProfilePCPManager

    if split:
        config.additional_config["hcu_layer_split"] = {"enabled": True}
    if profile:
        config.model_config.quantization = "hcu_dsv41_ct_w4a8"

    def init(self, cfg, device):
        self.vllm_config = cfg
        self.model_config = cfg.model_config
        self.supports_mm_inputs = cfg.model_config.supports_multimodal_inputs

    monkeypatch.setattr(GPUModelRunner, "__init__", init)
    assert runners._needs_prefill_runner(config)
    runner = runners._create(config, "cpu")
    assert isinstance(runner, runners.LayerSplitPrefillRunnerMixin) == split
    manager = runner.pcp_manager_cls
    assert issubclass(manager, PCPManager)
    assert issubclass(manager, W4A8ProfilePCPManager) == profile
    manager.validate_config(config, True)
    config.lora_config = object()
    with pytest.raises(NotImplementedError, match="LoRA"):
        manager.validate_config(config, True)


def test_replicated_runner_only_matches_v41_multimodal_pcp(config):
    from hcu_vllm_das.dsa_prefill_runner import _needs_prefill_runner

    config.parallel_config.prefill_context_parallel_size = 1
    assert not _needs_prefill_runner(config)
    config.parallel_config.prefill_context_parallel_size = 8
    config.model_config.hf_config.model_type = "deepseek_v4"
    assert not _needs_prefill_runner(config)


def test_standalone_pcp4_is_text_only(config):
    from hcu_vllm_das import v41_pcp
    from hcu_vllm_das.dsa_cache_layer_split import split_config
    from hcu_vllm_das.dsa_prefill_runner import _needs_prefill_runner

    config.parallel_config.prefill_context_parallel_size = 4
    config.model_config.supports_multimodal_inputs = False
    assert not _needs_prefill_runner(config)
    config.additional_config["hcu_layer_split"] = {"enabled": True}
    assert split_config(config) == (4, (0, 2))
    config.model_config.supports_multimodal_inputs = True
    with pytest.raises(ValueError, match="PCP8"):
        split_config(config)
    config.additional_config.clear()
    with pytest.raises(ValueError, match="PCP8"):
        _needs_prefill_runner(config)
    with pytest.raises(ValueError, match="PCP8"):
        v41_pcp.validate_config(config)


def test_mooncake_producer_keeps_pcp4(config):
    from hcu_vllm_das.dsa_cache_layer_split import split_config
    from hcu_vllm_das.mooncake_layer_split import CONNECTOR, MODULE

    config.additional_config["hcu_layer_split"] = {"enabled": True}
    config.parallel_config.prefill_context_parallel_size = 4
    config.kv_transfer_config = NS(
        kv_role="kv_producer", kv_connector=CONNECTOR, kv_connector_module_path=MODULE,
    )
    assert split_config(config) == (4, (0, 2))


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
