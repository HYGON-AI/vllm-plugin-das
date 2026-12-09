"""Bound Graph admission to one topology; retain the native TP/DP owner."""

from copy import deepcopy
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.models.hy_v4_flash import tp_dp_graph as graph
from hcu_vllm_das.models.hy_v4_flash import tp_dp_runtime as runtime
from hcu_vllm_das.models.hy_v4_flash import quantization


SPEC = importlib.util.spec_from_file_location('parallel_pd_graph_fixture',
    Path(__file__).resolve().parents[1] / 'models/hy_v4/test_flash_parallel_pd_experimental.py')
FIXTURE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FIXTURE)


def configuration():
    from vllm.config.parallel import ParallelConfig
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    cfg = FIXTURE.configuration('tp_dp', 4, 1, 2)
    cfg.parallel_config = ParallelConfig(tensor_parallel_size=4,
        data_parallel_size=2, data_parallel_size_local=2)
    cfg.kv_transfer_config = None
    cfg.model_config.enforce_eager = False
    cfg.cache_config.enable_prefix_caching = True
    cfg.additional_config['hy4_flash_tp_dp_graph'] = True
    cfg.compilation_config = NS(mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE, cudagraph_mm_encoder=False)
    return cfg


def test_native_topology_and_graph_owners_admit_without_mutation(monkeypatch):
    from vllm.compilation import breakable_cudagraph

    monkeypatch.setattr(breakable_cudagraph, 'is_breakable_cudagraph_enabled', lambda: False)
    cfg = configuration()
    before = deepcopy(cfg)
    runtime.validate_config(cfg)
    assert quantization.validate_w4a8_execution(cfg)
    assert cfg == before


@pytest.mark.parametrize('section,field,value', [
    ('parallel_config', 'tensor_parallel_size', 2),
    ('parallel_config', 'data_parallel_size', 4),
    ('parallel_config', 'data_parallel_size_local', 1),
    ('parallel_config', 'enable_expert_parallel', True),
    ('parallel_config', 'pipeline_parallel_size', 2),
    ('parallel_config', 'prefill_context_parallel_size', 8),
    ('parallel_config', 'decode_context_parallel_size', 2),
    ('parallel_config', 'enable_dbo', True),
    ('parallel_config', 'enable_eplb', True),
    ('parallel_config', 'all2all_backend', 'deepep_low_latency'),
    ('model_config', 'enforce_eager', True),
    ('model_config', 'quantization', 'fp8'),
    ('model_config', 'multimodal_config', NS(language_model_only=False)),
    ('cache_config', 'enable_prefix_caching', False),
    ('cache_config', 'cache_dtype', 'auto'),
    ('kernel_config', 'moe_backend', 'deep_gemm'),
    ('kernel_config', 'ir_op_priority', NS(rms_norm=['vllm_c'], fused_add_rms_norm=['native'])),
    ('attention_config', 'hisparse_config', NS()),
    (None, 'speculative_config', NS()),
    (None, 'kv_transfer_config', NS(kv_connector='MooncakeConnector')),
    (None, 'lora_config', NS()),
    (None, 'use_v2_model_runner', False),
    ('compilation_config', 'mode', NS(name='NONE')),
    ('compilation_config', 'cudagraph_mode', NS(name='FULL')),
    ('compilation_config', 'cudagraph_mm_encoder', True),
])
def test_unqualified_composition_is_rejected(section, field, value):
    cfg = configuration()
    setattr(getattr(cfg, section) if section else cfg, field, value)
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


def test_default_eager_and_explicit_opt_in_remain_separate():
    cfg = configuration()
    cfg.additional_config.pop('hy4_flash_tp_dp_graph')
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)
    cfg.model_config.enforce_eager = True
    runtime.validate_config(cfg)
    assert quantization.validate_w4a8_execution(cfg) is False
    cfg.additional_config['hy4_flash_tp_dp_graph'] = '1'
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


def test_breakable_graph_is_not_admitted():
    with pytest.raises(ValueError):
        graph.validate_config(configuration(), breakable=True)


def native_pd_configuration(monkeypatch):
    cfg = configuration()
    cfg.kv_transfer_config = FIXTURE.configuration('tp_dp', 4, 1, 2).kv_transfer_config
    cfg.kv_transfer_config.kv_role = 'kv_consumer'
    for name in ('HCU_HY4_FLASH_EXPERIMENTAL_PD',
                 'HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD',
                 'HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD_GRAPH'):
        monkeypatch.setenv(name, '1')
    return cfg


def test_native_pd_graph_keeps_core_owners_and_configuration(monkeypatch):
    from hcu_vllm_das.models.hy_v4_flash import pd_runtime
    from vllm.compilation import breakable_cudagraph

    monkeypatch.setattr(breakable_cudagraph, 'is_breakable_cudagraph_enabled', lambda: False)
    cfg = native_pd_configuration(monkeypatch)
    before = deepcopy(cfg)
    assert pd_runtime.parallel_pd_enabled(cfg)
    runtime.validate_config(cfg)
    assert quantization.validate_w4a8_execution(cfg)
    assert cfg == before


@pytest.mark.parametrize('name', [
    'HCU_HY4_FLASH_EXPERIMENTAL_PD',
    'HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD',
    'HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD_GRAPH',
])
def test_native_pd_graph_requires_each_explicit_gate(monkeypatch, name):
    cfg = native_pd_configuration(monkeypatch)
    monkeypatch.delenv(name)
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('field,value', [
    ('kv_role', 'kv_producer'),
    ('kv_role', 'kv_both'),
    ('kv_connector', 'NixlConnector'),
    ('kv_connector_module_path', 'private.connector'),
])
def test_native_pd_graph_rejects_other_roles_and_transports(monkeypatch, field, value):
    cfg = native_pd_configuration(monkeypatch)
    setattr(cfg.kv_transfer_config, field, value)
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


def test_native_pd_graph_keeps_breakable_graph_excluded(monkeypatch):
    with pytest.raises(ValueError):
        graph.validate_config(native_pd_configuration(monkeypatch), breakable=True)
