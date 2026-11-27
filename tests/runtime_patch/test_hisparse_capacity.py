# SPDX-License-Identifier: Apache-2.0
"""Residency admission checks; no device probe or tensor allocation."""
from types import ModuleType, SimpleNamespace as NS

import pytest

from vllm_hcu.patch.platform.framework_opt import patch_hisparse_capacity as patch


def config():
    return NS(model_config=NS(enforce_eager=True, max_model_len=12),
              cache_config=NS(enable_prefix_caching=False, num_gpu_blocks_override=None),
              scheduler_config=NS(async_scheduling=False), parallel_config=NS(),
              use_v2_model_runner=False, speculative_config=None,
              kv_transfer_config=NS(kv_connector='HiSparseConnector', kv_connector_extra_config={
                  'host_pool_gib': 24 / 2**30, 'resident_working_set_tokens': 4,
                  'reclaim_runtime_factory': 'test_runtime.factory'}))


def wheel():
    module = ModuleType(patch.TARGET_MODULE)
    def check(available_memory, get_needed_memory, max_model_len, estimate_max_model_len):
        if available_memory <= 0 or get_needed_memory() > available_memory:
            raise ValueError('native max_model_len exceeds GPU capacity')
    def single(vllm_config, kv_cache_spec, available_memory):
        return module._check_enough_kv_cache_memory(available_memory,
            lambda: vllm_config.model_config.max_model_len * 2,
            vllm_config.model_config.max_model_len, lambda memory: memory // 2)
    def multiple(vllm_config, kv_cache_specs, available_memory):
        for spec, available in zip(kv_cache_specs, available_memory):
            single(vllm_config, spec, available)
        return available_memory
    module._check_enough_kv_cache_memory = check
    module.check_enough_kv_cache_memory = single
    module.get_kv_cache_configs = multiple
    return module


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_GPU_BLOCK_RECLAIM', '1')
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')
    monkeypatch.setenv('VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK', '0')


def specs():
    return {'layer.attn': NS(cache_dtype_str='fp8_ds_mla', block_size=2)}


def test_capacity_uses_host_for_full_length_gpu_for_working_set_only():
    module = wheel()
    with pytest.raises(ValueError, match='native'):
        module.check_enough_kv_cache_memory(config(), specs(), 8)
    assert patch.apply_to_module(module)
    assert not patch.apply_to_module(module)
    module.check_enough_kv_cache_memory(config(), specs(), 8)
    # Every worker must fit; neither the budgets nor max length are modified.
    cfg = config()
    memory = [8, 8, 8, 8]
    assert module.get_kv_cache_configs(cfg, [specs()] * 4, memory) is memory
    assert cfg.model_config.max_model_len == 12 and memory == [8] * 4
    with pytest.raises(ValueError, match='working set'):
        module.get_kv_cache_configs(cfg, [specs()] * 4, [8, 8, 6, 8])
    # A standalone low-level call has no validated config: retain native check.
    with pytest.raises(ValueError, match='native'):
        module._check_enough_kv_cache_memory(8, lambda: 24, 12, lambda m: m // 2)


@pytest.mark.parametrize('problem', ['host', 'gpu', 'zero_gpu', 'prefix', 'async', 'v2',
                                    'graph', 'factory', 'budget', 'mixed', 'indexer',
                                    'residency_off', 'skip', 'override', 'multi'])
def test_capacity_refuses_unsupported_or_insufficient_resources(problem, monkeypatch):
    module = wheel(); patch.apply_to_module(module)
    cfg, spec, memory = config(), specs(), 8
    extra = cfg.kv_transfer_config.kv_connector_extra_config
    if problem == 'host': extra['host_pool_gib'] = 23 / 2**30
    elif problem == 'gpu': memory = 6
    elif problem == 'zero_gpu': memory = 0
    elif problem == 'prefix': cfg.cache_config.enable_prefix_caching = True
    elif problem == 'async': cfg.scheduler_config.async_scheduling = True
    elif problem == 'v2': cfg.use_v2_model_runner = True
    elif problem == 'graph': cfg.model_config.enforce_eager = False
    elif problem == 'factory': del extra['reclaim_runtime_factory']
    elif problem == 'budget': extra['resident_working_set_tokens'] = 0
    elif problem == 'mixed': spec['layer.attn'].cache_dtype_str = 'mamba'
    elif problem == 'indexer': spec = {'layer.indexer': next(iter(spec.values()))}
    elif problem == 'residency_off': monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '0')
    elif problem == 'skip': monkeypatch.setenv('VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK', '1')
    elif problem == 'override': cfg.cache_config.num_gpu_blocks_override = 1234
    else: cfg.kv_transfer_config.kv_connector = 'MultiConnector'
    with pytest.raises(ValueError):
        module.check_enough_kv_cache_memory(cfg, spec, memory)


def test_reclaim_off_keeps_native_check(monkeypatch):
    module = wheel(); patch.apply_to_module(module)
    monkeypatch.setenv('VLLM_HCU_HISPARSE_GPU_BLOCK_RECLAIM', '0')
    with pytest.raises(ValueError, match='native'):
        module.check_enough_kv_cache_memory(config(), specs(), 8)


def test_hisparse_explicit_startup_skip_keeps_allocation_budget_and_length(monkeypatch):
    module = wheel(); patch.apply_to_module(module)
    monkeypatch.setenv('VLLM_HCU_HISPARSE_GPU_BLOCK_RECLAIM', '0')
    monkeypatch.setenv('VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK', '1')
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '0')
    cfg = config()
    module.check_enough_kv_cache_memory(cfg, specs(), 8)
    assert cfg.model_config.max_model_len == 12
    monkeypatch.setenv('VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK', '0')
    with pytest.raises(ValueError, match='native'):
        module.check_enough_kv_cache_memory(cfg, specs(), 8)


@pytest.mark.parametrize('size', [None, '0', '0.0', '2'])
def test_hisparse_zero_host_offload_preserves_user_multi_connector(monkeypatch, size):
    import functools
    from test_platform_hcu_config import _make_arg_utils_module
    from vllm_hcu.patch.platform.core_fix import patch_engine_args
    for name in tuple(__import__('os').environ):
        if name.startswith('VLLM_HCU_HISPARSE_'):
            monkeypatch.delenv(name, raising=False)
    if size is not None:
        monkeypatch.setenv('VLLM_HCU_HISPARSE_HOST_OFFLOAD_GIB', size)
    module = _make_arg_utils_module()
    original = module.EngineArgs.create_engine_config
    children = [{'kv_connector': 'DecodeBenchConnector'}, {'kv_connector': 'HiSparseConnector'}]
    @functools.wraps(original)
    def create(self, *args, **kwargs):
        config = original(self, *args, **kwargs)
        config.kv_transfer_config = NS(kv_connector='MultiConnector', kv_role='kv_both',
                                       kv_connector_extra_config={'connectors': children.copy()})
        return config
    module.EngineArgs.create_engine_config = create
    patch_engine_args.apply_to_module(module)
    config = module.EngineArgs().create_engine_config()
    result = config.kv_transfer_config.kv_connector_extra_config['connectors']
    if size == '2':
        assert result[0]['kv_connector'] == 'OffloadingConnector'
        assert result[0]['kv_connector_extra_config']['cpu_bytes_to_use'] == 2 * 2**30
        result = result[1:]
    assert result == children
