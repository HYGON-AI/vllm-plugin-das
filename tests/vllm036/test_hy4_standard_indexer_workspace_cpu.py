# SPDX-License-Identifier: Apache-2.0
"""Standard producer selects an owned cache while retaining snapshot behavior."""
from types import SimpleNamespace as NS

import pytest
import torch


def configuration(inner=False):
    target = NS(model_type='hy_v4', hy4_standard_vl=True)
    return NS(model_config=NS(
        hf_config=target if inner else NS(model_type='hy_v4_vl',
            architectures=['HYV4VLForConditionalGeneration'], text_config=target),
        dtype=torch.bfloat16, enforce_eager=True,
        multimodal_config=NS(get_limit_per_prompt=lambda kind: 0)),
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1,
            prefill_context_parallel_size=16, decode_context_parallel_size=1,
            data_parallel_size=1, enable_expert_parallel=True,
            all2all_backend='deepep_high_throughput', enable_dbo=False,
            enable_eplb=False, enable_elastic_ep=False, use_ubatching=False),
        speculative_config=NS(method='dfly'),
        kv_transfer_config=NS(kv_connector='MooncakeConnector',
            kv_connector_module_path='hcu_vllm_das.hy4_pcp_mooncake', kv_role='kv_producer'),
        cache_config=NS(cache_dtype='auto'),
        scheduler_config=NS(async_scheduling=False),
        attention_config=NS(hisparse_config=None), lora_config=None,
        use_v2_model_runner=True, compilation_config=NS(mode=0))


@pytest.mark.parametrize('mode', ['enabled_outer', 'enabled_inner', 'enabled_bf16',
    'enabled_standalone', 'standalone_decode',
    'off', 'master_off', 'kill', 'image', 'video', 'no_mm_limits', 'foreign_model',
    'consumer', 'foreign_owner', 'foreign_connector', 'other_spec',
    'hisparse', 'lora', 'pcp8', 'dcp', 'tp', 'dp', 'no_ep', 'eplb', 'dbo',
    'ubatching', 'async', 'graph', 'other_kv', 'old_runner'])
def test_standard_snapshot_indexer_constructor_selection(monkeypatch, mode):
    from hcu_vllm_das import hy4_indexer_backend as workspace
    from hcu_vllm_das.models.hy4_standard import attention
    from vllm import config

    cfg = configuration(mode == 'enabled_inner')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP', '1')
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    if mode == 'off':
        monkeypatch.setenv('VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP', '0')
    if mode == 'master_off':
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
    if mode == 'kill':
        monkeypatch.setenv('HCU_DISABLE_OPS', 'hy4_prefill_workspace')
    changes = {
        'enabled_bf16': (cfg.cache_config, 'cache_dtype', 'bfloat16'),
        'no_mm_limits': (cfg.model_config, 'multimodal_config', None),
        'foreign_model': (cfg.model_config.hf_config, 'model_type', 'other'),
        'consumer': (cfg.kv_transfer_config, 'kv_role', 'kv_consumer'),
        'foreign_owner': (cfg.kv_transfer_config, 'kv_connector_module_path', 'other'),
        'foreign_connector': (cfg.kv_transfer_config, 'kv_connector', 'other'),
        'standalone_decode': (cfg.parallel_config, 'prefill_context_parallel_size', 1),
        'other_spec': (cfg.speculative_config, 'method', 'mtp'),
        'hisparse': (cfg.attention_config, 'hisparse_config', object()),
        'lora': (cfg, 'lora_config', object()),
        'pcp8': (cfg.parallel_config, 'prefill_context_parallel_size', 8),
        'dcp': (cfg.parallel_config, 'decode_context_parallel_size', 2),
        'tp': (cfg.parallel_config, 'tensor_parallel_size', 2),
        'dp': (cfg.parallel_config, 'data_parallel_size', 16),
        'no_ep': (cfg.parallel_config, 'enable_expert_parallel', False),
        'eplb': (cfg.parallel_config, 'enable_eplb', True),
        'dbo': (cfg.parallel_config, 'enable_dbo', True),
        'ubatching': (cfg.parallel_config, 'use_ubatching', True),
        'async': (cfg.scheduler_config, 'async_scheduling', True),
        'graph': (cfg.model_config, 'enforce_eager', False),
        'other_kv': (cfg.cache_config, 'cache_dtype', 'fp8_ds_mla'),
        'old_runner': (cfg, 'use_v2_model_runner', False),
    }
    if mode in changes:
        owner, name, value = changes[mode]
        setattr(owner, name, value)
    if mode in ('enabled_standalone', 'standalone_decode'):
        cfg.kv_transfer_config = None
    if mode in ('image', 'video'):
        cfg.model_config.multimodal_config.get_limit_per_prompt = lambda kind: int(kind == mode)
    monkeypatch.setattr(config, 'get_current_vllm_config', lambda: cfg)
    calls = []

    def constructor(kind):
        def init(self, *args, **kwargs):
            torch.nn.Module.__init__(self)
            calls.append((kind, args, kwargs))
        return init

    monkeypatch.setattr(attention._STOCK_INDEXER, '__init__', constructor('native'))
    monkeypatch.setattr(workspace.HcuHY4WorkspaceIndexer, '__init__', constructor('workspace'))
    value = attention.HYV4SnapshotIndexer(7, prefix='model.layers.0.indexer')
    expected = 'workspace' if mode.startswith('enabled_') else 'native'
    assert calls == [(expected, (7,), {'prefix': 'model.layers.0.indexer'})]
    assert value.topk_snapshot is None


def test_bad_workspace_flag_fails_instead_of_silently_selecting_a_cache(monkeypatch):
    from hcu_vllm_das.models.hy4_standard import attention
    monkeypatch.setenv('VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP', 'invalid')
    monkeypatch.setattr(attention._STOCK_INDEXER, '__init__', lambda self: torch.nn.Module.__init__(self))
    with pytest.raises(ValueError, match='must be 0 or 1'):
        attention.HYV4SnapshotIndexer()
