# SPDX-License-Identifier: Apache-2.0
"""Read the recorded DSV4.1 geometry using native v0.36 layer policies."""
from dataclasses import replace
import json
from pathlib import Path

import torch
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager, FullAttentionManager, SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec, KVCacheGroup, KVCacheLayerConfig, KVQuantMode, MLAAttentionSpec,
    SparseCacheRole,
)
from hcu_vllm_das.dsa_cache_layout import DraftCacheGroup


def swa_layer(*, sliding_window, extra_retained_tokens=0, bounded_replay=False,
              is_draft=False, **kwargs):
    layer = SlidingWindowManager.layer_config(
        MLAAttentionSpec(**kwargs), sliding_window=sliding_window,
        extra_retained_tokens=extra_retained_tokens, bounded_replay=bounded_replay)
    return replace(layer, is_draft=is_draft)


def ring_layer(**kwargs):
    return CircularBufferManager.layer_config(AttentionSpec(**kwargs))


def cache_group(names, layer):
    cls = DraftCacheGroup if layer.is_draft else KVCacheGroup
    return cls.from_layers(dict.fromkeys(names, layer))


def layer_configs(groups):
    return {name: KVCacheLayerConfig(g.manager_config, spec, is_draft=isinstance(g, DraftCacheGroup))
            for g in groups for name, spec in g.kv_cache_specs.items()}


def draft_group(groups, names, extra=5):
    swa = next(g for g in groups if issubclass(g.manager_cls, SlidingWindowManager))
    policy = swa.manager_config.replace_params(extra_retained_tokens=extra)
    return cache_group(names, KVCacheLayerConfig(policy, next(iter(swa.kv_cache_specs.values())),
                                               is_draft=True))


def real_groups():
    fixture = Path(__file__).with_name('fixtures') / 'dsv41_fp8_native_cache_groups.json'
    groups = []
    for group in json.loads(fixture.read_text()):
        layers = {}
        for name, record in group['layers'].items():
            data = dict(record['spec'])
            data['dtype'] = getattr(torch, data['dtype'].split('.')[-1])
            data['kv_quant_mode'] = KVQuantMode(data['kv_quant_mode'])
            if isinstance(data['block_stride_alignment'], dict):
                data['block_stride_alignment'] = MultipleOf(**data['block_stride_alignment'])
            assert not data.pop('is_draft')
            if record['kind'] == 'SlidingWindowMLASpec':
                layers[name] = swa_layer(**data)
            elif record['kind'] == 'CircularBufferSpec':
                layers[name] = ring_layer(**data)
            else:
                assert record['kind'] == 'MLAAttentionSpec'
                for key in ('attention_chunk_size', 'sliding_window', 'non_causal',
                            'non_causal_multi_token_decode'):
                    assert not data.pop(key)
                if data['cache_role']:
                    data['cache_role'] = SparseCacheRole(data['cache_role'])
                layers[name] = FullAttentionManager.layer_config(MLAAttentionSpec(**data))
        groups.append(KVCacheGroup.from_layers(layers))
    return groups
