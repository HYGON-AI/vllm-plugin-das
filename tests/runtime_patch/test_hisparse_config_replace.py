# SPDX-License-Identifier: Apache-2.0
"""Exercise the deployed wheel's config replacement on CPU, without models."""
import json
import pickle
from dataclasses import fields

import pytest
import torch
from transformers import PretrainedConfig
from vllm.config import KVTransferConfig, ModelConfig, SpeculativeConfig, VllmConfig
from vllm.config.utils import replace

from vllm_hcu.hisparse import alignment
from vllm_hcu.hisparse.upstream.runtime import ResolvedHiSparseConfig


@pytest.fixture
def config_factory(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    monkeypatch.delenv('VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK', raising=False)

    def no_device(*args, **kwargs):
        pytest.fail('config replacement must not initialize a GPU')

    monkeypatch.setattr(torch.cuda, '_lazy_init', no_device)
    monkeypatch.setattr(torch.cuda, 'current_device', no_device)
    # Bypass model discovery/download and engine setup, keeping the actual
    # wheel dataclasses, Pydantic validators, replace() and with_hf_config().
    for cls in (ModelConfig, SpeculativeConfig, VllmConfig):
        monkeypatch.setattr(cls, '__post_init__', lambda self, *a, **kw: None)
    monkeypatch.setattr(ModelConfig, 'get_model_arch_config', lambda self: None)
    monkeypatch.setattr(ModelConfig, 'verify_with_parallel_config', lambda *a: None)
    monkeypatch.setattr(ModelConfig, 'compute_hash', lambda self: 'cpu-model')
    monkeypatch.setattr(SpeculativeConfig, 'compute_hash', lambda self: self.method)

    def make(method='dspark', buffer_size=16384):
        model = ModelConfig(model='cpu-regression', tokenizer='cpu-regression',
                            skip_tokenizer_init=True, max_model_len=200000,
                            dtype=torch.float32)
        model.hf_config = PretrainedConfig(architectures=['CPURegressionModel'],
                                          num_nextn_predict_layers=4)
        model.hf_text_config = model.hf_config
        model.multimodal_config = None
        spec = (SpeculativeConfig(method=method, num_speculative_tokens=4,
                                 draft_model_config=model) if method else None)
        return VllmConfig(model_config=model, speculative_config=spec,
            kv_transfer_config=KVTransferConfig(kv_connector='HiSparseConnector',
                kv_role='kv_both', kv_connector_extra_config={
                    'implementation': 'upstream', 'host_pool_gib': 12,
                    'device_buffer_size': buffer_size}),
            additional_config={'hcu': {'enable_custom_sp': True}, 'user_key': 7})
    return make


@pytest.mark.parametrize('method,reprefillable,hash_lookahead', [
    (None, 0, 0), ('dspark', 0, 0), ('eagle3', 0, 1), ('mtp', 3, 4)])
@pytest.mark.parametrize('operation', ['replace', 'with_hf_config'])
def test_prepare_config_preserves_wheel_replacement(
        config_factory, method, reprefillable, hash_lookahead, operation):
    config = config_factory(method)
    assert alignment.prepare_config(config) is config
    if operation == 'replace':
        updated = replace(config)
    else:
        hf_config = PretrainedConfig(architectures=['UpdatedCPUModel'])
        updated = config.with_hf_config(hf_config)
        assert updated.model_config.hf_config is hf_config

    # Nested replacements must be safe too, even when called independently.
    updated = replace(updated, attention_config=replace(updated.attention_config),
                      cache_config=replace(updated.cache_config))
    updated = pickle.loads(pickle.dumps(updated))
    assert updated.additional_config == config.additional_config
    assert alignment.get_num_reprefillable_tokens(updated) == reprefillable
    assert alignment.get_num_hash_lookahead_tokens(updated) == hash_lookahead
    before = json.dumps(updated.additional_config, sort_keys=True)
    assert alignment.prepare_config(updated) is updated
    assert json.dumps(updated.additional_config, sort_keys=True) == before
    for obj in (config, config.attention_config, config.cache_config,
                updated, updated.attention_config, updated.cache_config):
        assert set(vars(obj)) <= {f.name for f in fields(obj)}
    assert updated.additional_config == config.additional_config
    assert updated.additional_config['hcu'] == {'enable_custom_sp': True}
    assert updated.additional_config['user_key'] == 7
    json.dumps(updated.additional_config)
    assert alignment.get_num_reprefillable_tokens(updated) == reprefillable
    assert alignment.get_num_hash_lookahead_tokens(updated) == hash_lookahead
    options = alignment.get_hisparse_config(updated)
    assert options.device_buffer_size == 16384
    assert options.eager_host_mirror is False
    resolved = ResolvedHiSparseConfig.from_vllm_config(updated, model_top_k=4)
    assert resolved.device_buffer_size == 16384


def test_sidecar_geometry_participates_in_real_vllm_hash(config_factory):
    first = alignment.prepare_config(config_factory(buffer_size=8192))
    second = alignment.prepare_config(config_factory(buffer_size=16384))
    assert first.compute_hash() != second.compute_hash()
    before = first.compute_hash()
    alignment.prepare_config(first)
    assert first.compute_hash() == before
