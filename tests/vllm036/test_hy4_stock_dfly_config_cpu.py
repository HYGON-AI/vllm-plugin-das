# SPDX-License-Identifier: Apache-2.0
"""Real standard draft configuration on unmodified Core c440."""

import pickle
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das.models.hy4_standard.dfly_config import (
    derive_standard_dfly_config,
    resolve_dfly_width,
)
from vllm.transformers_utils.configs.hy_v4 import HYV4Config


def checkpoint():
    return HYV4Config(
        num_hidden_layers=78,
        dfly_num_hidden_layers=5,
        dfly_target_index_layer=[61, 65, 69, 73, 77],
        dfly_target_kv_layers=[61, 65, 69, 73, 77],
        dfly_mask_token_id=120009,
        dfly_block_size=7,
        num_nextn_predict_layers=0,
        layer_types=["deepseek_sparse_attention"] * 78,
        indexer_types=["full"] * 78,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [12, 10, 10],
        },
    )


def test_stock_core_checkpoint_derive_serialization():
    target = checkpoint()
    before = deepcopy(target.to_dict())
    draft = derive_standard_dfly_config(target)
    assert draft.model_type == "hy_v4_dfly"
    assert draft.to_dict()["model_type"] == "hy_v4_dfly"
    restored = type(draft).from_dict(pickle.loads(pickle.dumps(draft)).to_dict())
    assert restored.model_type == "hy_v4_dfly"
    assert restored.target_num_hidden_layers == 78 and restored.num_hidden_layers == 5
    assert restored.target_kv_layers == [61, 65, 69, 73, 77]
    assert restored.num_nextn_predict_layers == 0 and not restored.enable_ihc
    assert restored.rope_parameters["mrope_section"] == [12, 10, 10]
    assert target.to_dict() == before


@pytest.mark.parametrize("requested,expected", [(None, 6), (5, 5), (6, 6)])
def test_native_block_width_is_independent_of_draft_depth(requested, expected):
    assert resolve_dfly_width(checkpoint(), requested) == expected


@pytest.mark.parametrize("requested", [True, 0, 17, -1])
def test_invalid_native_width(requested):
    with pytest.raises(ValueError):
        resolve_dfly_width(checkpoint(), requested)


@pytest.fixture
def channel_fp8_dfly(monkeypatch):
    from hcu_vllm_das.models.hy_v4_flash import dfly_config as owned
    from hcu_vllm_das.quantization import hy4_channel_fp8 as quant

    hf = checkpoint()
    hf.hy4_standard_vl = True  # The text tower view of a standard VL producer.
    recipe = {'quant_method': 'compressed-tensors', 'format': 'float-quantized',
              'config_groups': {'experts': {
                  'weights': {'num_bits': 8, 'type': 'float', 'strategy': 'channel',
                              'symmetric': True, 'dynamic': False},
                  'input_activations': {'num_bits': 8, 'type': 'float', 'strategy': 'token',
                                        'symmetric': True, 'dynamic': True}}}}
    target = NS(hf_config=hf, hf_text_config=hf, get_vocab_size=lambda: hf.vocab_size,
                dtype=torch.bfloat16, enforce_eager=True,
                quantization=quant.NAME, model_arch_config=NS(quantization_config=recipe),
                model='hy4', model_weights=None, tokenizer='hy4', tokenizer_mode='auto',
                trust_remote_code=False, skip_tokenizer_init=True, allowed_local_media_path='',
                allowed_media_domains=None, seed=0, revision=None, code_revision=None,
                tokenizer_revision=None, max_model_len=8192, max_logprobs=20, config_format='auto')
    parallel = NS(tensor_parallel_size=1, pipeline_parallel_size=1,
                  decode_context_parallel_size=1, prefill_context_parallel_size=16,
                  data_parallel_size=1, data_parallel_rank=0, enable_expert_parallel=True,
                  all2all_backend='deepep_high_throughput', distributed_executor_backend='mp',
                  max_parallel_loading_workers=None, disable_custom_all_reduce=True,
                  ray_workers_use_nsight=False, placement_group=None)
    # Exercise the real post-init gates and derivation without checkpoint I/O.
    cls = owned.HCUDFlySpeculativeConfig
    spec = cls.__new__(cls)
    for name, field in cls.__pydantic_fields__.items():
        value = field.default if field.default_factory is None else field.default_factory()
        setattr(spec, name, deepcopy(value))
    spec.target_model_config, spec.target_parallel_config = target, parallel
    spec.create_draft_parallel_config = lambda *args: None
    monkeypatch.setattr(quant, '_is_hcu', lambda: True)
    monkeypatch.setattr(owned, 'ModelConfig',
                        lambda **kwargs: NS(**kwargs, hf_config=kwargs['hf_overrides'](None),
                                            get_vocab_size=lambda: hf.vocab_size))
    return spec


@pytest.mark.parametrize('selected', ['compressed-tensors', 'hcu_hy4_channel_fp8'])
def test_standard_pcp_dfly_preserves_channel_fp8_checkpoint(channel_fp8_dfly, selected):
    spec = channel_fp8_dfly
    spec.target_model_config.quantization = selected
    before = deepcopy(spec.target_model_config.model_arch_config.quantization_config)
    spec.__post_init__()
    assert spec.quantization == spec.draft_model_config.quantization == selected
    assert spec.draft_model_config.hf_config.dfly_target_model_type == 'hy_v4'
    assert spec.draft_parallel_config.prefill_context_parallel_size == 1
    assert not spec.draft_parallel_config.enable_expert_parallel
    assert spec.target_model_config.model_arch_config.quantization_config == before


def test_standard_pcp_dfly_preserves_w4a8_checkpoint(channel_fp8_dfly):
    spec = channel_fp8_dfly
    spec.target_model_config.quantization = 'hcu_hy4_ct_w4a8'
    recipe = spec.target_model_config.model_arch_config.quantization_config
    recipe['format'] = 'pack-quantized'
    scheme = recipe['config_groups']['experts']
    scheme['weights'].update(num_bits=4, type='int')
    scheme['input_activations']['type'] = 'int'
    spec.__post_init__()
    assert spec.draft_model_config.quantization == 'hcu_hy4_ct_w4a8'


@pytest.mark.parametrize('side,key,value', [
    ('weights', 'num_bits', 4), ('weights', 'type', 'int'),
    ('weights', 'strategy', 'group'), ('weights', 'dynamic', True),
    ('input_activations', 'dynamic', False), ('input_activations', 'type', 'int'),
])
def test_standard_dfly_rejects_mismatched_fp8_schema(channel_fp8_dfly, side, key, value):
    spec = channel_fp8_dfly
    recipe = spec.target_model_config.model_arch_config.quantization_config
    recipe['config_groups']['experts'][side][key] = value
    with pytest.raises(ValueError, match='admitted HY4 CT checkpoint recipe'):
        spec.__post_init__()


def test_standard_dfly_rejects_non_float_fp8_checkpoint(channel_fp8_dfly):
    spec = channel_fp8_dfly
    spec.target_model_config.model_arch_config.quantization_config['format'] = 'pack-quantized'
    with pytest.raises(ValueError, match='admitted HY4 CT checkpoint recipe'):
        spec.__post_init__()
