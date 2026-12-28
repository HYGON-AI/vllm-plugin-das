# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual model binding functions without importing GPU runtimes."""
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das.dsv41 import prefill_wqb as wqb


class Attention:
    def _wq_b_proj(self, x, scale=None):
        return x


class Method:
    def process_weights_after_loading(self, layer):
        layer.finalized = True
        return layer


@pytest.fixture
def model(monkeypatch):
    cfg = NS(model_config=NS(enforce_eager=True), producer=True,
             parallel_config=NS(prefill_context_parallel_size=8, tensor_parallel_size=1))
    modules = {
        'hcu_vllm_das.environment': NS(optional_custom_ops_allowed=lambda: True),
        'hcu_vllm_das.dsa_prefill_pages': NS(
            is_layer_split_mooncake_producer=lambda c: c.producer, active_prefill_pages=Mock()),
        'hcu_vllm_das.fp4_indexer': NS(Fp4LayerSplitPcpAttention=Attention),
        'hcu_vllm_das.int8_wq_b': NS(HcuDSV41Int8LinearMethod=Method),
        'vllm': NS(_custom_ops=NS(scaled_int8_quant=Mock())),
        'humming.ops.hip_w8a8': NS(hip_w8a8_gemm=Mock(), pack_w8a8_n32=Mock()),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.version, 'hip', 'mock')
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    props = NS(gcnArchName='gfx938:xnack-', multi_processor_count=64)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda device: props)
    attn = Attention()
    attn.wq_b = NS(quant_method=Method(), weight=NS(is_cuda=True, device='cuda:0'))
    return cfg, attn


@pytest.mark.parametrize('cut', [0, 4, 20, 39])
def test_pack_only_full_batch_layers(model, cut, monkeypatch):
    cfg, _ = model
    monkeypatch.setattr(wqb, '_matches', lambda *_: True)
    monkeypatch.setattr(wqb, '_Projection', Mock())
    layers = [NS(attn=Attention()) for _ in range(40)]
    for layer in layers:
        layer.attn.wq_b = NS(quant_method=Method(), weight=NS(is_cuda=True, device='cuda:0'))
    core = NS(layers=layers, start_layer=0, end_layer=40,
              decoder_replay_layers=object(), decoder_replay_start=cut)
    wqb.bind(wqb.full_batch_layers(core), cfg, 'run')
    bound = [i for i, layer in enumerate(layers)
             if '_wq_b_proj' in vars(layer.attn)]
    assert bound == list(range(cut))
    assert len(core.layers) == 40


@pytest.mark.parametrize('override', [dict(decoder_replay_layers=None), dict(start_layer=1),
                                      dict(end_layer=13), dict(decoder_replay_start=-1),
                                      dict(decoder_replay_start=True), dict(decoder_replay_start=41)])
def test_keep_original_coverage_if_replay_unknown(override):
    core = NS(layers=list(range(40)), start_layer=0, end_layer=40,
              decoder_replay_layers=object(), decoder_replay_start=20)
    vars(core).update(override)
    assert wqb.full_batch_layers(core) is core.layers
    assert wqb.full_batch_layers(NS(layers=core.layers)) is core.layers


@pytest.mark.parametrize('eligible', [True, False])
def test_wqb_finalizes_before_install_and_preserves_result(monkeypatch, model, eligible):
    cfg, attn = model
    layer = attn.wq_b
    method = layer.quant_method
    factory = Mock()
    monkeypatch.setattr(wqb, '_Projection', factory)
    monkeypatch.setattr(wqb, '_matches', lambda obj, device: obj.finalized and eligible)
    assert method.process_weights_after_loading(layer=layer) is layer
    assert layer.finalized
    assert '_wq_b_proj' not in vars(attn)
    for _ in range(2):
        wqb.bind([NS(attn=attn), NS()], cfg, 'check')
    if eligible:
        assert attn._wq_b_proj is factory.return_value
        factory.assert_called_once()
        assert factory.call_args.args[-1] is True
    else:
        factory.assert_not_called()
        assert '_wq_b_proj' not in vars(attn)


@pytest.mark.parametrize('reason', ['consumer', 'tp', 'pcp', 'compiled'])
def test_no_registration_outside_eager_producer(model, reason):
    cfg, attn = model
    if reason == 'consumer':
        cfg.producer = False
    elif reason == 'tp':
        cfg.parallel_config.tensor_parallel_size = 2
    elif reason == 'pcp':
        cfg.parallel_config.prefill_context_parallel_size = 1
    else:
        cfg.model_config.enforce_eager = False
    layers = [NS(attn=attn)]
    wqb.bind(layers, cfg, 'run')
    assert '_wq_b_proj' not in vars(attn)


@pytest.mark.parametrize('offload', [NS(uva=NS(cpu_offload_gb=1)),
                                    NS(prefetch=NS(offload_group_size=2))])
def test_skip_packing_offloaded_weights(model, offload):
    cfg, attn = model
    cfg.offload_config = offload
    wqb.bind([NS(attn=attn)], cfg, 'run')
    assert '_wq_b_proj' not in vars(attn)
