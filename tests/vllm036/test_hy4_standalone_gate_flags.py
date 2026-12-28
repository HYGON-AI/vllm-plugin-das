# SPDX-License-Identifier: Apache-2.0
"""Exercise the independent gated MLA switches without loading HY4 weights."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.mark.parametrize(('device', 'overlap', 'reuse'), [
    ('cpu', False, False), ('cpu', False, True),
    ('cpu', True, False), ('cpu', True, True),
    pytest.param('cuda', True, True, marks=[pytest.mark.hcu, pytest.mark.gfx938]),
])
def test_gate_overlap_and_mla_output_reuse_are_independent(monkeypatch, device, overlap, reuse):
    if device == 'cuda':
        if (torch.version.hip is None or not torch.cuda.is_available()
                or not torch.cuda.get_device_properties(0).gcnArchName.startswith('gfx938')):
            pytest.skip('requires gfx938')
        lightop = pytest.importorskip('lightop.quant')

    from vllm import config
    from hcu_vllm_das import hy4_dense_fusion
    from hcu_vllm_das.models.hy4_standard import attention

    for flag in ('STRIDED_MROPE', 'SHARE_QUERY_INT8', 'FUSED_INDEXER_FP8'):
        monkeypatch.setenv(f'HCU_VLLM_HY4_{flag}', '0')
    monkeypatch.setenv('HCU_VLLM_HY4_GATED_OUTPUT_QUANT', '1')
    monkeypatch.setenv('HCU_VLLM_HY4_GATE_OVERLAP', str(int(overlap)))
    monkeypatch.setenv('HCU_VLLM_HY4_REUSE_MLA_OUTPUT', str(int(reuse)))
    cfg = NS(kv_transfer_config=None, model_config=NS(enforce_eager=True),
             scheduler_config=NS(async_scheduling=False),
             parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1,
                                prefill_context_parallel_size=16,
                                decode_context_parallel_size=1, data_parallel_size=1))
    monkeypatch.setattr(config, 'get_current_vllm_config', lambda: cfg)
    monkeypatch.setattr(hy4_dense_fusion, 'enabled', lambda cfg: True)

    width = 16384 if device == 'cuda' else 8
    hidden = torch.full((1024, width), 0.5, dtype=torch.bfloat16, device=device)
    raw_output = torch.arange(width, dtype=torch.float32, device=device).to(torch.bfloat16)
    raw_output = raw_output.div(width).expand_as(hidden).contiguous()
    logits = torch.tensor([42., 41., 0., 2., 1.], device=device)
    topk = []
    ready = []
    gate_streams = []

    if device == 'cpu':
        waits = []
        main = NS(wait_stream=lambda stream: waits.append('main'))
        aux = NS(wait_stream=lambda stream: waits.append('aux'))
        monkeypatch.setattr(attention, '_gate_stream', lambda dev: aux)
        monkeypatch.setattr(torch.cuda, 'current_stream', lambda dev: main)
        monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
        monkeypatch.setattr(torch.Tensor, 'record_stream', lambda self, stream: None)
    else:
        main = torch.cuda.current_stream(hidden.device)
        aux = attention._gate_stream(hidden.device)

    class Gate:
        bias = None

        def __call__(self, states):
            gate_streams.append(torch.cuda.current_stream(states.device))
            return states * 0.5, None

    class MLA:
        impl = NS(record_logical_topk_ready=lambda: ready.append(True))

        def __call__(self, *args, output_shape):
            assert output_shape == raw_output.shape
            return raw_output

    def init(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.gated_mla = self.is_sparse = True
        self.use_hpc_gated_mla = self.skip_topk = False
        self.linear_gate = Gate()
        self.indexer = lambda *args: topk.append(logits[2:].topk(2).indices)
        self.indexer_rope_emb = None
        self.mla_attn = MLA()

    monkeypatch.setattr(attention, '_BOUND_INIT', init)
    layer = attention.HYV4StandardAttention(config=NS(gating_type='elementwise'))
    assert (layer._indexer_and_attn.__func__ is layer._indexer_and_attn_with_gate.__func__) == (overlap or reuse)
    layer.use_hpc_gated_mla = True
    out = torch.empty_like(raw_output)
    layer._indexer_and_attn(hidden, None, None, None, None, None, out)
    assert (out.data_ptr() == raw_output.data_ptr()) == reuse
    assert ready == [True] and len(topk) == 1 and topk[0].tolist() == [1, 2]

    actual = layer._quantize_gated_output(hidden, None, out)
    expected = raw_output * (hidden * 0.5).sigmoid()
    assert gate_streams == [aux if device == 'cuda' and overlap else main]
    if device == 'cpu':
        assert waits == (['aux', 'main'] if overlap else [])
        assert torch.equal(actual, expected)
    else:
        codes, scales = lightop.per_token_quant_int8(expected)
        assert torch.equal(actual.data, codes)
        assert torch.equal(actual.scale, scales)
