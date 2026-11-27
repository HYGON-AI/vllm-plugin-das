# SPDX-License-Identifier: Apache-2.0
"""Native W8A8/SiTU and Graph parity for packed SP shared inputs."""
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import _kimi_k3_activation_quant as fusion
from vllm_hcu.patch.worker.op_opt import _kimi_k3_sp_shared_quant as transport


class NativeLinear:
    def __init__(self, input_width, output_width):
        self.weight = torch.randint(-8, 8, (output_width, input_width),
                                    dtype=torch.int8, device='cuda')
        self.weight_scale = torch.rand(output_width, 1, device='cuda') * .01
        self.input_size_per_partition = input_width
        self.quant_method = NS(supports_quanted_inputs=lambda: True)

    def _forward_with_hcu_quanted(self, x, pair):
        from vllm_hcu.model_executor.layers.quantization.int8_runtime import apply_int8_linear
        return apply_int8_linear(x, self.weight, self.weight_scale, torch.bfloat16,
                                 x_and_scale_quanted=pair), None

    def __call__(self, x):
        return self._forward_with_hcu_quanted(x, None)


@pytest.mark.hcu
@pytest.mark.parametrize('full_rows', [4, 20, 128])
@pytest.mark.parametrize('amplitude', [1., 20.])
def test_native_shared_packed_pair_and_changed_input_graph(monkeypatch, full_rows, amplitude):
    if not torch.cuda.is_available():
        pytest.skip('requires one free HCU')
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.model_executor.layers.quantization.kimi_k3_situ import SituAndMul
    monkeypatch.setenv('VLLM_HCU_K3_FUSED_ACT_QUANT', '1')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('VLLM_HCU_USE_FUSED_RMS_QUANT', '1')
    monkeypatch.setenv('VLLM_HCU_K3_SP_SHARED_QUANT_GATHER', '1')
    torch.manual_seed(170 + full_rows)
    tp, width, rank = 4, 7168, 2
    rows = full_rows // tp
    full = torch.randn(full_rows, width, dtype=torch.bfloat16, device='cuda') * amplitude
    full[-1].zero_()
    pair = per_token_quant_int8(full)
    local = full[rank * rows:(rank + 1) * rows]
    local_pair = tuple(t[rank * rows:(rank + 1) * rows] for t in pair)
    layer = NS(gate_up_proj=NativeLinear(width, 12288),
               down_proj=NativeLinear(6144, width), act_fn=SituAndMul(4., 25.))
    def reference():
        return layer.down_proj(layer.act_fn(layer.gate_up_proj(full)[0]))[0]
    def pipeline():
        def gather(packet, size):
            assert size == tp and packet.dtype == torch.int8
            return torch.cat([transport.pack_pair(tuple(t[r * rows:(r + 1) * rows] for t in pair))
                              for r in range(tp)])
        with fusion.source_scope(local, local_pair):
            result = transport.try_shared_mlp(layer, local, tp, gather)
        assert result is not None
        return result
    for _ in range(2):
        assert torch.equal(pipeline(), reference())
    with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
        actual = pipeline()
    full.mul_(.7)
    full[:, 0].add_(.25)
    changed = per_token_quant_int8(full)
    pair[0].copy_(changed[0]); pair[1].copy_(changed[1])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(actual, reference())


@pytest.mark.hcu
def test_native_dsa_q_norm_strided_1536_and_changed_input_graph(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip('requires one free HCU')
    from lightop.quant import per_token_quant_int8
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm_hcu.ops.rms_norm import HcuRMSNorm
    for key in ['VLLM_HCU_K3_FUSED_ACT_QUANT', 'VLLM_HCU_USE_CUSTOM_OPS',
                'VLLM_HCU_USE_FUSED_RMS_QUANT', 'VLLM_HCU_USE_CUSTOM_RMS_NORM']:
        monkeypatch.setenv(key, '1')
    torch.manual_seed(316)
    with set_current_vllm_config(VllmConfig()):
        norm = HcuRMSNorm(1536, dtype=torch.bfloat16).cuda().eval()
    norm._forward_method = norm.forward_hip
    packed_qkv = torch.randn(128, 2112, device='cuda', dtype=torch.bfloat16)
    x = packed_qkv[:, :1536]
    assert not x.is_contiguous()
    def check(result):
        y, pair = result
        expected = norm(x)
        q, scale = per_token_quant_int8(expected)
        assert torch.equal(y, expected) and torch.equal(pair[0], q)
        torch.testing.assert_close(pair[1], scale, rtol=1e-6, atol=0)
        packet = transport.pack_pair(pair)
        assert packet.data_ptr() == pair[0].data_ptr()
        unpacked = transport.unpack_pair(packet, 1536)
        assert torch.equal(unpacked[0], q)
        assert torch.equal(unpacked[1].view(torch.int32), pair[1].view(torch.int32))
    check(fusion.try_rms(norm, x))
    with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
        actual = fusion.try_rms(norm, x)
    packed_qkv.add_(.125)
    norm.weight.data.add_(.25)
    graph.replay()
    torch.cuda.synchronize()
    check(actual)
