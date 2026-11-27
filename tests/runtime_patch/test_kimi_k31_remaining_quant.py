# SPDX-License-Identifier: Apache-2.0
"""Quantized SP row transport and the actual K3.1 DSA consumer contract."""
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import _kimi_k3_activation_quant as fusion
from vllm_hcu.patch.worker.op_opt import _kimi_k3_sp_shared_quant as transport
from vllm_hcu.patch.worker.op_opt import patch_kimi_k3_sp_moe as sp
from vllm_hcu.model_executor.layers.quantization.kimi_k3_situ import SituAndMul
from tests.kernels.test_kimi_k31_activation_quant import quantize_reference


@pytest.mark.parametrize("rows,width", [(1, 16), (3, 16), (32, 7168)])
def test_packet_preserves_quantized_rows_and_exact_fp32_scale_bits(rows, width):
    torch.manual_seed(71)
    q = torch.randint(-127, 128, (rows, width), dtype=torch.int8)
    scale = torch.logspace(-35, 20, rows).reshape(rows, 1)
    packet = transport.pack_pair((q, scale))
    actual_q, actual_scale = transport.unpack_pair(packet, width)
    assert packet.dtype == torch.int8 and packet.shape == (rows * (width + 4),)
    assert torch.equal(actual_q, q)
    assert torch.equal(actual_scale.view(torch.int32), scale.view(torch.int32))


class Int8Linear:
    def __init__(self, input_width, output_width, tp):
        self.weight = torch.randint(-8, 8, (output_width, input_width), dtype=torch.int8)
        self.weight_scale = torch.rand(output_width, 1) * .02
        self.input_size_per_partition = input_width
        self.quant_method = NS(supports_quanted_inputs=lambda: True)
        self.disable_tp, self.reduce_results, self.tp_size = False, False, tp
        self.calls = []

    def _forward_with_hcu_quanted(self, x, pair):
        assert x.shape == pair[0].shape
        self.calls.append(pair)
        return self.reference(pair), None

    def reference(self, pair):
        q, scale = pair
        result = q.float().matmul(self.weight.float().t())
        return (result * scale * self.weight_scale.t()).to(torch.bfloat16)

    def __call__(self, x):
        pytest.fail("a prepared shared input was quantized again")


class SharedMLP:
    def __init__(self, tp=4, width=16):
        self.gate_up_proj = Int8Linear(width, 32, tp)
        self.down_proj = Int8Linear(16, width, tp)
        self.act_fn = SituAndMul(4., 25.)

    def forward(self, x):
        pytest.fail("quantized transport unexpectedly fell back to a BF16 gather")

    def __call__(self, x):
        return self.forward(x)

    def reference(self, pair):
        activated = self.act_fn(self.gate_up_proj.reference(pair))
        return self.down_proj.reference(quantize_reference(activated))


@pytest.fixture
def cpu_transport(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_K3_SP_SHARED_QUANT_GATHER", "1")
    monkeypatch.setattr(fusion, "enabled", lambda: True)
    monkeypatch.setattr(fusion, "_tensor_supported", lambda x: x.ndim == 2 and x.numel() > 0)


def test_rms_pair_is_a_zero_copy_wire_packet(cpu_transport):
    from tests.kernels.test_kimi_k31_activation_quant import RMSNorm
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    _, pair = fusion.try_rms(RMSNorm(16), x)
    packet = transport.pack_pair(pair)
    assert packet.data_ptr() == pair[0].data_ptr()
    assert torch._C._is_alias_of(packet, pair[0])
    assert torch._C._is_alias_of(packet, pair[1])
    q, scale = transport.unpack_pair(packet, 16)
    assert torch.equal(q, pair[0]) and torch.equal(scale, pair[1])


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("rows", [1, 3])
def test_sp_shared_uses_one_packed_gather_and_preserves_rank_row_order(
        cpu_transport, monkeypatch, rank, rows):
    torch.manual_seed(931 + rows)
    tp, width = 4, 16
    full = torch.randn(rows * tp, width, dtype=torch.bfloat16)
    # Include zero/padding rows: their tiny positive scales must travel intact.
    full[-1].zero_()
    pair = quantize_reference(full)
    layers = [SharedMLP(tp) for _ in range(tp)]
    partials = [layer.reference(pair) for layer in layers]
    combined = torch.stack(partials).sum(0)
    local = full[rank * rows:(rank + 1) * rows]
    local_pair = tuple(t[rank * rows:(rank + 1) * rows] for t in pair)
    calls = []

    def gather(packet, size):
        assert size == tp and packet.dtype == torch.int8
        assert torch.equal(packet, transport.pack_pair(local_pair))
        calls.append("packed_gather")
        return torch.cat([transport.pack_pair(tuple(t[r * rows:(r + 1) * rows] for t in pair))
                          for r in range(tp)])

    def scatter(partial, size):
        assert size == tp
        torch.testing.assert_close(partial, partials[rank], rtol=0, atol=0)
        calls.append("reduce_scatter")
        return combined[rank * rows:(rank + 1) * rows].clone()

    monkeypatch.setattr(torch.ops.vllm, "hcu_k3_sp_all_gather", gather, raising=False)
    monkeypatch.setattr(torch.ops.vllm, "hcu_k3_sp_reduce_scatter", scatter, raising=False)
    layer = layers[rank]
    sp._wrap_shared_experts(layer, tp)
    with fusion.source_scope(local, local_pair):
        actual = layer(local)
        assert fusion.source_pair(local) is local_pair
    assert fusion.source_pair(local) is None
    assert torch.equal(actual, combined[rank * rows:(rank + 1) * rows])
    assert calls == ["packed_gather", "reduce_scatter"]
    assert len(layer.gate_up_proj.calls) == len(layer.down_proj.calls) == 1
    assert torch.equal(layer.gate_up_proj.calls[0][0], pair[0])
    assert torch.equal(layer.gate_up_proj.calls[0][1], pair[1])


@pytest.mark.parametrize("reason", ["opt_out", "master", "no_pair", "consumer", "scale", "act"])
def test_shared_declines_before_collective_or_gemm(cpu_transport, monkeypatch, reason):
    layer = SharedMLP()
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    pair = quantize_reference(x)
    if reason == "opt_out":
        monkeypatch.setenv("VLLM_HCU_K3_SP_SHARED_QUANT_GATHER", "0")
    elif reason == "master":
        monkeypatch.setattr(fusion, "enabled", lambda: False)
    elif reason == "consumer":
        layer.gate_up_proj.input_is_parallel = False
    elif reason == "scale":
        pair = pair[0], pair[1].double()
    elif reason == "act":
        layer.act_fn.beta = float("nan")
    def forbidden(*args):
        pytest.fail("a declined input entered a collective")
    if reason == "no_pair":
        assert transport.try_shared_mlp(layer, x, 4, forbidden) is None
    else:
        with fusion.source_scope(x, pair):
            assert transport.try_shared_mlp(layer, x, 4, forbidden) is None
    assert not layer.gate_up_proj.calls and not layer.down_proj.calls


def test_shared_scope_resets_on_gemm_failure(cpu_transport, monkeypatch):
    layer = SharedMLP()
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    pair = quantize_reference(x)
    def fail(x, pair):
        assert fusion.source_pair(x) is pair
        raise ValueError("gemm failed")
    layer.gate_up_proj._forward_with_hcu_quanted = fail
    with fusion.source_scope(x, pair):
        with pytest.raises(ValueError, match="gemm failed"):
            transport.try_shared_mlp(layer, x, 4, lambda p, _: p.repeat(4))
        assert fusion.source_pair(x) is pair
    assert fusion.source_pair(x) is None


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_real_dsa_wrapper_feeds_qb_pair_and_keeps_bf16_indexer_input(monkeypatch, enabled):
    from tests.runtime_patch.test_kimi_k3_fused_rms_quant import _build_real_k31_wrapper
    torch.manual_seed(37)
    layer = _build_real_k31_wrapper()
    layer.fused_qkv_a_proj.weight.data.normal_()
    layer.q_b_proj.weight = torch.nn.Parameter(
        torch.randint(-8, 8, layer.q_b_proj.weight.shape, dtype=torch.int8),
        requires_grad=False)
    layer.q_b_proj.quant_method = NS(supports_quanted_inputs=lambda: True)
    calls, normalized, attention_q = [], [], []
    def consume(x, pair):
        calls.append(pair)
        q, scale = quantize_reference(x) if pair is None else pair
        return q.float().matmul(layer.q_b_proj.weight.float().t()) * scale, None
    layer.q_b_proj._forward_with_hcu_quanted = consume
    layer.indexer = lambda hidden, q_c, *args: normalized.append(q_c.clone())
    def attention(q, *args, output_shape=None, **kwargs):
        attention_q.append(q.clone())
        return torch.zeros(output_shape)
    layer.mla_attn = attention
    hidden, pos = torch.randn(3, 8), torch.arange(3)
    input_pair = torch.zeros(3, 8, dtype=torch.int8), torch.ones(3, 1)
    monkeypatch.setattr(fusion, "try_rms", lambda *args: None)
    expected = layer.forward(pos, hidden, x_and_scale_quanted=input_pair)
    assert calls == [None]
    def prepare(norm, x):
        y = norm(x)
        return y, quantize_reference(y)
    monkeypatch.setattr(fusion, "try_rms", prepare)
    monkeypatch.setenv("VLLM_HCU_K3_DSA_QB_FUSED_QUANT", enabled)
    actual = layer.forward(pos, hidden, x_and_scale_quanted=input_pair)
    assert (calls[1] is not None) == (enabled == "1")
    assert torch.equal(normalized[0], normalized[1])
    assert torch.equal(attention_q[0], attention_q[1])
    assert torch.equal(actual, expected)
