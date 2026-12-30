# SPDX-License-Identifier: Apache-2.0
"""Check actual CustomOp selection rather than class-level CUDA methods."""
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.moe import shared_act_quant as fusion


@pytest.mark.parametrize("custom_ops,quant_ok,act_ok", [
    (["all"], True, True),
    (["all", "-quant_fp8"], False, True),
    (["all", "-silu_and_mul_with_clamp"], True, False),
    (["all", "-quant_fp8", "-silu_and_mul_with_clamp"], False, False),
])
def test_actual_custom_op_dispatch(shared_fp8_selected_ops, custom_ops, quant_ok, act_ok):
    quant, act = shared_fp8_selected_ops(custom_ops)
    contract = fusion._quant_contract(SimpleNamespace(quant_fp8=quant))
    assert (contract is not None) is quant_ok
    if quant_ok:
        assert contract[0] == "lightop"
    else:
        assert quant._forward_method.__func__ is type(quant).forward_native
    assert fusion._activation_contract(act) is act_ok


@pytest.mark.parametrize("kind", ["native", "wrapped", "instance_cuda"])
def test_unknown_or_replaced_dispatch_keeps_original(shared_fp8_selected_ops, monkeypatch, kind):
    quant, act = shared_fp8_selected_ops(["all"])
    for op in (quant, act):
        if kind == "native":
            monkeypatch.setattr(op, "_forward_method", op.forward_native)
        elif kind == "wrapped":
            original = op._forward_method
            monkeypatch.setattr(op, "_forward_method", lambda *args, _fn=original: _fn(*args))
        else:
            monkeypatch.setattr(op, "forward_cuda", lambda *args: None)
    assert fusion._quant_contract(SimpleNamespace(quant_fp8=quant)) is None
    assert not fusion._activation_contract(act)


def test_master_off_skips_both_shared_expert_bindings(monkeypatch):
    from hcu_vllm_das import shared_expert_int8 as int8

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setenv("HCU_DSV41_SHARED_EXPERT_INT8_FUSION", "1")
    monkeypatch.setattr(fusion, "bind_shared_expert_fp8", lambda *_: pytest.fail("unexpected FP8 probe"))
    int8.bind_shared_expert(None, None)


@pytest.mark.parametrize("pcp, backend, quantization, max_rows", [
    (1, "deep_gemm", "hcu_dsv41_ct_w4a8", 256),
    (4, "deep_gemm", "hcu_dsv41_ct_w4a8", 256),
    (8, "deep_gemm", "hcu_dsv41_ct_w4a8", None),
    (8, "deep_gemm_mega_moe", "fp8", None),
    (8, "deep_gemm_mega_moe", "hcu_dsv41_ct_w4a8", 4096),
])
def test_shared_int8_binding_preserves_existing_scope(
    monkeypatch, pcp, backend, quantization, max_rows
):
    from functools import partial

    mlp, shared, stream = _bind_shared_mlp(monkeypatch, pcp, backend, quantization,
                                          quantize=lambda *_: None)
    if max_rows is None:
        assert mlp.forward.__func__ is type(mlp).forward
    else:
        assert isinstance(mlp.forward, partial)
        assert mlp.forward.keywords["max_rows"] == max_rows
    assert shared._stream is (None if pcp == 8 and max_rows else stream)


def _bind_shared_mlp(monkeypatch, pcp, backend, quantization, *, method=None, quantize=None,
                     enabled=True, lightop=True):
    import sys

    from hcu_vllm_das import shared_expert_int8 as int8

    class MLP:
        def forward(self, x):
            return x

    mlp = MLP()
    mlp.down_proj = SimpleNamespace(
        tp_size=1, bias=None, return_bias=True, input_size=2304, output_size=5120,
        quant_method=method if method is not None else SimpleNamespace(),
    )
    mlp.act_fn = SimpleNamespace(swiglu_limit=10.0, alpha=1.0, beta=0.0)
    stream = object()
    shared = SimpleNamespace(_layer=mlp, _stream=stream)
    moe = SimpleNamespace(shared_experts=mlp, use_mega_moe=False,
                          fuse_heterogeneous_shared_expert=False,
                          experts=SimpleNamespace(shared_experts=shared))
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, prefill_context_parallel_size=pcp,
            decode_context_parallel_size=1, data_parallel_size=1,
            enable_expert_parallel=True, all2all_backend="deepep_high_throughput",
        ),
        model_config=SimpleNamespace(enforce_eager=True, quantization=quantization),
        kernel_config=SimpleNamespace(moe_backend=backend),
    )

    monkeypatch.setenv("HCU_DSV41_SHARED_EXPERT_INT8_FUSION", "1" if enabled else "0")
    monkeypatch.setattr(fusion, "bind_shared_expert_fp8", lambda *_: False)
    monkeypatch.setattr(int8, "DeepseekV4MLP", MLP)
    monkeypatch.setattr(int8, "RowParallelLinear", SimpleNamespace)
    monkeypatch.setattr(int8, "SiluAndMulWithClamp", SimpleNamespace)
    monkeypatch.setattr(int8, "HcuDSV41Int8LinearMethod", type(mlp.down_proj.quant_method))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: SimpleNamespace(gcnArchName="gfx938"))
    monkeypatch.setitem(sys.modules, "lightop",
                        SimpleNamespace(fuse_silu_mul_clamp_quant=quantize) if lightop else None)

    int8.bind_shared_expert(config, moe)
    return mlp, shared, stream


@pytest.mark.parametrize("rows, max_rows, fused", [
    (0, 4096, False), (257, 256, False), (257, 4096, True),
    (4096, 4096, True), (4097, 4096, False),
])
def test_shared_int8_row_gate(monkeypatch, rows, max_rows, fused):
    from hcu_vllm_das.shared_expert_int8 import _forward

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    gate_up = torch.empty(1, 4608, dtype=torch.bfloat16).expand(rows, -1).contiguous()
    method = SimpleNamespace(
        supports_shared_expert_prequantized=lambda _: True,
        apply_prequantized=lambda _, q, scale: (q, scale),
    )
    mlp = SimpleNamespace(
        _gateup_scale=None,
        gate_up_proj=lambda _: (gate_up, None),
        down_proj=SimpleNamespace(weight=gate_up, quant_method=method),
        act_fn=SimpleNamespace(swiglu_limit=10.0),
    )
    x = SimpleNamespace(ndim=2, shape=(rows, 5120), dtype=torch.bfloat16, is_cuda=True)
    actual = _forward(mlp, lambda _: "native", lambda *_: (1, 2), x, max_rows=max_rows)
    assert actual == ((1, 2) if fused else "native")


@pytest.mark.parametrize("options", [{"enabled": False}, {"lightop": False}, {"quantize": None}])
def test_humming_down_skips_unbound_fusion(monkeypatch, options):
    from hcu_vllm_das.dsv41 import humming_projections as proj

    options = {"quantize": lambda *_: None, **options}
    mlp, shared, stream = _bind_shared_mlp(
        monkeypatch, 8, "deep_gemm_mega_moe", "hcu_dsv41_ct_w4a8", **options)
    assert mlp.forward.__func__ is type(mlp).forward
    assert shared._stream is stream
    dec = SimpleNamespace(ffn=SimpleNamespace(shared_experts=mlp))
    assert set(dict(proj._targets(dec, 2))) == {"gate_up", "wo_b", "indexer"}


@pytest.mark.parametrize("rows", [4096, 4097, 4098])
def test_humming_down_from_shared_forward(monkeypatch, rows):
    import sys
    from unittest.mock import Mock

    from hcu_vllm_das.dsv41 import humming_projections as proj

    class Method:
        def supports_shared_expert_prequantized(self, layer):
            return True

        def apply_prequantized(self, layer, q, scale):
            return "native-down"

    # Exercise CT finalization and the shared MLP entry without allocating GPU memory.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.quantization.v41_int8_consumer",
                        SimpleNamespace(native_channel_int8_consumer=Mock(return_value=True)))
    pages = SimpleNamespace(complete_prompts=True, has_cached_prefix=False, transport_only=False)
    weight = torch.empty(5120, 2304, dtype=torch.int8, device="meta").t()
    scheme = SimpleNamespace(kernel=object())
    witness = SimpleNamespace(weight=weight, data_ptr=weight.data_ptr(), scheme=scheme, kernel=scheme.kernel)
    x = torch.empty(rows, 5120, dtype=torch.bfloat16, device="meta")
    gate = x.new_empty(rows, 4608)
    codes = x.new_empty(rows, 2304, dtype=torch.int8)
    scale = x.new_empty(rows, 1, dtype=torch.float32)
    quantize = Mock(return_value=(codes, scale))
    mlp, _, _ = _bind_shared_mlp(monkeypatch, 8, "deep_gemm_mega_moe", "hcu_dsv41_ct_w4a8",
                                 method=Method(), quantize=quantize)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: weight.device.index)
    mlp._gateup_scale = None
    mlp.gate_up_proj = Mock(return_value=(gate, None))
    dec = SimpleNamespace(ffn=SimpleNamespace(shared_experts=mlp))
    down = dict(proj._targets(dec, 0))["down"]
    assert down is mlp.down_proj
    down.weight, down.weight_scale = weight, torch.empty(5120, 1, device="meta")
    down.scheme = scheme
    down._hcu_int8_empty_witness = witness
    down._hcu_int8_empty_state = "ready"
    if rows > 4096:
        assert mlp.forward(x) is x
    pack = Mock(return_value=torch.empty(36, 160, 2, 64, 4, dtype=torch.int32, device="meta"))
    gemm = Mock(return_value=torch.empty_like(x))
    assert proj._install(down, "down", (pack, gemm), None, lambda: pages, "auto", 0)
    pack.assert_called_once()
    assert mlp.forward(x) is gemm.return_value
    quantize.assert_called_once_with(gate, 10.)
    gemm.assert_called_once()
    assert gemm.call_args.args[0] is codes and gemm.call_args.args[2] is scale
    if rows > 4096:
        pages.has_cached_prefix = True
        assert mlp.forward(x) is x
        mlp.gate_up_proj.assert_called_once()
