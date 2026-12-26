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
    import sys
    from functools import partial

    from hcu_vllm_das import shared_expert_int8 as int8

    class MLP:
        def forward(self, x):
            return x

    mlp = MLP()
    mlp.down_proj = SimpleNamespace(
        tp_size=1, bias=None, return_bias=True, input_size=2304, output_size=5120,
        quant_method=SimpleNamespace(),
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

    monkeypatch.setenv("HCU_DSV41_SHARED_EXPERT_INT8_FUSION", "1")
    monkeypatch.setattr(fusion, "bind_shared_expert_fp8", lambda *_: False)
    monkeypatch.setattr(int8, "DeepseekV4MLP", MLP)
    monkeypatch.setattr(int8, "RowParallelLinear", SimpleNamespace)
    monkeypatch.setattr(int8, "SiluAndMulWithClamp", SimpleNamespace)
    monkeypatch.setattr(int8, "HcuDSV41Int8LinearMethod", SimpleNamespace)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: SimpleNamespace(gcnArchName="gfx938"))
    monkeypatch.setitem(sys.modules, "lightop",
                        SimpleNamespace(fuse_silu_mul_clamp_quant=lambda *_: None))

    int8.bind_shared_expert(config, moe)
    if max_rows is None:
        assert mlp.forward.__func__ is MLP.forward
    else:
        assert isinstance(mlp.forward, partial)
        assert mlp.forward.keywords["max_rows"] == max_rows
    assert shared._stream is (None if pcp == 8 and max_rows else stream)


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
