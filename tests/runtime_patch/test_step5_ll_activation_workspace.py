# SPDX-License-Identifier: Apache-2.0
"""Exercise the Step5 LL expert's production workspace and FP8 views on CPU."""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


def _install_activation(monkeypatch, experts, kernel):
    """Load the Python launch wrapper without boltops' import-time GPU probe."""
    import triton

    path = Path(experts.__file__).parents[1] / "ep_fused_moe.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "ep_masked_swiglustep_quant_deepgemm"
    ]
    module = ModuleType("vllm_hcu.model_executor.layers.fused_moe.ep_fused_moe")
    module.torch = torch
    module.triton = triton
    module.FP8 = torch.float8_e4m3fn
    module._ep_masked_swiglustep_quant_deepgemm_kernel = kernel
    exec(compile(tree, str(path), "exec"), vars(module))
    monkeypatch.setitem(sys.modules, module.__name__, module)


def _end(tensor):
    assert tensor.is_contiguous()
    return tensor.data_ptr() + tensor.nbytes


@pytest.mark.parametrize(
    ("hidden", "width"),
    [(4096, 1536), (3072, 1536), (5120, 2048), (4096, 1024), (7168, 1280)],
)
def test_step5_ll_masked_activation_workspace(monkeypatch, hidden, width):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.v1.worker.workspace import WorkspaceManager
    from vllm_hcu.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm_hcu.model_executor.layers.fused_moe.experts import (
        dpsk_v4_deep_gemm_moe as experts,
    )

    monkeypatch.setattr(experts.henvs, "optional_custom_op_enabled", bool)
    local, capacity, dispatchers = 2, 2, 16
    tokens = capacity * dispatchers
    total = local * dispatchers
    fp8 = torch.float8_e4m3fn
    activation = MoEActivation.SWIGLUSTEP
    states = torch.empty((local, tokens, hidden), dtype=fp8, device="cpu")
    counts = torch.tensor([1, tokens], dtype=torch.int32)
    meta = SimpleNamespace(expert_num_tokens=counts)
    ids = torch.zeros((4, 8), dtype=torch.long)

    def packed(n, k):
        # gfx938 pair32 layout. GEMM only needs the shapes in this test.
        shape = (local, k // 64, n // 32, 2, 4, 16, 16)
        return torch.empty(shape, dtype=fp8, device="meta")

    expert = object.__new__(experts.DeepEPDeepGemmMaskedExperts)
    expert._step5_ll = True
    expert.max_num_tokens = capacity
    expert.num_dispatchers = dispatchers
    expert._deepgemm_w13 = w1 = packed(2 * width, hidden)
    expert._deepgemm_w2 = w2 = packed(hidden, width)
    expert.quant_config = SimpleNamespace(
        use_int8_w8a8=False,
        gemm1_clamp_limit=7.0,
        w1_scale=torch.ones(local, 2 * width),
        w2_scale=torch.ones(local, hidden),
    )
    _, m, n, k, topk = expert.moe_problem_size(states, w1, w2, ids)
    assert (m, n, k, topk) == (tokens, 2 * width, hidden, 8)

    # Keep the real allocator's shared storage, offsets and _resize_cache views.
    manager = WorkspaceManager(states.device)
    monkeypatch.setattr(
        manager,
        "_ensure_workspace_size",
        lambda size: torch.empty(size, dtype=torch.uint8, device="cpu"),
    )
    monkeypatch.setattr(mk, "current_workspace_manager", lambda: manager)
    monkeypatch.setattr(mk, "dbo_enabled", lambda: False)
    impl = object.__new__(mk.FusedMoEKernelModularImpl)
    impl.fused_experts = expert
    impl.moe_parallel_config = None
    ws13, ws2, output = impl._allocate_buffers(
        torch.bfloat16, states.device, m, m, n, k, topk, total, local, meta, activation
    )
    assert ws13.data_ptr() == output.data_ptr()
    assert _end(output) <= _end(ws13) <= ws2.data_ptr()
    if (hidden, width) == (4096, 1536):
        assert ws2.shape == (local, tokens, hidden)

    calls = []
    views = {}

    class ActivationKernel:
        def __getitem__(self, grid):
            assert grid == (local * 32,)
            return self.launch

        def launch(self, q, scale, gateup, masked_m, **kwargs):
            calls.append("activation")
            assert torch.equal(masked_m, counts)
            assert kwargs["D"] == width and kwargs["T"] == tokens
            assert kwargs["CH"] == (
                512 if width == 1536 else 1 << (width - 1).bit_length()
            )
            assert kwargs["LIMIT"] == 7.0
            assert q.shape == (local, tokens, width) and q.dtype == fp8
            assert scale.shape == (local, tokens, 1) and scale.dtype == torch.float32
            assert scale.data_ptr() % scale.element_size() == 0
            assert gateup.data_ptr() == ws2.data_ptr()
            assert _end(gateup) <= q.data_ptr()
            assert _end(q) <= scale.data_ptr() and _end(scale) <= _end(ws2)
            q.view(torch.uint8).fill_(52)
            scale.fill_(0.125)
            assert (gateup == 11).all()
            views.update(q=q, scale=scale)

    def gemm(inputs, weights, result, masked_m, expected_m):
        assert torch.equal(masked_m, counts)
        assert result.dtype == torch.bfloat16
        if weights[0] is w1:
            calls.append("gemm1")
            assert result.shape == (local, tokens, 2 * width)
            assert result.data_ptr() == ws2.data_ptr()
            result.fill_(11)
            return
        calls.append("gemm2")
        assert weights[0] is w2
        q, scale = inputs
        assert q.data_ptr() == views["q"].data_ptr()
        assert scale.data_ptr() == views["scale"].data_ptr()
        assert scale.shape == (local, tokens)
        assert result.shape == (local, tokens, hidden)
        assert result.data_ptr() == output.data_ptr()
        result.fill_(23)
        assert (q.view(torch.uint8) == 52).all() and (scale == 0.125).all()

    _install_activation(monkeypatch, experts, ActivationKernel())
    monkeypatch.setattr(experts, "m_grouped_fp8_gemm_nt_masked", gemm)
    expert.apply(
        output=output,
        hidden_states=states,
        w1=w1,
        w2=w2,
        topk_weights=torch.ones_like(ids, dtype=torch.float32),
        topk_ids=ids,
        activation=activation,
        global_num_experts=total,
        expert_map=None,
        a1q_scale=torch.ones(local, tokens, 1),
        a2_scale=None,
        workspace13=ws13,
        workspace2=ws2,
        expert_tokens_meta=meta,
        apply_router_weight_on_input=False,
    )
    assert calls == ["gemm1", "activation", "gemm2"]
    assert (ws13 == 23).all()
