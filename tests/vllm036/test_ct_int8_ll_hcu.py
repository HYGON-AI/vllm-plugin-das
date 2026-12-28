# SPDX-License-Identifier: Apache-2.0
"""Exercise batched INT8 experts independently of network transport."""
from dataclasses import replace

import pytest
import torch

pytestmark = pytest.mark.hcu


def test_masked_int8_live_rows_and_changed_graph_inputs():
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
        int8_w8a8_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import ExpertTokensMetadata
    from hcu_vllm_das.quantization.ct_int8_ll import MaskedChannelInt8Experts, _masked_ops, _pack

    assert torch.cuda.is_available() and torch.version.hip
    ops = _masked_ops()
    e, capacity, k, h = 4, 256, 6144, 2048
    parallel = replace(FusedMoEParallelConfig.make_no_parallel(), dp_size=2, ep_size=2,
                       use_ep=True, all2all_backend="deepep_low_latency")
    config = FusedMoEConfig(
        num_experts=e * 2, experts_per_token=8, num_local_experts=e,
        num_logical_experts=e * 2, hidden_dim=k, intermediate_size=h,
        activation=MoEActivation.SILU, device="cuda", routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=parallel, in_dtype=torch.bfloat16, max_num_tokens=capacity // 2,
    )
    rng = torch.Generator(device="cuda").manual_seed(43)

    def quantized(rows, width, factor):
        x = torch.randint(-105, 106, (e, rows, width), device="cuda",
                          generator=rng, dtype=torch.int8)
        s = torch.rand(e, rows, 1, device="cuda", generator=rng) * factor
        return x, s

    gu, sc = quantized(2 * h, k, .002)
    down, sw = quantized(k, h, .002)
    a, sa = quantized(capacity, k, .013)
    sa.add_(.003)
    weights = _pack(gu, sc, ops.pack), _pack(down, sw, ops.pack)
    quant = int8_w8a8_moe_quant_config(sc, sw, None, None, per_act_token_quant=True,
                                       per_out_ch_quant=True)
    impl = MaskedChannelInt8Experts(config, quant, weights, ops, capacity // 2, 2)
    counts = torch.tensor([0, 1, 6, 33], device="cuda", dtype=torch.int32)
    meta = ExpertTokensMetadata(counts, None)
    ids = torch.zeros(64, 8, device="cuda", dtype=torch.int32)
    sizes = impl.workspace_shapes(capacity, 2 * h, k, 8, e * 2, e, meta, MoEActivation.SILU)
    buf, mid, out = [torch.empty(size, device="cuda", dtype=torch.bfloat16) for size in sizes]

    def run():
        impl.apply(out, a, *weights, None, ids, MoEActivation.SILU, e * 2, None, sa,
                   None, buf, mid, meta, False)

    def verify():
        # Inactive rows are unspecified. Compare every live expert independently.
        for i, rows in enumerate(counts.tolist()):
            if not rows:
                continue
            dot = a[i, :rows].float() @ gu[i].float().T
            gate, up = (dot * sa[i, :rows] * sc[i].T).bfloat16().float().chunk(2, dim=-1)
            hidden = torch.nn.functional.silu(gate) * up
            scale = hidden.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127
            codes = (hidden / scale).round().clamp(-127, 127)
            ref = (codes @ down[i].float().T) * scale * sw[i].T
            error = (out[i, :rows].float() - ref).norm() / ref.norm()
            assert error.item() < .03, (i, rows, error.item())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        verify()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        a.neg_()
        counts.copy_(torch.tensor([32, 7, 0, 63], device="cuda", dtype=torch.int32))
        out.fill_(float("nan"))
        graph.replay()
        verify()
