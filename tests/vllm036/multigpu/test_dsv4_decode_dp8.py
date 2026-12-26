# SPDX-License-Identifier: Apache-2.0
"""Eight-rank DeepSeek V4 Flash decode transport checks."""
from types import SimpleNamespace as NS

import pytest


@pytest.mark.hcu
@pytest.mark.multi_hcu
@pytest.mark.hcu_count(8)
def test_flash_decode_dp8_transport():
    """Run this case alone with torchrun --standalone --nproc-per-node=8 -m pytest."""
    import os
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    if (os.getenv("LOCAL_WORLD_SIZE") != "8" or os.getenv("WORLD_SIZE") != "8"
            or not torch.version.hip or torch.cuda.device_count() != 8):
        pytest.skip("Requires a dedicated single-node torchrun with eight HCUs")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    # Use the service entry points before constructing the first DTK buffer.
    # Importing a prepare/finalize implementation alone bypasses the bridge.
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    import deep_ep
    from hcu_vllm_das.moe.channel_fp8_prepare import HcuChannelFP8HTPrepareAndFinalize
    from hcu_vllm_das.moe.dsv4_auto import _FlashDecodeHT, _use_ll

    dist.init_process_group("gloo", timeout=timedelta(minutes=3))
    buf = None
    try:
        rdma = deep_ep.Buffer.get_low_latency_rdma_size_hint(1024, 4096, 8, 256)
        previous = os.environ.get("ROCSHMEM_GDR_DISABLE_XDP")
        buf = deep_ep.Buffer(dist.group.WORLD, num_nvl_bytes=1 << 30, num_rdma_bytes=rdma,
                             low_latency_mode=True, num_qps_per_rank=32, explicitly_destroy=True)
        assert buf.num_rdma_bytes == rdma
        assert os.environ.get("ROCSHMEM_GDR_DISABLE_XDP") == previous
        moe = NS(max_num_tokens=1024, hidden_dim=4096, num_experts=256, experts_per_token=6)
        cfg = NS(quant_dtype=torch.float8_e4m3fn, per_act_token_quant=True,
                 per_out_ch_quant=True, block_shape=None, a1_scale=None,
                 is_scale_swizzled=False, is_block_quantized=False)

        def context(peak):
            sizes = torch.tensor([peak, 1, 6, 7, 8, 32, 64, 0], dtype=torch.int32, device="cpu")
            return NS(dp_metadata=NS(num_tokens_across_dp_cpu=sizes), ubatch_slices=None,
                      additional_kwargs={}, cudagraph_runtime_mode=None)

        def inputs(rows):
            x = torch.randn(rows, 4096, dtype=torch.bfloat16, device="cuda")
            # One expert per destination rank, so identity experts need no local reduction.
            row = torch.arange(rows, device="cuda")[:, None]
            ids = (row + rank + 32 * torch.arange(6, device="cuda")) % 256
            return x, ids, torch.ones_like(ids, dtype=torch.float32)

        x, ids, weights = inputs(int(context(1024).dp_metadata.num_tokens_across_dp_cpu[rank]))

        def ll_round_trip():
            use_ll = _use_ll(context(1024), buf, moe)
            assert use_ll
            (q, scale), _, handle, _, recv = buf.low_latency_dispatch(
                x, ids, weights, 1024, 256, quant_type=2, quant_group_size=0,
                fp8_round_scale=False, return_recv_hook=True)
            recv()
            values = q.to(torch.bfloat16) * scale.view(*q.shape[:2], 1).to(torch.bfloat16)
            out, _, finish = buf.low_latency_combine(values, ids, weights, handle,
                                                      return_recv_hook=True)
            finish()
            return out

        # Warm and capture on a side stream. Replay must clean the same buffer
        # after HT and read the new input rather than returning the warmup data.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            expected = ll_round_trip().clone()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replayed = ll_round_trip()

        ctx = context(1025)
        use_ll = _use_ll(ctx, buf, moe)
        assert not use_ll
        ht_x, ht_ids, ht_weights = inputs(int(ctx.dp_metadata.num_tokens_across_dp_cpu[rank]))

        def ht_round_trip(factory):
            ht = factory(buf, 8, 8, rank * 32)
            receive = ht.prepare_async(ht_x, ht_weights, ht_ids, 256, None, False, cfg)
            q, scale, _, received_ids, _ = receive()
            values = (q.float() * scale).to(torch.bfloat16)
            out, _, _ = buf.combine(x=values, handle=ht.handles[0],
                                    config=ht._get_combine_config())
            return q.view(torch.uint8).clone(), scale.clone(), received_ids.clone(), out.clone()

        reference = ht_round_trip(HcuChannelFP8HTPrepareAndFinalize)
        actual = ht_round_trip(_FlashDecodeHT)
        x.neg_()
        graph.replay()
        torch.cuda.synchronize()
        for result, baseline in zip(actual, reference):
            torch.testing.assert_close(result, baseline, rtol=0, atol=0)
        torch.testing.assert_close(replayed, -expected, rtol=0, atol=0)
        torch.testing.assert_close(expected.float(), -6 * x.float(), rtol=0.1, atol=0.05)
    finally:
        if buf is not None:
            buf.destroy()
        dist.destroy_process_group()
