# SPDX-License-Identifier: Apache-2.0
"""Qualify the installed FlashAttention, in a fresh process for its import-time flag."""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.hcu


@pytest.mark.skipif(os.getenv("VLLM036_HCU_TEST") != "1", reason="requires prepared HCU runtime")
def test_local_fa_batch_invariance():
    subprocess.run(
        [sys.executable, "-B", __file__],
        env=dict(os.environ, FA_BATCH_INVARIANCE_ENABLE="1"), check=True, timeout=420,
    )


def _check(layout, cache_dtype, width):
    import torch
    from test_flash_attention_hcu import _make_impl, _reference_attention

    torch.manual_seed(1517)
    dtype = torch.bfloat16
    kv_dtype = {"auto": dtype, "fp8_e4m3": torch.float8_e4m3fn,
                "fp8_e5m2": torch.float8_e5m2}[cache_dtype]
    impl = _make_impl(layout, 128)
    impl.kv_cache_dtype = cache_dtype
    q = torch.randn(8, 8, 128, device="cuda", dtype=dtype)
    k, v = [torch.randn(6, 64, 2, 128, device="cuda", dtype=dtype).to(kv_dtype)
            for _ in range(2)]
    pages = torch.zeros((2, width), dtype=torch.int32, device="cuda")
    pages[:, :3] = torch.tensor([[0, 1, 2], [3, 4, 5]], device="cuda")
    lengths = torch.tensor([129, 101], dtype=torch.int32, device="cuda")
    offsets = torch.tensor([0, 1, 8], dtype=torch.int32, device="cuda")
    key, value = (k, v) if layout == "LBNHC" else (
        k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous())
    single, mixed = torch.empty_like(q[:1]), torch.empty_like(q)

    def run():
        for batch, out in ((1, single), (2, mixed)):
            impl._run_flash_attention(
                q=q[:out.shape[0]], k=key, v=value, out=out,
                cu_seqlens_q=offsets[:batch + 1], seqused_k=lengths[:batch],
                max_seqlen_q=1 if batch == 1 else 7, max_seqlen_k=width * 64,
                softmax_scale=128 ** -0.5, causal=True, block_table=pages[:batch],
            )

    def check():
        # A tolerance only checks accuracy against FP32. The two paths must
        # produce exactly the same bytes for the unchanged decode request.
        expected = _reference_attention(q[:1], k[:3].flatten(0, 1)[:129].to(dtype),
                                        v[:3].flatten(0, 1)[:129].to(dtype))
        torch.testing.assert_close(single, expected, atol=0.016, rtol=0.016)
        assert torch.equal(single.view(torch.uint8), mixed[:1].view(torch.uint8)), (
            layout, cache_dtype, width, "singleton vs mixed")
        return single.clone()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    before = check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    assert torch.equal(check().view(torch.uint8), before.view(torch.uint8))
    q.neg_()
    graph.replay()
    after = check()
    assert not torch.equal(before, after)
    run()
    assert torch.equal(check().view(torch.uint8), after.view(torch.uint8))
    print("FA byte parity", layout, cache_dtype, width, flush=True)


def _check_e5m2_pages(layout, dtype):
    """Replay changed page IDs and lengths, including an empty final row."""
    from unittest.mock import patch

    import torch
    from hcu_vllm_das.attention.e4m3_attention import (
        _VARLEN_KV_TILE, _gather_pair, _padded_max_k,
    )
    from hcu_vllm_das.attention.e5m2_gather import select_gather

    width, rows = 640, 3
    capacity = rows * width * 64
    cu = torch.tensor([0, 65, 194, 256], dtype=torch.int32, device="cuda")
    table = torch.arange(rows * width, device="cuda", dtype=torch.int32).view(rows, width) % 9
    # Shared physical pages with a nonzero V offset and unused space per page.
    packed = torch.randn(9, 3, 64, 2, 128, device="cuda").to(torch.float8_e5m2)
    if layout == "bhsd":
        packed = packed.transpose(2, 3).contiguous()
    pages = packed[:, :2].transpose(0, 1)
    args = dict(q=torch.empty(3, 8, 128, device="cuda", dtype=dtype),
                k=pages[0], v=pages[1], layout=layout, block_table=table,
                cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32, device="cuda"),
                seqused_k=cu.diff(), max_seqlen_k=width * 64)
    with patch.dict(os.environ, VLLM_HCU_USE_CUSTOM_OPS="0"):
        assert select_gather(args) is None
    with patch.dict(os.environ, VLLM_HCU_USE_CUSTOM_OPS="1"):
        gather = select_gather(args)
        assert gather is not None
        assert select_gather(dict(args, v=pages[1].transpose(1, 2))) is None
        with pytest.raises(ValueError, match="page table"):
            select_gather(dict(args, block_table=table[:1]))
    if layout == "bhsd":
        pages = pages.transpose(2, 3)
    inputs = (*pages.unbind(), table, cu, capacity, dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gather(*inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = gather(*inputs)
    for lengths in ([0, 65, 194, 256], [0, 129, 192, 192], [0, 0, 1, 66],
                    [0, 64, 65, 65 + width * 64], [0, 0, 0, 0]):
        cu.copy_(torch.tensor(lengths, dtype=cu.dtype, device=cu.device))
        table[:, :3].copy_(table[:, :3].flip(1))
        for tensor in out:
            tensor.fill_(float("nan"))
        graph.replay()
        # Include the masked tile. Unused capacity beyond it is not FA input.
        end = lengths[-1] + _VARLEN_KV_TILE
        refs = _gather_pair(*inputs[:4], _padded_max_k(end), dtype)
        for got, ref in zip(out, refs, strict=True):
            assert torch.equal(got[:end].view(torch.uint8), ref[:end].view(torch.uint8))


if __name__ == "__main__":
    import torch
    import vllm._C_stable_libtorch  # noqa: F401
    from hcu_adapter.bridges.vllm_capabilities import FP8_KV_DTYPE
    from hcu_vllm_das.attention.flash_attn import HcuFlashAttentionBackend, _vendor_varlen_func

    _vendor_varlen_func()
    assert HcuFlashAttentionBackend.supports_batch_invariance()
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    with torch.inference_mode():
        if FP8_KV_DTYPE[arch] == "fp8_e5m2":
            for layout in ("bhsd", "bshd"):
                for dtype in (torch.bfloat16, torch.float16):
                    _check_e5m2_pages(layout, dtype)
        for layout in ("LBNHC", "LBHNC"):
            for cache_dtype in ("auto", FP8_KV_DTYPE[arch]):
                for width in (3, 257):
                    _check(layout, cache_dtype, width)
