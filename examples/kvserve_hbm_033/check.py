"""Graph replay on disjoint page sets, a shared prefix and one padded slot."""

import sys

import torch
from hcu_vllm_das.attention.hbm_codec import Native


def check(codec, mix):
    kv = torch.zeros((codec.n, 8, 64, 136), device="cuda", dtype=torch.uint8)
    slots = torch.arange(64, 256, device="cuda", dtype=torch.int64)
    slots[-1] = -1
    table = torch.tensor([[1, 2], [1, 3]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([95, 126], device="cuda", dtype=torch.int32)
    codec.tmp.zero_()

    def step():
        codec.write(kv, slots)
        codec.tmp.zero_()
        codec.read(kv, table, lengths)

    stream = torch.cuda.current_stream()
    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step()
    for start in (1, 5, 9):
        pages = slice(start, start + 3)
        values = torch.randn(3, 1024, 128, device="cuda").to(torch.float8_e5m2)
        src = values.view(torch.uint8)
        codec.tmp[pages].view_as(src).copy_(src)
        graph.replay()
        assert codec.w[0].item() == 3
        actual = codec.tmp[pages].view_as(src)
        valid = torch.ones((3, 1024), dtype=torch.bool, device="cuda")
        valid[-1, 63::64] = False
        assert (
            not kv[0].any()
            and not kv[pages][-1].view(-1)[:65536].view(1024, 64)[63::64].any()
        )
        if mix:
            # P0/P1 and G128 are different formats. Check Graph vs uncaptured P0/P1.
            replay = actual.clone()
            kv.zero_()
            codec.tmp[pages].view_as(src).copy_(src)
            step()
            assert torch.equal(replay[valid], actual[valid]) and actual[valid].any()
        else:
            page = kv[pages].view(3, -1)
            packed = page[:, :65536].contiguous().view(3, 1024, 64).long()
            codes = (
                torch.stack((packed & 15, packed >> 4), dim=-1).view_as(src).float() - 8
            )
            scale = page[:, 65536:].contiguous().view(torch.float32).unsqueeze(-1)
            peak = values.float().abs().amax(-1, keepdim=True)
            assert torch.allclose(scale[valid], peak[valid] / 7, rtol=2e-7, atol=0)
            assert (values.float() * 7 / peak - codes).abs()[
                valid
            ].max().item() <= 0.500001
            restored = (
                (codes * scale).bfloat16().float().to(values.dtype).view(torch.uint8)
            )
            assert torch.equal(restored[valid], actual[valid])
        table.add_(4)
        slots[:-1].add_(256)
        print("replay passed", start)


if __name__ == "__main__":
    if not __debug__ or sys.argv[1] not in ("mix", "g128"):
        raise ValueError("select mix or g128; enable assertions")
    torch.manual_seed(123)
    with torch.cuda.stream(torch.cuda.Stream()):
        mix = sys.argv[1] == "mix"
        check(Native(3584, mix), mix)
