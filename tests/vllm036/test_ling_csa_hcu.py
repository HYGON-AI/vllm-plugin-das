# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from hcu_vllm_das.models.ling_csa.csa import csa_select_tokens
from hcu_vllm_das.models.ling_csa.csa_decode import select_decode_indices

pytestmark = pytest.mark.hcu


def test_csa_long_decode_matches_stable_selection():
    scores = torch.zeros((6, 65536), device="cuda")
    scores[:, -1] = 1
    scores[:, 1023:1026] = 2
    lengths = torch.tensor([0, 2051, 2052, 131077, 262143, 262144], device="cuda")
    expected = csa_select_tokens(scores, lengths, ratio=4, budget=2048)
    # Exercise a nonzero row offset and leave the padding untouched.
    output = torch.full((7, 2176), -1, device="cuda", dtype=torch.int32)
    select_decode_indices(scores, lengths - 1, lengths > 0, output[1:], 4, 2048)
    assert torch.equal(output[1:, :2051], expected)
    assert (output[0] == -1).all()
    assert (output[:, 2051:] == -1).all()


@pytest.mark.parametrize("capacity", [262144, 262145, 1048576])
def test_csa_capacity_does_not_force_full_sort(capacity, monkeypatch):
    from types import SimpleNamespace as NS

    from hcu_vllm_das.models.ling_csa import csa, csa_decode

    blocks = (capacity + 3) // 4
    lengths = torch.tensor([31, 2051, 2052, capacity, 0], device="cuda")
    logical = lengths - 1
    valid = lengths > 0
    scores = torch.zeros((5, blocks), device="cuda")
    scores[:, 17::31] = -0.0
    scores[:, 510:515] = 1
    scores[:, -2:] = 2
    output = torch.full((5, 2176), -7, dtype=torch.int32, device="cuda")
    owner = NS(budget=2048, ratio=4, max_decode_blocks=blocks, topk_indices_buffer=output)
    raw = NS(logical_positions=logical, token_to_req=torch.arange(5, device="cuda"))

    def score(*args, skip_up_to):
        assert skip_up_to == 512
        assert args[-1] == blocks
        return scores

    def forbidden(*args, **kwargs):
        pytest.fail("fixed-capacity decode used the full sort")

    monkeypatch.setattr(csa_decode, "score_decode_keys", score)
    monkeypatch.setattr(csa, "csa_select_tokens", forbidden)

    def run():
        csa.LingCSAIndexer._select_decode(owner, scores, scores, None, raw, None, valid)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    for current in (lengths, lengths.flip(0), lengths.roll(2)):
        logical.copy_(current - 1)
        valid.copy_(current > 0)
        graph.replay()
        expected = csa_select_tokens(scores, current, ratio=4, budget=2048)
        assert torch.equal(output[:, :2051], expected)
        assert (output[:, 2051:] == -7).all()


def test_csa_decode_graph_replays_paged_rows():
    from types import SimpleNamespace as NS

    from hcu_vllm_das.models.ling_csa.csa_decode import (
        score_decode_keys,
        store_decode_keys,
        update_decode_ring,
    )

    # Page zero is reserved. Two requests swap physical page order, and
    # the padded row must not consume a slot or change the page contents.
    device = "cuda"
    dim, ratio, heads = 128, 4, 32
    table = torch.tensor([[2], [1]], device=device, dtype=torch.int32)
    raw = NS(block_table=table,
             logical_positions=torch.tensor([3, 2, -1], device=device),
             token_to_req=torch.tensor([0, 1, -1], device=device, dtype=torch.int32))
    compressed = NS(block_table=table, storage_block_size=16)
    cache = torch.zeros((3, 16, dim + 4), dtype=torch.uint8, device=device)
    ring = torch.zeros((3, ratio, 2 * dim), device=device, dtype=torch.bfloat16)
    packed = torch.ones_like(ring[:, 0]).contiguous()
    keys = torch.ones((3, dim), device=device).to(torch.float8_e4m3fn)
    scales = torch.tensor([0.5, 2.0, 1.0], device=device)
    query = torch.ones((3, heads, dim), dtype=torch.bfloat16, device=device)
    weights = torch.ones((3, heads), device=device)
    indices = torch.full((3, 2176), -1, dtype=torch.int32, device=device)

    def run():
        _, _, valid = update_decode_ring(packed, None, raw, ring, None, ratio, dim)
        store_decode_keys(cache, keys, scales, raw, compressed, valid, ratio)
        scores = score_decode_keys(query, weights, cache, raw.logical_positions,
                                   raw.token_to_req, compressed, valid, ratio, 16)
        select_decode_indices(scores, raw.logical_positions, valid, indices, ratio, 2048)
        return scores

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        scores = run()
    graph.replay()
    assert scores[:, 0].tolist() == [heads * dim / 2, 0, 0]
    assert indices[1, :4].tolist() == [0, 1, 2, -1]
    assert torch.count_nonzero(cache[:2]) == 0
    raw.logical_positions[1] = 3
    query[0].neg_()
    graph.replay()
    assert scores[:, 0].tolist() == [0, heads * dim * 2, 0]
    assert indices[1, :5].tolist() == [0, 1, 2, 3, -1]
    assert (indices[2] == -1).all()
    assert torch.count_nonzero(cache[0]) == 0


@pytest.mark.parametrize("neox", [False, True])
def test_bailing_mrope_strided_mla_and_signed_positions(neox):
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.bailing_mrope import (
        BailingMRotaryEmbedding,
    )
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    config = VllmConfig(device_config=DeviceConfig("cuda"))
    with set_current_vllm_config(config):
        rope = BailingMRotaryEmbedding(
            64, 64, 64, 10000, neox, torch.bfloat16, [16, 8, 8]
        ).cuda()
        positions = torch.tensor([[0, 1, 4], [-2, 3, 1], [2, -4, 0]], device="cuda")
        q = torch.randn(3, 4, 192, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(3, 1, 576, device="cuda", dtype=torch.bfloat16)
        prefix = q[..., :-64].clone()
        views = (q[..., -64:], k[..., -64:])
        expected = rope.forward_native(positions, *views)
        actual = rope(positions, *views)
        for result, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(result, ref, atol=0.016, rtol=0.016)
        assert torch.equal(q[..., :-64], prefix)


def test_sparse_prefill_scores_cached_and_new_groups(monkeypatch):
    """A 7-token chunk follows 8 cached tokens. One new group beats a cached one."""
    from types import SimpleNamespace as NS

    from hcu_vllm_das.models.ling_csa import csa

    def ids(values):
        return torch.tensor(values, device="cuda", dtype=torch.int64)

    x = torch.ones((7, 128), dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(8, 15, device="cuda")
    cache = torch.zeros((2, 4, 1, 132), dtype=torch.uint8, device="cuda")
    ring = torch.zeros((2, 4, 1, 256), dtype=x.dtype, device=x.device)
    raw = NS(num_actual_tokens=7, max_seq_len=15, logical_positions=positions,
             token_to_req=torch.zeros_like(positions), block_table=ids([[1]]),
             chunks=[(0, 0, 7, 15)], tail_slots=lambda ratio: ids([-1] * 4 + [4, 5, 6]))
    compressed = NS(block_table=ids([[1]]), storage_block_size=4,
                    slot_mapping=ids([-1, -1, -1, 6, -1, -1, -1]))
    ctx = NS(attn_metadata={"raw": raw, "compressed": compressed})
    monkeypatch.setattr(csa, "get_forward_context", lambda: ctx)

    def quantize(values):
        return values.to(torch.float8_e4m3fn), torch.ones(len(values), device=x.device)

    csa.store_csa_index_keys(cache, ids([4, 5]), *quantize(x[:2] * 0.5))
    indexer = NS(
        raw_key_cache=NS(prefix="raw", key_cache=ring, rope_position_cache=None),
        compressed_key_cache=NS(prefix="compressed", kv_cache=cache),
        topk_indices_buffer=torch.empty((7, 16), device=x.device, dtype=torch.int32),
        ratio=4, budget=8, head_dim=128, n_heads=1, is_mrope=False, speculative=False,
        weighted_pooling=False, wk=lambda rows: (rows,), k_norm=NS(forward_native=lambda k: k),
        _rope=lambda k, pos: k, _quantize=quantize,
        _query_and_weights=lambda qr, h, pos: (h[:, None], h[:, :1]),
    )
    output = csa.LingCSAIndexer._forward_eager(indexer, x, x, positions)
    assert output[0, :10].tolist() == list(range(9)) + [-1]
    assert output[-1, :11].tolist() == [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14]
    assert (output[:, 11:] == -1).all()
    torch.testing.assert_close(ring[1, :3, 0, :128], x[-3:])


def test_kda_chunk_metadata_recomputed_on_piecewise_replay():
    """Exercise the real Core KDA boundary and FLA host read without weights."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context
    from vllm.plugins import load_general_plugins
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

    load_general_plugins()
    from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3KimiDeltaAttention

    class Context:
        cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE

        @property
        def attn_metadata(self):
            # Emulate new request metadata on each replay. Fresh storage is
            # essential because FLA caches chunk indices by tensor identity.
            chunks = prepare_chunk_indices(lengths.clone(), 64)
            output.fill_(chunks.shape[0])
            return None  # Stop at Core's profiling exit, before layer math.

    with torch.cuda.stream(torch.cuda.Stream()), override_forward_context(Context()):
        lengths = torch.tensor([0, 16, 32], dtype=torch.int32, device="cuda")
        output = torch.empty(1, device="cuda")
        result = torch.empty_like(output)
        prepare_chunk_indices(lengths.clone(), 64)
        with BreakableCUDAGraphCapture() as graph:
            output.zero_()
            BailingMoeV3KimiDeltaAttention._forward(object(), *([output] * 6))
            result.copy_(output)
        assert graph.num_eager_breaks == 1
        for end, expected in [(32, 2), (145, 4), (81, 3)]:
            lengths[2].fill_(end)
            graph.replay()
            assert result.item() == expected


def test_csa_decode_shaped_capture_replays_prefill_metadata():
    """A shared bucket must not freeze the capture batch's decode path."""
    from types import SimpleNamespace as NS

    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    from hcu_vllm_das.models.ling_csa.csa import LingCSAIndexer

    raw = NS(num_actual_tokens=4, num_prefills=0, decode_query_len=1)
    ctx = NS(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
             attn_metadata={"raw": raw})

    class Indexer:
        forward = LingCSAIndexer.forward
        speculative = False
        raw_key_cache = NS(prefix="raw")

        def _forward_decode(self, *args):
            self.topk_indices_buffer.fill_(99)
            return self.topk_indices_buffer

    with torch.cuda.stream(torch.cuda.Stream()), override_forward_context(ctx):
        indexer = Indexer()
        x = torch.zeros(4, 1, device="cuda")
        buf = torch.empty(4, 1, device="cuda", dtype=torch.int32)
        result = torch.empty_like(buf)
        indexer.topk_indices_buffer = buf
        # Stop after reading fresh metadata, before launching layer math.
        # The first read in forward used to bypass this boundary entirely.
        @eager_break_during_capture
        def record_batch(hidden_states, qr, positions):
            buf.fill_(ctx.attn_metadata["raw"].num_prefills)
            return buf

        indexer._forward_eager = record_batch
        with BreakableCUDAGraphCapture() as graph:
            buf.zero_()
            indexer.forward(x, x, x)
            result.copy_(buf)
        assert graph.num_eager_breaks == 1
        for count in (1, 2, 0):
            ctx.attn_metadata = {"raw": NS(num_prefills=count)}
            graph.replay()
            assert result[:, 0].tolist() == [count] * 4

        ctx.cudagraph_runtime_mode = CUDAGraphMode.FULL
        ctx.attn_metadata = {"raw": raw}
        indexer.forward(x, x, x)
        assert buf[:, 0].tolist() == [99] * 4
