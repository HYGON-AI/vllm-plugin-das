# SPDX-License-Identifier: Apache-2.0
"""D576 sparse attention with discontiguous pages and an empty attention bank."""
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize("width", [128, 2048])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_local_sparse_queries_and_lse(width, use_fp8):
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
    from vllm.platforms import current_platform
    from hcu_vllm_das.models.glm_loop.hcu.local_sparse import local_attention

    torch.manual_seed(36)
    q = torch.randn(3, 64, 576, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(6, 64, 576, device="cuda", dtype=torch.bfloat16)[::2]
    scale = torch.tensor(0.5 if use_fp8 else 1., device="cuda")
    if use_fp8:
        dtype = current_platform.fp8_dtype()
        q, cache = q.to(dtype), cache.to(dtype)
    layer = NS(_k_scale=scale, _q_scale=scale, impl=NS(scale=0.06))

    def indices(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)

    metadata = NS(block_size=64, block_table=indices([[2, 0], [1, 2]]),
                  req_id_per_token=indices([0, 1, 0]))
    ids = torch.full((3, width), -1, device="cuda", dtype=torch.int32)
    ids[:2, :3] = indices([[0, 63, 64], [2, 64, 65]])
    out, lse = local_attention(flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer)
    values = cache.float().flatten(0, 1)[indices([[128, 191, 0], [66, 128, 129]])] * scale
    logits = (q[:2].float() * scale) @ values.transpose(-1, -2) * 0.06
    expected = logits.softmax(-1) @ values[:, :, :512]
    torch.testing.assert_close(out[:2].float(), expected, atol=0.03, rtol=0.01)
    torch.testing.assert_close(lse[:2], logits.logsumexp(-1), atol=1e-4, rtol=1e-4)
    assert not out[2].count_nonzero() and torch.isneginf(lse[2]).all()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        local_attention(flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        replay_out, replay_lse = local_attention(
            flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer,
        )
    ids[0, :3] = indices([4, 5, 6])
    graph.replay()
    eager_out, eager_lse = local_attention(
        flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer,
    )
    assert not torch.equal(out[0], eager_out[0])
    torch.testing.assert_close(replay_out, eager_out)
    torch.testing.assert_close(replay_lse, eager_lse)


@pytest.mark.parametrize("use_fp8", [False, True])
def test_later_cycle_two_banks_changed_graph(monkeypatch, use_fp8):
    """Check the actual local prefix/window merge against one FP32 softmax."""
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
    from vllm.platforms import current_platform
    from hcu_vllm_das.models.glm_loop.hcu import attention

    torch.manual_seed(54)
    cls = attention.GlmLoopHCULaterCycleAttention
    dtype = current_platform.fp8_dtype() if use_fp8 else torch.bfloat16

    def data(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16).to(dtype)

    def ints(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    # Include the 224/448 image prompt lengths and a window crossing two pages.
    lengths = ints([92, 284, 130])
    table = ints([[3, 0, 1, 2, 4], [2, 4, 3, 1, 0], [4, 1, 0, 3, 2]])
    meta = NS(num_actual_tokens=3, block_size=64, block_table=table,
              req_id_per_token=ints([0, 1, 2]), query_start_loc=ints([0, 1, 2, 3]),
              seq_lens=lengths)
    src_meta = NS(**{**vars(meta), "block_table": table.flip(1)})
    prefix = data(10, 64, 576)[::2]
    window = data(15, 64, 576)[::3]
    q = data(3, 64, 576)
    topk = torch.full((3, 2048), -1, dtype=torch.int32, device="cuda")
    topk[:, :3] = ints([[0, 1, 91], [0, 128, 283], [1, 64, 129]])
    src = NS(_k_scale=torch.tensor(0.5 if use_fp8 else 1., device="cuda"))
    monkeypatch.setattr(attention, "get_attention_context",
                        lambda name: (src_meta, src, prefix, None))
    layer = NS(impl=NS(scale=0.06), loop_source_layer_name="prefix",
               topk_indices_buffer=topk, kv_cache=window, loop_step_cache=None,
               loop_window_offsets=ints(list(range(0, -128, -1))),
               _k_scale=torch.tensor(1.5 if use_fp8 else 1., device="cuda"),
               _q_scale=torch.tensor(0.75 if use_fp8 else 1., device="cuda"),
               _local_sparse=flash_mla_sparse_fwd,
               _build_q_for_attn=lambda nope, packed, count: packed[:count],
               _compute_uv_out=lambda merged, out, count: out.copy_(merged),
               _sequence_positions=cls._sequence_positions)
    layer._window_indices = lambda pos: cls._window_indices(layer, pos)
    layer._step_window_indices = lambda m: cls._step_window_indices(layer, m)

    def run():
        out = torch.empty(3, 64, 512, device="cuda", dtype=torch.bfloat16)
        cls._attend_mqa(layer, None, q, meta, out)
        return out

    def reference():
        outputs = []
        for i, length in enumerate(lengths.tolist()):
            ids = topk[i, :3].long()
            win = torch.arange(max(0, length - 128), length, device="cuda")
            a = prefix.float()[src_meta.block_table[i, ids // 64], ids % 64]
            b = window.float()[table[i, win // 64], win % 64]
            values = torch.cat([a * src._k_scale, b * layer._k_scale])
            logits = (q[i].float() * layer._q_scale) @ values.T * layer.impl.scale
            outputs.append(logits.softmax(-1) @ values[:, :512])
        return torch.stack(outputs)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        initial = run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(initial.float(), reference(), atol=0.03, rtol=0.01)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        replay = run()
    lengths.copy_(ints([130, 284, 256]))
    topk[:, 0] = ints([121, 257, 171])
    table.copy_(table.roll(1, dims=1))
    graph.replay()
    assert not torch.equal(initial, replay)
    torch.testing.assert_close(replay.float(), reference(), atol=0.03, rtol=0.01)
    torch.testing.assert_close(replay, run())
