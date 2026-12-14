"""HCU numerical checks for GPT-OSS multi-query attention sinks."""

import pytest
import torch

pytestmark = pytest.mark.hcu
_GEOMETRIES = [(8, 1, "bshd"), (16, 2, "bhsd")]


def _case(geometry, query_length, window):
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires an HCU/ROCm device")
    query_heads, kv_heads, layout = geometry
    torch.manual_seed(1729)
    keys = torch.randn(2, 64, kv_heads, 64, device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    queries = torch.randn(
        2 * query_length, query_heads, 64, device="cuda", dtype=torch.bfloat16
    )
    return dict(
        q=queries,
        k=keys if layout == "bshd" else keys.transpose(1, 2).contiguous(),
        v=values if layout == "bshd" else values.transpose(1, 2).contiguous(),
        cu_seqlens_q=torch.arange(3, device="cuda", dtype=torch.int32) * query_length,
        max_seqlen_q=query_length,
        max_seqlen_k=50,
        seqused_k=torch.tensor([30, 50], device="cuda", dtype=torch.int32),
        block_table=torch.tensor([[0], [1]], device="cuda", dtype=torch.int32),
        s_aux=torch.linspace(-3, 3, query_heads, device="cuda", dtype=torch.bfloat16),
        layout=layout, causal=True, window_size=window, softmax_scale=64 ** -0.5,
    )


def _reference(arguments):
    query = arguments["q"]
    keys, values = arguments["k"], arguments["v"]
    if arguments["layout"] == "bhsd":
        keys, values = keys.transpose(1, 2), values.transpose(1, 2)
    query_length = arguments["max_seqlen_q"]
    query_heads = query.shape[1]
    output = torch.empty_like(query, dtype=torch.float32)
    lse = torch.empty(query_heads, query.shape[0], device=query.device)
    window = arguments["window_size"][0]
    for batch_index, length in enumerate((30, 50)):
        begin, end = batch_index * query_length, (batch_index + 1) * query_length
        key = keys[batch_index, :length].float()
        value = values[batch_index, :length].float()
        key = key.repeat_interleave(query_heads // key.shape[1], dim=1)
        value = value.repeat_interleave(query_heads // value.shape[1], dim=1)
        logits = torch.einsum("qhd,khd->qhk", query[begin:end].float(), key) / 8
        positions = (
            torch.arange(query_length, device=query.device) + length - query_length
        )
        key_positions = torch.arange(length, device=query.device)
        allowed = key_positions[None, :] <= positions[:, None]
        if window >= 0:
            allowed &= key_positions[None, :] >= positions[:, None] - window
        logits.masked_fill_(~allowed[:, None, :], -torch.inf)
        sinks = arguments["s_aux"].float()[None, :, None].expand(query_length, -1, -1)
        logits = torch.cat((logits, sinks), dim=-1)
        probabilities = logits.softmax(dim=-1)[..., :-1]
        output[begin:end] = torch.einsum("qhk,khd->qhd", probabilities, value)
        lse[:, begin:end] = logits.logsumexp(dim=-1).T
    return output, lse


@pytest.mark.parametrize("geometry", _GEOMETRIES)
@pytest.mark.parametrize("query_length", [1, 2, 4, 8, 9])
@pytest.mark.parametrize("window", [(-1, -1), (16, 0)])
def test_gpt_oss_sinks_match_virtual_token_reference(geometry, query_length, window):
    arguments = _case(geometry, query_length, window)
    from flash_attn import flash_attn_varlen_func
    from vllm_hcu.v1.attention.backends.fa_utils import run_paged_attention

    expected, expected_lse = _reference(arguments)
    output = run_paged_attention(flash_attn_varlen_func, arguments)
    torch.testing.assert_close(output.float(), expected, atol=0.006, rtol=0.02)
    if query_length == 2:
        output, lse, *_ = run_paged_attention(
            flash_attn_varlen_func, dict(arguments, return_softmax_lse=True)
        )
        torch.testing.assert_close(output.float(), expected, atol=0.006, rtol=0.02)
        torch.testing.assert_close(lse, expected_lse, atol=0.006, rtol=0.02)


@pytest.mark.parametrize("geometry", _GEOMETRIES)
def test_gpt_oss_sink_fallback_replays_cuda_graph(geometry):
    arguments = _case(geometry, 2, (16, 0))
    from flash_attn import flash_attn_varlen_func
    from vllm_hcu.v1.attention.backends.fa_utils import run_paged_attention

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for warmup in range(3):
            run_paged_attention(flash_attn_varlen_func, arguments)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run_paged_attention(flash_attn_varlen_func, arguments)
    arguments["q"].mul_(0.5)
    graph.replay()
    torch.cuda.synchronize()
    expected, _ = _reference(arguments)
    torch.testing.assert_close(output.float(), expected, atol=0.006, rtol=0.02)
