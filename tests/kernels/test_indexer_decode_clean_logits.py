# SPDX-License-Identifier: Apache-2.0
"""Real decode logits keep valid scores while omitting the cleanup clamp."""

import pytest
import torch

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize("next_n", [1, 2])
def test_decode_cleaning_default_preserves_scores_without_clamp(monkeypatch, next_n):
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("a live HCU/ROCm device is required")

    import lightop.attention.mqa as mqa
    from vllm_hcu.patch.platform.core_fix import patch_lightop_indexer_clean_logits

    patch_lightop_indexer_clean_logits.apply_to_module(mqa)
    monkeypatch.delenv("VLLM_HCU_INDEXER_DECODE_CLEAN_LOGITS", raising=False)
    monkeypatch.setenv("LIGHTOP_PAGED_MQA_LOGITS_BACKEND", "0")
    torch.manual_seed(528)
    device = torch.device("cuda", 0)
    batch, heads, width, block, pages = 2, 32, 128, 64, 8
    q = (torch.randn((batch, next_n, heads, width), device=device) * .2).to(
        torch.float8_e4m3fn
    )
    kv = torch.empty((pages, block, 1, width + 4), device=device, dtype=torch.uint8)
    kv[..., :width] = (torch.randn((pages, block, 1, width), device=device) * .2).to(
        torch.float8_e4m3fn
    ).view(torch.uint8)
    kv[..., width:] = torch.ones(
        (pages, block, 1, 1), device=device, dtype=torch.float32
    ).view(torch.uint8)
    weights = torch.rand((batch * next_n, heads), device=device, dtype=torch.float32)
    lengths = torch.tensor([117, 241], device=device, dtype=torch.int32)
    tables = torch.arange(pages, device=device, dtype=torch.int32).reshape(batch, -1)
    max_context_len = tables.shape[1] * block
    schedule = mqa.get_paged_mqa_logits_metadata(
        lengths, block, torch.cuda.get_device_properties(device).multi_processor_count
    )
    args = (q, kv, weights, lengths, tables, schedule, max_context_len)

    reference = mqa.paged_mqa_logits(*args, clean_logits=True)
    mqa.paged_mqa_logits(*args)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        actual = mqa.paged_mqa_logits(*args)
    assert not any("aten::clamp" in e.key for e in prof.key_averages())

    with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
        captured = mqa.paged_mqa_logits(*args)
    graph.replay()
    torch.cuda.synchronize()
    for row, length in enumerate([117, 241]):
        for token in range(next_n):
            i = row * next_n + token
            torch.testing.assert_close(actual[i, :length], reference[i, :length], rtol=0, atol=0)
            torch.testing.assert_close(captured[i, :length], reference[i, :length], rtol=0, atol=0)
            assert torch.equal(
                actual[i, :length].topk(16).indices,
                reference[i, :length].topk(16).indices,
            )
