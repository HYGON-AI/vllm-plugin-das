"""CPU bounds for the FP4 reader, independent of model or device imports."""
import pytest

from hcu_vllm_das.fp4_workspace import (
    prefill_chunk_rows,
    query_chunk_rows,
    workspace_bytes,
)


def test_query_rows_respect_fixed_aligned_score_width():
    assert query_chunk_rows(65536, 256 * 1024**2) == 1024
    assert query_chunk_rows(65, 4 * 68 * 3) == 3
    assert query_chunk_rows(65536, 1) == 1


@pytest.mark.parametrize('width,budget', [(0, 10), (10, 0), (-1, 10)])
def test_invalid_bound_refused(width, budget):
    with pytest.raises(ValueError):
        query_chunk_rows(width, budget)


def budget(**overrides):
    args = dict(query_rows=32768, decode_rows=128, max_model_len=65536,
                total_seq_lens=65536, topk_tokens=2048, num_query_heads=32,
                max_logits_bytes=256 * 1024**2, physical_page_size=64)
    return workspace_bytes(**dict(args, **overrides))


def test_prefill_budget_saturates_after_query_chunk_cap():
    assert budget(query_rows=2048) == budget(query_rows=32768)
    assert budget() < 1100 * 1024**2


def test_long_model_keeps_32k_prefill_row_capacity():
    logits_budget = 512 * 1024**2
    assert query_chunk_rows(524288, logits_budget) == 256
    assert prefill_chunk_rows(524288, 16384, logits_budget) == 4096
    assert prefill_chunk_rows(524288, 524288, logits_budget) == 256


@pytest.mark.parametrize('width', [4, 16384, 32768, 65536, 524288])
def test_profile_covers_live_width_and_rows(width):
    max_logits_bytes = 512 * 1024**2
    rows = min(8192, prefill_chunk_rows(524288, width, max_logits_bytes))
    live = width * 76 + rows * (10 * width + 512 * 96 + 32 * 128 * 2) + width * 8
    assert budget(query_rows=8192, decode_rows=0, max_model_len=524288,
                  total_seq_lens=524288, topk_tokens=512,
                  max_logits_bytes=max_logits_bytes) >= live


def test_only_noncanonical_decode_pages_need_staging():
    assert budget(physical_page_size=32) > budget(physical_page_size=64)
    assert budget(physical_page_size=128) == budget(physical_page_size=32)
    assert budget(decode_rows=0, physical_page_size=32) == budget(decode_rows=0)


def test_empty_and_decode_rows_are_bounded_by_actual_queries():
    assert budget(query_rows=0) == 0
    assert budget(query_rows=1, decode_rows=128) == budget(query_rows=1, decode_rows=1)


def test_persistent_decode_pool_is_excluded_from_transient_budget():
    args = dict(query_rows=128, decode_rows=128, max_model_len=65536,
                total_seq_lens=0, topk_tokens=2048, num_query_heads=32,
                max_logits_bytes=256 * 1024**2, physical_page_size=32)
    transient = workspace_bytes(**args, persistent_staging=True)
    combined = workspace_bytes(**args)
    pool_bytes = 128 * 65536 * 68
    assert combined - transient == pool_bytes


def test_bounded_profile_covers_one_million_token_context_without_giant_scratch():
    from hcu_vllm_das.fp4_workspace import bounded_prefill_rows

    length = 1024**2
    kwargs = dict(query_rows=4608, decode_rows=192, max_model_len=length,
                  total_seq_lens=bounded_prefill_rows(16 * length, length),
                  topk_tokens=512, num_query_heads=32, max_logits_bytes=32 * 1024**2,
                  physical_page_size=64, persistent_staging=True)
    assert kwargs['total_seq_lens'] == 3 * length
    assert workspace_bytes(**kwargs) > 1024**3
    assert workspace_bytes(**kwargs, decode_group_rows=6) < 340 * 1024**2


def test_high_memory_short_prefill_uses_larger_row_batches_within_budget():
    logits_budget = 32 * 1024**2
    assert prefill_chunk_rows(524288, 1024, logits_budget) == 256
    assert prefill_chunk_rows(524288, 1024, logits_budget,
                              widen_short_prefill=True) == 2048
    assert prefill_chunk_rows(524288, 4096, logits_budget,
                              widen_short_prefill=True) == 256
    assert prefill_chunk_rows(524288, 1024, 4 * 1024 * 4,
                              widen_short_prefill=True) == 4
    assert prefill_chunk_rows(524288, 1024, 512 * 1024**2,
                              widen_short_prefill=True) == 4096


def test_profile_covers_larger_short_prefill_batches():
    query_rows, short_width = 4096, 2048
    logits_budget = 32 * 1024**2
    rows = prefill_chunk_rows(524288, short_width, logits_budget,
                              widen_short_prefill=True)
    minimum_bytes = rows * (10 * short_width + 512 * 96 + 32 * 128 * 2)
    assert budget(query_rows=query_rows, decode_rows=0, max_model_len=524288,
                  total_seq_lens=0, topk_tokens=512,
                  max_logits_bytes=logits_budget,
                  widen_short_prefill=True) >= minimum_bytes
