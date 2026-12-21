# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the precision criteria used by the release test."""

import pytest

from tests.integration.server.test_qwen3_32b_triton_release import _cache_hits, _score


@pytest.mark.parametrize(
    ("token_id", "logprob", "repeat_logprob", "id_match", "repeat", "within"),
    [
        (334, -0.50009, -0.50009, True, True, True),
        (334, -0.5001, -0.5001, True, True, False),
        (334, -0.6, -0.6, True, True, False),
        (335, -0.5, -0.5, False, True, False),
        (334, -0.5, -0.50001, True, False, True),
        (334, -0.0, 0.0, True, False, False),
    ],
)
def test_qwen3_release_score(
    token_id, logprob, repeat_logprob, id_match, repeat, within
):
    row = _score((token_id, logprob), (token_id, repeat_logprob), 334, "-0.5")
    assert row["id_match"] is id_match
    assert row["same_device_repeat"] is repeat
    assert row["logprob_within_limit"] is within
    if not id_match:
        assert row["logprob_abs_error"] is None


def test_prefix_cache_counter_required():
    help_text = "# HELP vllm:prefix_cache_hits_total A counter"
    with pytest.raises(AssertionError, match="Missing"):
        _cache_hits(help_text)
    assert _cache_hits(help_text, allow_uninitialized=True) == 0
    assert (
        _cache_hits(
            'vllm:prefix_cache_hits_total{engine="0"} 1.0\n'
            'vllm:prefix_cache_hits_total{engine="1"} 2.0\n'
            "vllm:prefix_cache_hits_total_created 1234.0"
        )
        == 3.0
    )
