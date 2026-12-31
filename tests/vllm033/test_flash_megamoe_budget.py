# SPDX-License-Identifier: Apache-2.0
"""Check that global PCP budgets respect the local MegaMoE storage bound."""
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.models.hy_v4_flash.deepep_ht_runtime import validate_token_budgets


@pytest.mark.parametrize('pcp,seqs,batched', [
    (2, 1, 16380), (4, 8, 16384), (8, 16, 16384), (8, 16, 65280),
])
@pytest.mark.parametrize('scheduled', [None, 512])
def test_rank_budget(pcp, seqs, batched, scheduled):
    scheduler = NS(max_num_seqs=seqs, max_num_batched_tokens=batched,
                   max_num_scheduled_tokens=scheduled)
    before = vars(scheduler).copy()
    validate_token_budgets(scheduler, megamoe_pcp_size=pcp)
    assert vars(scheduler) == before
    with pytest.raises(ValueError):
        validate_token_budgets(scheduler)


@pytest.mark.parametrize('pcp,seqs,batched,scheduled', [
    (2, 1, 16381, None), (8, 16, 65281, None), (4, 8, 16384, 16385),
    (4, 0, 16384, None), (4, 8, 16384, False), (4, 8, 16384.0, None),
])
def test_invalid_rank_budget(pcp, seqs, batched, scheduled):
    scheduler = NS(max_num_seqs=seqs, max_num_batched_tokens=batched,
                   max_num_scheduled_tokens=scheduled)
    with pytest.raises(ValueError):
        validate_token_budgets(scheduler, megamoe_pcp_size=pcp)
