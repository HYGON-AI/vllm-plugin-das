# SPDX-License-Identifier: Apache-2.0
"""Installed producer profile policy versus genuine Core zigzag partitions."""
import ast
from importlib.metadata import distribution
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch


def config(tokens=32768, requests=1024, width=16):
    return NS(scheduler_config=NS(max_num_batched_tokens=tokens,
                                  max_num_seqs=requests),
              parallel_config=NS(prefill_context_parallel_size=width))


def installed_scope():
    path = distribution('hcu-vllm-das-plugin').locate_file(
        'hcu_vllm_das/models/hy4_standard/pcp_runner.py')
    tree = ast.parse(path.read_text(encoding='utf-8'))

    class Parent:
        def _dummy_run(self, num_tokens, *args, **kwargs):
            return num_tokens, args, kwargs

    class Mixin:
        pass

    scope = {'_ProducerRunner': Mixin, '_PROFILE_BASE': Parent}
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
             and n.name in ('producer_profile_tokens', 'HYV4PCPProducerProfileRunner')]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope


@pytest.mark.parametrize('tokens,requests,expected', [
    (32768,1024,4096), (24576,1024,3584), (98304,256,6656),
    (16,1024,16), (1,1,1),
])
def test_producer_profile_omits_unreachable_decode_rows(tokens,requests,expected):
    assert installed_scope()['producer_profile_tokens'](config(tokens,requests)) == expected


@pytest.mark.parametrize('tokens,requests,width', [
    (0,1,16), (-1,1,16), (32,0,16), (32,True,16),
    (True,1,16), (32,1,1), (32,1,8), (32,1,True),
])
def test_invalid_profile_contract_is_rejected(tokens,requests,width):
    with pytest.raises(ValueError,match='profile|PCP|positive'):
        installed_scope()['producer_profile_tokens'](config(tokens,requests,width))


@pytest.mark.parametrize('profile', [False,True])
def test_installed_override_only_narrows_profile_calls(profile):
    scope = installed_scope()
    runner = scope['HYV4PCPProducerProfileRunner']()
    runner.vllm_config = config()
    marker = object()
    result = runner._dummy_run(32768, marker, is_profile=profile, other=marker)
    assert result == (4096 if profile else 32768, (marker,),
                      {'is_profile':profile,'other':marker})
    assert runner.vllm_config.scheduler_config.max_num_batched_tokens == 32768


def test_smaller_profile_and_normal_dummy_calls_are_preserved():
    scope = installed_scope()
    runner = scope['HYV4PCPProducerProfileRunner']()
    runner.vllm_config = config()
    assert runner._dummy_run(100,is_profile=True)[0] == 100
    assert runner._dummy_run(12000)[0] == 12000


@pytest.mark.parametrize('budget,limit', [(1,1),(32,32),(8192,256),(32768,1024)])
def test_bound_covers_all_real_core_prefill_partitions(budget,limit):
    from hcu_vllm_das.models.hy4_standard.pcp_manager import HYV4PCPProducerManager
    bound = installed_scope()['producer_profile_tokens'](config(budget,limit))
    rng = np.random.default_rng(20261129)
    cases = [[budget], [1]*min(limit,budget)]
    for n in sorted({1,min(7,limit,budget),min(limit,budget)}):
        # Maximize rounded segments and cover a skewed long-plus-short mixture.
        cases.append([budget-n+1]+[1]*(n-1))
        cases.append((rng.multinomial(budget-n,[1/n]*n)+1).tolist())
    for counts in cases:
        counts = np.asarray(counts,dtype=np.int64)
        prefill = np.ones(len(counts),dtype=np.bool_)
        starts = np.r_[0,np.cumsum(counts)]
        for rank in range(16):
            manager = HYV4PCPProducerManager(16,rank,torch.device('cpu'),False)
            segments = manager._get_rank_segments(rank,counts,prefill,starts)
            assert sum(s.num_tokens for s in segments) <= bound
