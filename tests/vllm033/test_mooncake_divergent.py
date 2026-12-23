# SPDX-License-Identifier: Apache-2.0
"""Regression tests for request-scoped Mooncake DMTP hits on the consumer."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das import mooncake_divergent as mod
from hcu_vllm_das.first_token import FIRST_TOKEN_KEY, FIRST_TOKEN_VERSION
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import RequestStatus


def manager(window=2048, *, dspine2=False):
    page = 2208 if dspine2 else 2144
    props = dict(num_kv_heads=1, head_size=64, dtype=torch.float16)
    state = MambaSpec(
        block_size=page, shapes=((4,),), dtypes=(torch.float32,),
        mamba_cache_mode="align", num_speculative_blocks=7 if dspine2 else 3,
    )
    specs = [
        state, state, state, state,
        CircularBufferSpec(block_size=12 if dspine2 else 8, **props),
        MLAAttentionSpec(block_size=page, tokens_per_state=4, **props),
    ]
    if not dspine2:
        specs.append(SlidingWindowSpec(block_size=page, sliding_window=window, **props))
    cfg = KVCacheConfig(
        num_blocks=1336, kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([f"layer{i}"], spec, is_eagle_group=not dspine2 and i in (5, 6))
            for i, spec in enumerate(specs)
        ],
        prefix_cache_retention_interval=0, hash_block_size=32,
    )
    return KVCacheManager(
        cfg, 262144, page, 32, max_in_flight_tokens=128 if dspine2 else 124,
        use_eagle=not dspine2, num_prefill_lookahead=1,
    )


def scheduler(role="kv_consumer", window=2048):
    model = NS(hf_text_config=NS(mtp_num_hidden_layers=1),
               hf_config=NS(model_type="qwen4_exp"))
    draft = NS(hf_config=NS(dflash_config={"use_hc": True, "mtp_prefix": True}))
    config = NS(
        kv_transfer_config=NS(kv_role=role, kv_connector="MooncakeConnector"),
        model_config=model, cache_config=NS(enable_prefix_caching=True),
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1,
                           prefill_context_parallel_size=1, decode_context_parallel_size=1),
        speculative_config=NS(method="dflash", target_model_config=model,
                              draft_model_config=draft),
    )
    return NS(vllm_config=config, kv_cache_manager=manager(window),
              aux_output_connector=None, _get_local_prefix_cache_hit=Mock())


def request(i=1, n=60000, prefix=51456):
    return NS(
        request_id=str(i), num_prompt_tokens=n, num_tokens=n+1,
        skip_reading_prefix_cache=False, num_preemptions=0,
        num_computed_tokens=0, num_in_flight_tokens=0, shared_prefix_boundary=0,
        status=RequestStatus.WAITING, mm_features=[], prompt_embeds=None,
        lora_request=None, _hcu_first_token_seeded=True,
        block_hashes=[
            (k if k < prefix//32 else i*100000+k).to_bytes(16, "big")
            for k in range(n//32)
        ],
        kv_transfer_params={
            FIRST_TOKEN_KEY: {"version": FIRST_TOKEN_VERSION, "token_id": 1,
                              "prompt_tokens": n},
            "do_remote_prefill": True, "remote_engine_id": "P",
            "remote_bootstrap_addr": "local", "transfer_id": str(i),
        },
    )


@pytest.mark.parametrize("n,common,expected,pages", [
    (60000, 51456, 49312, 5), (250000, 214400, 212256, 18),
    (60000, 2144, 0, 28), (51457, 51456, 49312, 2),
    (51456, 51456, 49312, 1),
    (51456 + 2047, 51456, 49312, 2),
    (51456 + 2048, 51456, 49312, 2),
])
def test_real_group_allocation(n, common, expected, pages):
    s = scheduler()
    mod._configure(s)
    cache = s.kv_cache_manager
    a, b = [request(i, n, common) for i in (1, 2)]
    assert cache.allocate_slots(a, 0, num_external_computed_tokens=n,
                                delay_cache_blocks=True) is not None
    assert s._get_local_prefix_cache_hit(b)[1] == 0
    cache.cache_blocks(a, n)
    assert cache.get_computed_blocks(b)[1] == 0
    blocks, hit, _, divergent = s._get_local_prefix_cache_hit(b)
    assert hit == expected and divergent == bool(expected)
    assert cache.allocate_slots(b, 0, hit, blocks, num_external_computed_tokens=n-hit,
                                delay_cache_blocks=True) is not None
    dst = cache.get_blocks(b.request_id).get_unhashed_block_ids_all_groups()
    assert len(dst[5]) == pages
    assert len(dst[6]) == (n+2143)//2144 - (n-2047)//2144
    assert all(dst[k] for k in (0, 1, 2, 3, 4, 6))
    src = cache.get_blocks(a.request_id).get_block_ids()
    assert not set(src[5]).intersection(dst[5])
    cache.free(b)
    cache.free(a)
    assert cache.block_pool.get_num_free_blocks() == 1335


@pytest.mark.parametrize("field,value", [
    ("num_preemptions", 1), ("num_computed_tokens", 1),
    ("_hcu_first_token_seeded", False), ("num_tokens", 60000),
    ("skip_reading_prefix_cache", True), ("prompt_embeds", object()),
    ("mm_features", [object()]), ("lora_request", object()), ("kv_transfer_params", None),
])
def test_common_lookup_for_ineligible_request(field, value):
    s = scheduler()
    original = s._get_local_prefix_cache_hit
    mod._configure(s)
    req = request()
    setattr(req, field, value)
    assert s._get_local_prefix_cache_hit(req, 2000) is original.return_value
    original.assert_called_once_with(req, 2000)


@pytest.mark.parametrize("key", ["do_remote_prefill", "remote_engine_id",
                                 "remote_bootstrap_addr", "transfer_id", FIRST_TOKEN_KEY])
def test_incomplete_remote(key):
    req = request()
    del req.kv_transfer_params[key]
    assert not mod._eligible(req)


def test_release_only():
    req = request()
    req.kv_transfer_params[FIRST_TOKEN_KEY]["release_only"] = True
    assert not mod._eligible(req)


@pytest.mark.parametrize("role,window", [("kv_producer", 2049), ("kv_both", 2049),
                                          ("kv_consumer", 2200)])
def test_unchanged_connector_or_layout(role, window):
    s = scheduler(role, window)
    original = s._get_local_prefix_cache_hit
    mod._configure(s)
    assert s._get_local_prefix_cache_hit is original


@pytest.mark.parametrize("hit", [49313, 60032, 57888])
def test_reject_unsafe_hit(hit):
    s = scheduler()
    original = s._get_local_prefix_cache_hit
    mod._configure(s)
    s.kv_cache_manager.get_computed_blocks_for_connector = Mock(return_value=(None, hit, 0, True))
    assert s._get_local_prefix_cache_hit(request()) is original.return_value


def test_disabled_and_idempotent(monkeypatch):
    monkeypatch.delenv("DAS_MOONCAKE_DIVERGENT_HITS", raising=False)
    original = Scheduler.__init__
    monkeypatch.setattr(Scheduler, "__init__", original)
    mod.install()
    assert Scheduler.__init__ is original
    monkeypatch.setenv("DAS_MOONCAKE_DIVERGENT_HITS", "1")
    monkeypatch.setenv(mod._MASTER_SWITCH, "0")
    mod.install()
    assert Scheduler.__init__ is original
    monkeypatch.setenv(mod._MASTER_SWITCH, "1")
    mod.install()
    wrapped = Scheduler.__init__
    assert wrapped is not original
    mod.install()
    assert Scheduler.__init__ is wrapped


@pytest.mark.parametrize("n", [456, 2144, 4287, 4288])
def test_proof_page_minimum(n):
    s = scheduler()
    original = s._get_local_prefix_cache_hit
    mod._configure(s)
    lookup = Mock(return_value=(None, 0, 0, False))
    s.kv_cache_manager.get_computed_blocks_for_connector = lookup
    req = request(n=n)
    s._get_local_prefix_cache_hit(req)
    if n < 4288:
        lookup.assert_not_called()
        original.assert_called_once_with(req, None)
    else:
        lookup.assert_called_once_with(req, None)
        original.assert_not_called()


@pytest.mark.parametrize("limit,expected", [(None, 6624), (4448, 4416)])
def test_dspine2_reserves_remote_suffix_without_eagle_drop(limit, expected):
    s = scheduler()
    sp = s.vllm_config.speculative_config
    sp.draft_model_config.hf_config = NS(architectures=["DFlashQwen4DSpine2DraftModel"])
    sp.num_speculative_tokens = 7
    cache = s.kv_cache_manager = manager(dspine2=True)
    assert not cache.coordinator.drop_eagle_group_ids
    assert cache.coordinator.enable_partial_hash_hits
    mod._configure(s)
    first, second = (request(i, 8832, 8832) for i in (1, 2))
    cache.allocate_slots(first, 0, num_external_computed_tokens=8832, delay_cache_blocks=True)
    cache.cache_blocks(first, 8832)
    blocks, hit, _, _ = s._get_local_prefix_cache_hit(second, limit)
    assert hit == expected
    assert cache.allocate_slots(second, 0, hit, blocks, num_external_computed_tokens=8832-hit,
                                delay_cache_blocks=True) is not None
    src = cache.get_blocks(first.request_id).get_block_ids()
    dst = cache.get_blocks(second.request_id).get_unhashed_block_ids_all_groups()
    assert len(dst[5]) == (8832 - hit) // 2208
    assert not set(src[5]).intersection(dst[5])
    cache.free(second)
    cache.free(first)
    assert cache.block_pool.get_num_free_blocks() == 1335
