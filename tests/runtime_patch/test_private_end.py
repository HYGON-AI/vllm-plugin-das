# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from vllm_hcu.patch.platform.framework_opt import patch_scheduler as patch


def fixture():
    req = NS(num_tokens=9601, num_prompt_tokens=9601, num_computed_tokens=2432,
             shared_prefix_boundary=2432, num_preemptions=0, resumable=False)
    cfg = NS(speculative_config=None, kv_transfer_config=None,
             model_config=NS(architectures=["Qwen3_5MoeForConditionalGeneration"]),
             parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1))
    owner = NS(_hcu_private_prompt_end=True, connector=None, hash_block_size=64,
               use_eagle_block_drop=False, mamba_has_prefill_checkpoint_blocks=False,
               cache_config=NS(block_size=1216, mamba_cache_mode="align",
                               enable_prefix_caching=True), vllm_config=cfg)
    return owner, req


@pytest.mark.parametrize("obj,key,value", [
    ("owner", "_hcu_private_prompt_end", False),
    ("owner", "connector", object()),
    ("owner", "hash_block_size", 128),
    ("owner", "use_eagle_block_drop", True),
    ("owner", "mamba_has_prefill_checkpoint_blocks", True),
    ("cfg", "speculative_config", object()),
    ("cfg", "kv_transfer_config", object()),
    ("req", "num_preemptions", 1),
    ("req", "num_tokens", 9603),
    ("req", "resumable", True),
    ("req", "num_computed_tokens", 2431),
    ("req", "shared_prefix_boundary", 2496),
    ("cache", "mamba_cache_mode", "all"),
    ("cache", "enable_prefix_caching", False),
    ("parallel", "tensor_parallel_size", 2),
    ("parallel", "pipeline_parallel_size", 2),
    ("model", "architectures", ["Other"]),
])
def test_guards(obj, key, value):
    o, r = fixture()
    cfg = o.vllm_config
    target = dict(owner=o, cfg=cfg, req=r, cache=o.cache_config,
                  parallel=cfg.parallel_config, model=cfg.model_config)[obj]
    setattr(target, key, value)
    assert patch._finish_private_prompt(o, r, 7169, 6080, 1216, 0, 0) == 6080


@pytest.mark.parametrize("start,n,stop,local,ext,want", [
    (2432, 7169, 6080, 0, 0, 7169),
    (0, 7169, 6080, 2432, 0, 7169),
    (0, 7169, 6080, 0, 2432, 6080),
    (2432, 7169, 7168, 0, 0, 7169),
    (2432, 7168, 6080, 0, 0, 6080),
    (2432, 7169, 1216, 0, 0, 1216),
    (0, 9601, 8512, 0, 0, 8512),
    (2432, 7169, 7169, 0, 0, 7169),
])
def test_private_stop(start, n, stop, local, ext, want):
    o, r = fixture()
    r.num_computed_tokens = start
    r.num_tokens = r.num_prompt_tokens = start + local + ext + n
    r.shared_prefix_boundary = 0
    assert patch._finish_private_prompt(o, r, n, stop, 1216, local, ext) == want


def test_align_manager_leaves_unsaved_slots_null():
    import torch
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import MambaSpec

    spec = MambaSpec(block_size=1216, shapes=((3, 1),), dtypes=(torch.float32,),
                      mamba_cache_mode="align")
    pool = BlockPool(32, True, 64)
    m = MambaManager(kv_cache_spec=spec, block_pool=pool, enable_caching=True,
                      kv_cache_group_id=1, scheduler_block_size=1216)
    o, r = fixture()
    r.request_id = "a"
    r.block_hashes = [i.to_bytes(32, "big") for i in range(150)]
    m.allocate_new_blocks("a", 2432, 2432)
    m.cache_blocks(r, 2432, replay_boundary=0)
    prior = m.req_to_blocks["a"][1]
    assert prior.block_hash is not None
    m.allocate_new_blocks("a", 9601, 9601)
    m.cache_blocks(r, 9601, replay_boundary=0)
    slots = m.req_to_blocks["a"]
    assert len(slots) == 8 and slots[1] is prior
    assert all(b.is_null for b in slots[2:7])
    assert not slots[-1].is_null and slots[-1].block_hash is None


    # A following Decode token stays in the private slot, never a skipped slot.
    dst = slots[-1]
    assert m.allocate_new_blocks("a", 9602, 9602) == []
    assert m.req_to_blocks["a"][-1] is dst and dst.block_hash is None


@pytest.mark.parametrize("enabled,junction,expected", [
    (False, 2432, 6080), (True, 2432, 7169), (True, 3648, 1216),
])
def test_official_split(monkeypatch, enabled, junction, expected):
    from vllm.v1.core.sched.scheduler import Scheduler

    owner, req = fixture()
    req.num_computed_tokens = 0
    req.shared_prefix_boundary = junction
    owner.cache_config.block_size = 64
    owner.mamba_fine_grained_prefix_cache = True
    owner.mamba_partial_cache_hit = True
    del owner._hcu_private_prompt_end

    class Local:
        _mamba_block_aligned_split = Scheduler._mamba_block_aligned_split

        def __init__(self, *args):
            self.__dict__.update(vars(owner))

    monkeypatch.setenv("VLLM_HCU_PRIVATE_PROMPT_END", str(int(enabled)))
    patch._install_hybrid_mamba_split_block_size(Local, NS, lambda x: [x])
    group = NS(kv_cache_spec=NS(block_size=1216))
    scheduler = Local(owner.vllm_config, NS(kv_cache_groups=[group]), None, 1216)
    assert scheduler._mamba_block_aligned_split(req, 7169, 2432, 0) == expected
    assert owner.cache_config.block_size == 64


@pytest.mark.parametrize("prompt", [2495, 2496, 3648, 9727, 21891, 23456, 30017])
def test_every_accepted_start_is_aligned(prompt):
    owner, req = fixture()
    req.shared_prefix_boundary = 0
    req.num_tokens = req.num_prompt_tokens = prompt
    for start in range(0, prompt, 64):
        req.num_computed_tokens = start
        n = prompt - start
        aligned = prompt // 1216 * 1216 - start
        stop = aligned if aligned > 0 else prompt // 64 * 64 - start
        result = patch._finish_private_prompt(owner, req, n, stop, 1216, 0, 0)
        if result != stop:
            assert start >= 1216 and start % 1216 == 0
            assert prompt % 64 and start + result == prompt
            assert 0 < result - stop <= 1216
