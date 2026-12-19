# SPDX-License-Identifier: Apache-2.0
from hashlib import sha256
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das import qwen4_dmtp as dmtp


@pytest.fixture(params=["qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"])
def spec(monkeypatch, request):
    from vllm.config.speculative import SpeculativeConfig

    monkeypatch.setattr(SpeculativeConfig, "needs_eagle_block_drop",
                        SpeculativeConfig.needs_eagle_block_drop)
    dmtp._patch_dmtp_prefix_dependency()
    cfg = object.__new__(SpeculativeConfig)
    cfg.method = "dflash"
    cfg.target_model_config = NS(hf_config=NS(model_type=request.param))
    cfg.draft_model_config = NS(hf_config=NS(
        dflash_config={"use_hc": True, "mtp_prefix": True}
    ))
    cfg.disable_eagle_block_drop = False
    cfg.disable_lookahead_block_hashes = False
    return cfg


def lookahead(spec, transfer=None):
    from vllm.config import VllmConfig

    config = object.__new__(VllmConfig)
    config.speculative_config = spec
    config.kv_transfer_config = transfer
    config.cache_config = NS(enable_prefix_caching=True)
    return config.num_hash_lookahead_tokens


@pytest.mark.parametrize("page", [256, 2176])
@pytest.mark.parametrize("fallback", [False, True])
def test_branch_after_shared_prefix(spec, monkeypatch, page, fallback):
    from vllm.v1.core import kv_cache_utils as core
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    monkeypatch.setattr(core, "NONE_HASH", bytes(32), raising=False)
    spec.disable_lookahead_block_hashes = fallback
    assert lookahead(spec) == int(not fallback)
    hasher = core.get_request_block_hasher(
        64, lambda key: sha256(repr(key).encode()).digest(), lookahead(spec)
    )

    def hashes(tokens):
        return hasher(NS(
            all_token_ids=tokens, num_tokens=len(tokens), block_hashes=[],
            mm_features=[], cache_salt=None, prompt_embeds=None, lora_request=None,
        ))

    prefix = [1] * 4096
    a = hashes(prefix + [7] + [2] * 63)
    b = hashes(prefix + [9] + [2] * 63)
    if not fallback:
        assert len(a) == len(b) == 64
        assert a[:63] == b[:63] == hashes(prefix)
        assert a[63] != b[63]
        assert a == hashes(prefix + [7] + [3] * 63)

    pool = BlockPool(32, True, 64, num_hash_lookahead_tokens=lookahead(spec))
    blocks = pool.get_new_blocks(16)
    request = NS(block_hashes=a, num_tokens=4160)
    pool.cache_full_blocks(request, blocks, 0, 4096 // page, page, 0)
    for boundary in (4096, 4032):
        if boundary % page:
            pool.cache_partial_block(
                request, blocks[(boundary - 1) // page], boundary, 0, page
            )
    layout = FullAttentionSpec(
        block_size=page, num_kv_heads=2, head_size=256, dtype=torch.float8_e5m2
    )

    def hit(keys):
        return FullAttentionManager.find_longest_cache_hit(
            keys, 4159, [0], pool, layout,
            drop_eagle_block=spec.use_eagle_block_drop() and not lookahead(spec),
            alignment_tokens=64,
        )[1]

    assert hit(b) == 4032
    assert hit(a) == (4032 if fallback else 4096)


def test_drop_when_lookahead_unavailable(spec):
    assert lookahead(spec, transfer=object()) == 0
    assert spec.use_eagle_block_drop()
    spec.disable_lookahead_block_hashes = True
    assert lookahead(spec) == 0
    assert spec.use_eagle_block_drop()


def test_other_drafters_keep_core_policy(spec):
    spec.method = "dspark"
    assert not spec.needs_eagle_block_drop()
    spec.method = "mtp"
    assert spec.needs_eagle_block_drop()
    spec.method = "dflash"
    target_type = spec.target_model_config.hf_config.model_type
    spec.target_model_config.hf_config.model_type = "other"
    assert not spec.needs_eagle_block_drop()
    spec.target_model_config.hf_config.model_type = target_type
    assert spec.needs_eagle_block_drop()
    for key in ("use_hc", "mtp_prefix"):
        spec.draft_model_config.hf_config.dflash_config = {key: True}
        assert not spec.needs_eagle_block_drop()
