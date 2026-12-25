# SPDX-License-Identifier: Apache-2.0
"""CPU-only contract tests for the Qwen4 DMTP Inductor policy."""
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das import qwen4_silu_xblock as silu


def _cfg(block, warps=4, **options):
    return NS(kwargs=dict(XBLOCK=block, **options), num_warps=warps, num_stages=1)


def _runtime(result):
    h = NS(
        check_autotune_cache=lambda *args: result,
        triton_config_to_hashable=lambda c: (
            tuple(sorted(c.kwargs.items())), c.num_warps, c.num_stages
        ),
    )
    silu._install(h)
    return h


@pytest.mark.parametrize("block,warps,opts", [
    (8192, 4, {"waves_per_eu": 2}), (512, 2, {}), (512, 4, {}), (1024, 4, {})
])
def test_cached_variant_only_changes_xblock(block, warps, opts):
    cfg = _cfg(block, warps, **opts)
    h = _runtime(([cfg], object(), {"autotune_cache_state": "hit"}))
    (new,), cache, info = h.check_autotune_cache(
        [cfg], "any.py", {"kernel_name": silu._KERNEL}
    )
    assert cache is None
    assert new.kwargs == {"XBLOCK": 1024, **opts}
    assert cfg.kwargs == {"XBLOCK": block, **opts}
    assert new.num_warps == warps and new.num_stages == 1
    assert info["only_config"] == h.triton_config_to_hashable(new)


@pytest.mark.parametrize("blocks", [[256, 512], [8192, 1024, 256]])
def test_miss_with_and_without_native_candidate(blocks):
    cfgs = [_cfg(b, i + 1) for i, b in enumerate(blocks)]
    h = _runtime((cfgs, object(), {}))
    (new,), cache, _ = h.check_autotune_cache(
        cfgs, None, {"kernel_name": silu._KERNEL}
    )
    assert new.kwargs["XBLOCK"] == 1024 and new.num_warps == 2
    assert [c.kwargs["XBLOCK"] for c in cfgs] == blocks
    assert cache is None


def test_scope_and_repeated_install():
    original = ([_cfg(8192)], object(), {})
    h = _runtime(original)
    once = h.check_autotune_cache
    silu._install(h)
    assert once is h.check_autotune_cache
    for name in ("unrelated", silu._KERNEL + "1", ""):
        assert once([], None, {"kernel_name": name}) is original
    missing = ([NS(kwargs={})], None, {})
    assert _runtime(missing).check_autotune_cache(
        [], None, {"kernel_name": silu._KERNEL}
    ) is missing


def test_rollback(monkeypatch):
    local = "VLLM_HCU_QWEN4_SILU_XBLOCK_1024"
    master = "VLLM_HCU_USE_CUSTOM_OPS"
    for k in (local, master):
        monkeypatch.delenv(k, raising=False)
    assert silu.qwen4_silu_xblock_enabled()
    for k in (local, master):
        monkeypatch.setenv(k, "0")
        assert not silu.qwen4_silu_xblock_enabled()
        monkeypatch.delenv(k)
