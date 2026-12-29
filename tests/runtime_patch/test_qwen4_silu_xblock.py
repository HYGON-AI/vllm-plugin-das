# SPDX-License-Identifier: Apache-2.0
"""CPU-only contract tests for the Qwen4 DMTP Inductor policy."""
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das import qwen4_silu_xblock as silu


def _cfg(block):
    return NS(kwargs=dict(XBLOCK=block, waves_per_eu=2), num_warps=4, num_stages=1)


def _runtime(*blocks):
    class Tuner:
        def __init__(self):
            self.inductor_meta = {"kernel_name": silu._KERNEL}
            self.triton_meta = {"signature": dict(silu._BACKBONE)}
            self.filename = "generated.py"
            self.compile_results = [NS(config=_cfg(b)) for b in blocks]
            self.launchers = []
            self.reloaded = self.saved = None

        def _ensure_kernel_loaded(self):
            self.reloaded = True

        def _precompile_config(self, cfg):
            assert self.reloaded
            return NS(config=cfg)

        def _make_launchers(self):
            self.launchers = [NS(config=c.config) for c in self.compile_results]

        def precompile(self, warm_cache_only=False):
            if not warm_cache_only:
                self._make_launchers()
            return 42

        def autotune_to_one_config(self, winner):
            self.saved = self.launchers[winner].config
            self.launchers = [self.launchers[winner]]
            self.compile_results = [self.compile_results[winner]]

    silu._install(NS(CachingAutotuner=Tuner))
    return Tuner()


@pytest.mark.parametrize("block", [2048, 4096, 8192])
def test_only_cap_large_cached_backbone(block):
    t = _runtime(block)
    original = t.compile_results[0].config
    assert t.precompile() == 42
    cfg = t.launchers[0].config
    assert cfg is t.compile_results[0].config
    assert cfg.kwargs == {"XBLOCK": 1024, "waves_per_eu": 2}
    assert original.kwargs["XBLOCK"] == block
    assert cfg.num_warps == 4 and cfg.num_stages == 1


@pytest.mark.parametrize("block", [256, 512, 1024, 8192])
def test_same_name_selector_keeps_tuning_even_for_large_block(block):
    t = _runtime(block)
    del t.triton_meta["signature"]["ks1"]
    original = t.compile_results[0].config
    t.precompile()
    assert t.launchers[0].config is original
    assert not t.reloaded


@pytest.mark.parametrize("block", [256, 512, 1024, None])
def test_small_or_unknown_block_is_unchanged(block):
    t = _runtime(block)
    original = t.compile_results[0].config
    t.precompile()
    assert not t.reloaded and t.launchers[0].config is original


@pytest.mark.parametrize("winner,expected", [(0, 512), (1, 1024)])
def test_miss_preserves_native_tuning_and_saved_winner(winner, expected):
    t = _runtime(512, 8192)
    t.precompile(warm_cache_only=True)
    assert not t.launchers and not t.reloaded
    t.precompile()
    assert len(t.launchers) == 2 and not t.reloaded
    t.autotune_to_one_config(winner)
    assert t.saved.kwargs["XBLOCK"] == (512, 8192)[winner]
    assert t.launchers[0].config.kwargs["XBLOCK"] == expected


def test_scope_and_repeated_install():
    t = _runtime(8192)
    once = type(t).precompile
    silu._install(NS(CachingAutotuner=type(t)))
    assert once is type(t).precompile
    t.inductor_meta["kernel_name"] += "1"
    t.precompile()
    assert not t.reloaded
    t.inductor_meta["kernel_name"] = silu._KERNEL
    t.triton_meta.clear()
    t.precompile()
    assert not t.reloaded


def test_restore_winner_if_recompilation_fails():
    t = _runtime(8192)
    original = t.compile_results

    def fail(cfg):
        raise RuntimeError("compile")

    t._precompile_config = fail
    t.precompile()
    assert t.compile_results is original
    assert t.launchers[0].config is original[0].config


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
