# SPDX-License-Identifier: Apache-2.0
"""CPU-only contract tests for the Qwen4 DMTP Inductor policy."""
import sys
from threading import Lock
from types import SimpleNamespace as NS

import pytest
from hcu_vllm_das import qwen4_silu_xblock as silu


def _cfg(block):
    return NS(kwargs={"XBLOCK": block, "waves_per_eu": 2}, num_warps=4, num_stages=1)


def _runtime(*blocks):
    class Tuner:
        def __init__(self):
            self.inductor_meta = {"kernel_name": "triton_poi_fused_mul_silu_slice_0"}
            self.triton_meta = {"signature": {
                "in_ptr0": "*bf16", "out_ptr0": "*bf16", "ks0": "i64",
                "ks1": "i64", "xnumel": "i32", "XBLOCK": "constexpr",
            }}
            self.device_props = NS(type="hip", cc="gfx936")
            self.lock = Lock()
            self._plugins = []
            self._cached_launcher = None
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
    t._cached_launcher = object()
    assert t.precompile() == 42
    assert t._cached_launcher is None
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


@pytest.mark.parametrize("key", ["coordinate_descent_tuning", "combo_tuning_groups"])
def test_preserve_winner_for_followup_tuning(key):
    t = _runtime(8192)
    t.inductor_meta[key] = True
    t.precompile()
    assert not t.reloaded


def test_process_wide_hook_skips_foreign_tuners():
    t = _runtime(8192)
    t.device_props.cc = "gfx928"
    t.precompile()
    assert not t.reloaded
    t.device_props.cc = "gfx936"
    t._plugins = [object()]
    t.precompile()
    assert not t.reloaded


def test_private_api_change_does_not_break_native_precompile():
    t = _runtime(8192)
    del t.triton_meta
    assert t.precompile() == 42
    assert t.launchers[0].config.kwargs["XBLOCK"] == 8192


def test_launcher_failure_restores_native_state():
    t = _runtime(8192)
    results = t.compile_results
    cached = t._cached_launcher = object()
    make = t._make_launchers

    def fail_capped():
        if t.compile_results is not results:
            raise RuntimeError("capped launcher")
        make()

    t._make_launchers = fail_capped
    assert t.precompile() == 42
    assert t.compile_results is results
    assert t.launchers[0].config is results[0].config
    assert t._cached_launcher is cached


def test_native_failure_is_propagated():
    t = _runtime(8192)

    def fail():
        raise RuntimeError("native launcher")

    t._make_launchers = fail
    with pytest.raises(RuntimeError, match="native launcher"):
        t.precompile()


def test_worker_scope(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_QWEN4_SILU_XBLOCK_1024", raising=False)
    installed = []
    monkeypatch.setattr(silu, "_install", installed.append)
    props = NS(gcnArchName="gfx936:sramecc+")
    torch = NS(version=NS(hip=None), cuda=NS(get_device_properties=lambda _: props))
    monkeypatch.setitem(sys.modules, "torch", torch)
    heuristics = object()
    runtime = NS(triton_heuristics=heuristics)
    monkeypatch.setitem(sys.modules, "torch._inductor.runtime", runtime)
    cfg = NS(parallel_config=NS(tensor_parallel_size=1))
    silu.install_qwen4_silu_xblock(cfg, 0)
    torch.version.hip = "6.0"
    silu.install_qwen4_silu_xblock(NS(parallel_config=None), 0)
    silu.install_qwen4_silu_xblock(NS(parallel_config=NS(tensor_parallel_size=2)), 0)
    props.gcnArchName = "gfx928"
    silu.install_qwen4_silu_xblock(cfg, 0)
    assert not installed
    props.gcnArchName = "gfx936:sramecc+"
    silu.install_qwen4_silu_xblock(cfg, 0)
    assert installed == [heuristics]


def test_rollback(monkeypatch):
    local = "VLLM_HCU_QWEN4_SILU_XBLOCK_1024"
    master = "VLLM_HCU_USE_CUSTOM_OPS"
    for k in (local, master):
        monkeypatch.delenv(k, raising=False)
    assert silu.qwen4_silu_xblock_enabled()
    for k in (local, master):
        monkeypatch.setenv(k, "0")
        assert not silu.qwen4_silu_xblock_enabled()
        silu.install_qwen4_silu_xblock(NS(parallel_config=None), "cpu")
        monkeypatch.delenv(k)
