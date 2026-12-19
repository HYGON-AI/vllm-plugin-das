# SPDX-License-Identifier: Apache-2.0
import sys
from types import ModuleType, SimpleNamespace

import pytest
from hcu_vllm_das.qwen4_dmtp_ops import flash_attn_provider, install_bounded_cow


@pytest.fixture
def flash(monkeypatch):
    native = SimpleNamespace(dmtp_paged_attention_fp8=len, store_kv_fp8=id)
    package = SimpleNamespace(dmtp_paged_attn_fp8_func=lambda: 1, store_kv_fp8_func=lambda: 2)
    interface = SimpleNamespace(flash_attn_cuda=native, **vars(package))
    monkeypatch.setitem(sys.modules, "flash_attn", package)
    monkeypatch.setitem(sys.modules, "flash_attn.flash_attn_interface", interface)
    return package, interface, native


def test_flash_attn_preserves_launch_failure(flash):
    def fail():
        raise NotImplementedError("launch failed")

    package, interface, _ = flash
    package.store_kv_fp8_func = interface.store_kv_fp8_func = fail
    provider = flash_attn_provider()
    assert provider.dmtp_paged_attn_fp8_e5m2() == 1
    with pytest.raises(NotImplementedError, match="launch failed"):
        provider.store_kv_fp8_e5m2()


@pytest.mark.parametrize("name", ["dmtp_paged_attn_fp8_func", "store_kv_fp8_func"])
@pytest.mark.parametrize("case", ["missing", "cached", "native_missing", "native_stub"])
def test_flash_attn_requires_both_real_exports(flash, name, case):
    class Missing:
        def __call__(self, *args):
            pytest.fail("stub must not be called")

    package, interface, native = flash
    symbol = "store_kv_fp8" if name == "store_kv_fp8_func" else "dmtp_paged_attention_fp8"
    if case == "missing":
        delattr(package, name)
    elif case == "cached":
        stub = Missing()
        setattr(package, name, stub)
        setattr(interface, name, stub)
    elif case == "native_missing":
        delattr(native, symbol)
    else:
        setattr(native, symbol, Missing())
    assert flash_attn_provider() is None


def test_flash_attn_does_not_resolve_lazy_stubs(flash, monkeypatch):
    class Stub(ModuleType):
        def __getattr__(self, name):
            pytest.fail(f"unexpected lazy lookup: {name}")

    stub = Stub("flash_attn")
    assert stub.__spec__ is None
    monkeypatch.setitem(sys.modules, "flash_attn", stub)
    assert flash_attn_provider() is None
    monkeypatch.delitem(sys.modules, "flash_attn.flash_attn_interface")
    assert flash_attn_provider() is None


@pytest.mark.parametrize("case", ["disjoint", "chain", "duplicate", "other", "small"])
def test_prefix_cow_snapshot_and_order(case):
    class Draft:
        pass

    events = []

    def copy_pages(pages, count, pairs):
        assert count == len(pages)
        events.append(len(pairs))
        snapshot = [pages[src] for src, _ in pairs]
        for value, (_, dst) in zip(snapshot, pairs):
            pages[dst] = value

    class Runner:
        def update_requests(self, output):
            events.append("zero")
            self.kv_caches[0] = 0
            if output.kv_cache_block_copies:
                copy_pages(
                    self.kv_caches, len(self.kv_caches), output.kv_cache_block_copies
                )

    module = SimpleNamespace(
        GPUModelRunner=Runner, copy_kv_cache_blocks_inplace=copy_pages
    )
    install_bounded_cow(module, Draft)
    install_bounded_cow(module, Draft)
    runner = Runner()
    runner.speculator = None if case == "other" else Draft()
    runner.kv_caches = list(range(1, 401))
    runner.kv_cache_config = SimpleNamespace(num_blocks=400)
    pairs = [(i % 8, i + 200) for i in range(4 if case == "small" else 150)]
    if case == "chain":
        pairs[-1] = (200, 399)
    elif case == "duplicate":
        pairs[-1] = (7, 200)
    output = SimpleNamespace(kv_cache_block_copies=pairs)
    expected = runner.kv_caches.copy()
    expected[0] = 0
    snapshot = expected.copy()
    for src, dst in pairs:
        expected[dst] = snapshot[src]
    runner.update_requests(output)
    assert output.kv_cache_block_copies is pairs
    assert runner.kv_caches == expected
    assert events[0] == "zero"
    if case == "disjoint":
        assert max(events[1:]) < len(pairs)
    else:
        assert events[1:] == [len(pairs)]
