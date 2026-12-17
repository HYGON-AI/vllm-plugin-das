# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest
from hcu_vllm_das.qwen4_dmtp_ops import flash_attn_provider, install_bounded_cow


def test_flash_attn_requires_paired_reader_and_writer(monkeypatch):
    module = SimpleNamespace(dmtp_paged_attn_fp8_func=int)
    monkeypatch.setitem(sys.modules, "flash_attn", module)
    assert flash_attn_provider() is None
    module.store_kv_fp8_func = None
    assert flash_attn_provider() is None
    module.store_kv_fp8_func = str
    provider = flash_attn_provider()
    assert provider.dmtp_paged_attn_fp8_e5m2 is int
    assert provider.store_kv_fp8_e5m2 is str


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
