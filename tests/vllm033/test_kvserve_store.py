# SPDX-License-Identifier: Apache-2.0
"""Portable Store boundary tests; no optional runtime or device required."""

import importlib.util
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest


@pytest.fixture
def mod():
    root = Path(__file__).resolve().parents[2] / "adapter_extension/src/hcu_vllm_das"

    def module(name):
        spec = importlib.util.spec_from_file_location(
            "test_plugin." + name, root / (name + ".py")
        )
        obj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obj)
        return obj

    class Base:
        def __init__(self, config, *args):
            self.config = config

    with patch.dict(
        "sys.modules",
        {
            "torch": ModuleType("torch"),
            "test_plugin": ModuleType("test_plugin"),
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector": NS(
                MooncakeStoreConnector=Base
            ),
        },
    ):
        codec = module("_kvserve_mixhq")
        with patch.dict("sys.modules", {"test_plugin._kvserve_mixhq": codec}):
            return module("kvserve_store")


def layout(mod):
    result = object.__new__(mod._Layout)
    result.group = 1
    result.blocks = 4
    result.base = 4096
    result.stride = 1024
    result.prefix = 12
    return result


def test_group_owns_the_page_not_the_address(mod):
    slab = layout(mod)
    assert slab.slab_address("m@group:0@hash", [5120], [1024]) is None
    assert slab.slab_address("m@group:1@hash", [5120], [1024]) == 5120


@pytest.mark.parametrize(
    "addresses,sizes",
    [([5121], [1024]), ([5120], [512]), ([8192], [1024]), ([4096, 4096], [1024, 1024])],
)
def test_reject_incomplete_pages(mod, addresses, sizes):
    with pytest.raises(ValueError):
        layout(mod).slab_address("m@group:1@hash", addresses, sizes)


def test_prefix_isolated_and_no_global_mutation(mod):
    extra = {"cache_prefix": "tenant"}
    cfg = NS(
        cache_config=NS(cache_dtype="fp8_e5m2"),
        model_config=NS(hf_config=NS(model_type="qwen4_moe")),
        parallel_config=NS(world_size=1),
        kv_transfer_config=NS(kv_connector_extra_config=extra),
    )
    obj = mod.KVServeStoreConnector(cfg, None, NS(hisparse_host_num_blocks=None))
    assert obj.config.kv_transfer_config.kv_connector_extra_config[
        "cache_prefix"
    ].endswith(":tenant")
    assert extra == {"cache_prefix": "tenant"}
    with pytest.raises(ValueError):
        mod.KVServeStoreConnector(cfg, None, NS(hisparse_host_num_blocks=100))


@pytest.mark.parametrize("received", [-1, 0, 511, 513])
def test_no_decode_for_misses_or_wrong_byte_counts(mod, received):
    proxy = object.__new__(mod._CompressedStore)

    proxy.layout = layout(mod)
    proxy.recv = NS(base=1234, stream=None, codec=Mock())
    mod.MixHQ.size = 512

    def get(keys, addresses, sizes):
        assert addresses == [[1234]] and sizes == [[512]]
        return [received]

    proxy.store = NS(batch_get_into_multi_buffers=get)
    assert proxy._batch(["m@group:1@hash"], [[5120]], [[1024]], None) == [-1]
    proxy.recv.codec.run.assert_called_once_with([], False, None)


def test_batch_capacity_counts_dense_slabs_only(mod):
    slab = layout(mod)
    keys = ["m@group:1@hash"] * 13 + ["m@group:0@hash"] * 4
    assert list(slab.batches(keys)) == [slice(0, 17)]
    keys.extend(["m@group:1@hash"] * 4)
    assert list(slab.batches(keys)) == [slice(0, 20), slice(20, 21)]


def test_partial_miss_keeps_wire_offsets_and_raw_group(mod):
    proxy = object.__new__(mod._CompressedStore)
    proxy.layout = layout(mod)
    proxy.recv = NS(base=1024, stream=None, codec=Mock())
    mod.MixHQ.size = 512
    proxy.store = NS(batch_get_into_multi_buffers=lambda *_: [-1, 1024, 512])
    keys = [f"m@group:{g}@hash" for g in (1, 0, 1)]
    assert proxy._batch(keys, [[4096], [5120], [6144]], [[1024]] * 3, None) == [
        -1,
        1024,
        512,
    ]
    proxy.recv.codec.run.assert_called_once_with([(6144, 1536)], False, None)


def test_pipeline_does_not_reorder_status_or_reuse_inflight_staging(mod):
    proxy = object.__new__(mod._CompressedStore)
    proxy.layout = layout(mod)
    proxy.layout.blocks = 12
    proxy.recv = NS(base=1024, stream=None, codec=Mock())
    mod.MixHQ.size = 512
    batches = []

    def get(keys, addresses, sizes):
        batches.append(keys)
        return [
            -2 if key.endswith("@4") else sum(row)
            for key, row in zip(keys, sizes, strict=True)
        ]

    proxy.store = NS(batch_get_into_multi_buffers=get)
    keys = [f"m@group:{i % 3 != 0:d}@{i}" for i in range(12)]
    addresses = [[4096 + i * 1024] for i in range(12)]
    result = proxy._batch(keys, addresses, [[1024]] * 12, None)
    assert result == [1024, 512, 512, 1024, -2, 512, 1024, 512, 512, 1024, 512, 512]
    assert len(batches) == 2
    codec = proxy.recv.codec
    assert [[w for _, w in call.args[0]] for call in codec.run.call_args_list] == [
        [1024, 1536, 2560, 3072, 3584],
        [4096, 4608],
    ]
    codec.bad.zero_.assert_called_once()
    codec.check.assert_called_once()
