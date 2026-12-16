# SPDX-License-Identifier: Apache-2.0
"""Portable Store boundary tests; no optional runtime or device required."""

import importlib.util
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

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
    result.layers = [[0, 1, 2, 3]]
    result.prefix = 12
    return result


def test_group_owns_the_page_not_the_address(mod):
    slab = layout(mod)
    assert slab.pages("m@group:0@hash", [5120], [1024]) == []
    assert slab.pages("m@group:1@hash", [5120], [1024]) == [1]


@pytest.mark.parametrize(
    "addresses,sizes",
    [([5121], [1024]), ([5120], [512]), ([8192], [1024]), ([4096, 4096], [1024, 1024])],
)
def test_reject_incomplete_pages(mod, addresses, sizes):
    with pytest.raises(ValueError):
        layout(mod).pages("m@group:1@hash", addresses, sizes)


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

    class Wires(list):
        nbytes = 500

        def data_ptr(self):
            return 1234

        def __getitem__(self, part):
            return Wires(super().__getitem__(part))

    proxy.layout = layout(mod)
    proxy.buffers = Wires([None])
    proxy.codec = NS(size=500)

    def get(keys, addresses, sizes):
        assert addresses == [[5120, 1234]] and sizes == [[12, 500]]
        return [received]

    proxy.store = NS(batch_get_into_multi_buffers=get)
    assert proxy._batch(["m@group:1@hash"], [[5120]], [[1024]], None) == [-1]
