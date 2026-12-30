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
        model_config=NS(hf_config=NS(model_type="unlisted_dense_model")),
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
    proxy.layout.wire_size = 512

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
    proxy.layout.wire_size = 512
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
    proxy.layout.wire_size = 512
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


class Full:
    tokens_per_state = 1
    head_size = head_size_v = 128
    num_heads = num_kv_heads = 2
    state_content_size_bytes = 256
    block_size = 4
    page_size_bytes = unpadded_page_size_bytes = 2048
    dtype = "e5m2"


def dense(mod, *, spec=None, stride=(2048, 1024, 256, 1), second=16384, wrapped=False):
    mod.torch.uint8 = "byte"
    mod.torch.float8_e5m2 = "e5m2"
    layer = spec or Full()
    group = NS(
        layer_names=["a", "b"],
        kv_cache_spec=NS(kv_cache_specs={"a": layer, "b": layer}) if wrapped else layer,
    )
    worker = NS(cache_config=NS(num_gpu_blocks=4), _kv_cache_groups=[group])

    def cache(base):
        return NS(
            shape=(4, 2, 4, 256),
            stride=lambda: stride,
            data_ptr=lambda: base,
            device=NS(type="cuda"),
            dtype="byte",
        )

    with patch.dict(
        "sys.modules", {"vllm.v1.kv_cache_interface": NS(FullAttentionSpec=Full)}
    ):
        return mod._DenseLayout(worker, {"b": cache(second), "a": cache(4096)})


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("stride", [(2048, 1024, 256, 1), (2048, 256, 512, 1)])
def test_dense_store_uses_registration_order_and_all_layers(mod, wrapped, stride):
    proxy = object.__new__(mod._CompressedStore)
    proxy.layout = dense(mod, wrapped=wrapped, stride=stride)
    proxy.send = NS(base=65536, stream=Mock(), codec=Mock())
    proxy.store = Mock()
    proxy.store.batch_put_from_multi_buffers.return_value = [0]
    keys = ["other-model@group:0@hash"]
    config = object()
    assert proxy._batch(keys, [[18432, 6144]], [[2048, 2048]], config) == [0]
    proxy.send.codec.run.assert_called_once_with(
        [((18432, 6144), 65536)], True, proxy.send.stream
    )
    proxy.store.batch_put_from_multi_buffers.assert_called_once_with(
        keys, [[65536]], [[2208]], config
    )


@pytest.mark.parametrize(
    "addresses,sizes",
    [
        ([16384], [2048]),
        ([4096, 16384], [2048, 2048]),
        ([16384, 6144], [2048, 2048]),
        ([24576, 12288], [2048, 2048]),
        ([16384, 4096], [2048, 2000]),
        ([16385, 4097], [2048, 2048]),
    ],
)
def test_dense_rejects_incomplete_or_mixed_regions(mod, addresses, sizes):
    with pytest.raises(ValueError):
        dense(mod).slab_address("m@group:0@hash", addresses, sizes)


def test_dense_rejects_padding_aliases_and_non_full_specs(mod):
    class MLA(Full):
        pass

    with pytest.raises(ValueError, match="spec"):
        dense(mod, spec=MLA())
    with pytest.raises(ValueError, match="Overlapping"):
        dense(mod, second=6144)
    with pytest.raises(ValueError, match="layout"):
        dense(mod, stride=(4096, 1024, 256, 1))
    with pytest.raises(ValueError, match="complete"):
        dense(mod).slab_address("m@group:1@hash", [16384, 4096], [2048, 2048])


def test_dense_load_alternates_banks_and_fences_before_overwrite(mod):
    proxy = object.__new__(mod._CompressedStore)
    proxy.layout = dense(mod)
    events = [Mock(), Mock()]
    stream = Mock()
    codec = Mock()
    proxy.recv = NS(base=65536, stream=stream, codec=codec, ready=events)
    keys = [f"m@group:0@{i}" for i in range(19)]
    addrs = [[16384, 4096]] * len(keys)
    wire = proxy.layout.wire_size
    batches = []

    def get(batch, addresses, sizes):
        i = len(batches)
        assert events[0].synchronize.call_count == int(i == 2)
        assert events[0].record.call_count == int(i > 0)
        events[1].synchronize.assert_not_called()
        assert sizes == [[wire]] * len(batch)
        assert addresses == [
            [65536 + (8 * (i % 2) + j) * wire] for j in range(len(batch))
        ]
        batches.append(batch)
        return [wire] * len(batch) if i != 2 else [-3, wire - 1, wire]

    proxy.store = NS(batch_get_into_multi_buffers=get)
    result = proxy._load_dense(keys, addrs, [[2048, 2048]] * len(keys))
    assert result == [wire] * 16 + [-3, -1, wire]
    assert batches == [keys[:8], keys[8:16], keys[16:]]
    codec.run.assert_called_with([((16384, 4096), 65536 + 2 * wire)], False, stream)
    assert events[0].record.call_count == 2
    events[1].record.assert_called_once_with(stream)
    codec.bad.zero_.assert_called_once()
    codec.check.assert_called_once()


def test_dense_load_rejects_short_vector_and_invalid_header(mod):
    proxy = object.__new__(mod._CompressedStore)
    proxy.layout = dense(mod)
    proxy.recv = NS(base=65536, stream=Mock(), codec=Mock(), ready=[Mock(), Mock()])
    proxy.store = Mock()
    get = proxy.store.batch_get_into_multi_buffers
    keys = ["m@group:0@hash"] * 17
    args = keys, [[16384, 4096]] * 17, [[2048, 2048]] * 17
    get.return_value = [proxy.layout.wire_size]
    with pytest.raises(ValueError, match="Incomplete"):
        proxy._load_dense(*args)
    proxy.recv.codec.run.assert_not_called()
    get.side_effect = lambda batch, *_: [proxy.layout.wire_size] * len(batch)
    proxy.recv.codec.check.side_effect = ValueError("Invalid header")
    with pytest.raises(ValueError, match="Invalid header"):
        proxy._load_dense(*args)


@pytest.mark.parametrize("encode", [False, True])
def test_native_dense_pointers_preserve_page_gaps_and_layer_order(mod, encode):
    codec = object.__new__(mod.MixHQ)
    codec.groups = 16
    codec.bad = NS(data_ptr=lambda: 17)
    stride = 16 + 16 * 68
    first = 1 << 42
    last = first + 6 * stride

    def launch(pages, wires, count, direction, bad, stream, groups):
        assert list(pages) == [first + 9, first + 1, first + 4, first + 3]
        assert list(wires) == [first, first + stride, last, last + stride]
        assert (count, direction, bad, stream, groups) == (4, encode, 17, 42, 16)
        return 0

    codec.launch = launch
    codec.run(
        [((first + 9, first + 1), first), ((first + 4, first + 3), last)],
        encode,
        NS(cuda_stream=42),
    )


def test_prefix_format_isolated_and_validated(mod):
    def build(blocks):
        extra = {"cache_prefix": "tenant", "kvserve_fp8_prefix_blocks": blocks}
        cfg = NS(
            cache_config=NS(cache_dtype="fp8_e5m2"),
            parallel_config=NS(world_size=1),
            kv_transfer_config=NS(kv_connector_extra_config=extra),
        )
        obj = mod.KVServeStoreConnector(cfg, None, NS(hisparse_host_num_blocks=None))
        assert extra["kvserve_fp8_prefix_blocks"] == blocks
        return obj.config.kv_transfer_config.kv_connector_extra_config["cache_prefix"]

    assert build(0) == "kvserve-e5m2-mixhq4-v2:tenant"
    assert len({build(0), build(1), build(4)}) == 3
    for invalid in (True, -1, 1.5, "4"):
        with pytest.raises(ValueError, match="nonnegative"):
            build(invalid)


def test_fp8_prefix_uses_logical_positions_across_dedup_and_rotation(mod):
    class Local:
        def __init__(self, *args):
            pass

        def prepare_values(self, chunks, block_ids, shard_ids):
            return (
                [[16384, 4096]] * len(chunks),
                [[2048, 2048]] * len(chunks),
                block_ids,
            )

    db = NS(store_layout=Local(), metadata=None, block_size=4, hash_block_size=4)
    name = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data"
    with patch.dict("sys.modules", {name: NS(RankLocalStoreLayout=Local)}):
        mod._install_positioned_layout(db)
    addrs, sizes, _ = db.store_layout.prepare_values(
        [(0, 4), (8, 12), (12, 16)], [0, 1, 2, 3], [0] * 3
    )
    proxy = object.__new__(mod._CompressedStore)
    proxy.prefix_tokens = 8
    proxy.layout = dense(mod)
    proxy.store = Mock()
    proxy._compressed = Mock(return_value=[2208, -2])
    keys = [f"m@group:0@{i}" for i in (0, 2, 3)]
    # Missing first blocks must not turn the first *remaining* page into FP8.
    assert proxy._transfer(keys[1:], addrs[1:], sizes[1:], None) == [2208, -2]
    proxy.store.batch_get_into_multi_buffers.assert_not_called()
    proxy.store.batch_get_into_multi_buffers.return_value = [4095]
    assert proxy._transfer(keys, addrs, sizes, None) == [-1, 2208, -2]
    proxy.store.batch_get_into_multi_buffers.return_value = [4096]
    assert proxy._transfer(keys[::-1], addrs[::-1], sizes[::-1], None) == [
        2208,
        -2,
        4096,
    ]
    with pytest.raises(ValueError, match="logical position"):
        proxy._transfer(keys, addrs, list(map(list, sizes)), None)


def test_fp8_prefix_restores_group_ids_after_store_error(mod):
    proxy = object.__new__(mod._CompressedStore)
    proxy.prefix_tokens = 4
    proxy.layout = dense(mod)
    proxy.store = Mock()
    cfg = NS(group_ids=[11, 12])
    keys = ["m@group:0@1", "m@group:0@2"]
    sizes = [mod._PageSizes([2048, 2048], i) for i in (0, 4)]

    def save(batch, addrs, lens, config):
        assert batch == keys[:1] and config.group_ids == [11]
        return [0]

    def compress(batch, addrs, lens, config):
        assert batch == keys[1:] and config.group_ids == [12]
        raise RuntimeError("store unavailable")

    proxy.store.batch_put_from_multi_buffers.side_effect = save
    proxy._compressed = compress
    with pytest.raises(RuntimeError, match="store unavailable"):
        proxy._transfer(keys, [[16384, 4096]] * 2, sizes, cfg)
    assert cfg.group_ids == [11, 12]


@pytest.mark.parametrize("tokens", [1120, 2176])
def test_qsa_slab_and_wire_format(mod, tokens):
    mod.torch.uint8 = "byte"
    prefix = 11 * (tokens // 4) * 128 * 2
    layer_size = tokens * 2 * 512
    stride = prefix + (16 if tokens == 2176 else 11) * layer_size
    inner = (512, 1024, 1) if tokens == 1120 else (tokens * 512, 512, 1)
    store = NS(data_ptr=lambda: 4096, nbytes=lambda: 4 * stride)

    def view(i):
        off = prefix + i * layer_size
        return NS(
            shape=(4, 2, tokens, 512),
            dtype="byte",
            device=NS(type="cuda"),
            stride=lambda: (stride, *inner),
            untyped_storage=lambda: store,
            storage_offset=lambda: off,
            data_ptr=lambda: 4096 + off,
        )

    caches = {str(i): view(i) for i in reversed(range(16 if tokens == 2176 else 11))}
    group = NS(
        layer_names=list(caches),
        kv_cache_spec=NS(kv_cache_specs={k: Full() for k in caches}),
    )
    worker = NS(cache_config=NS(num_gpu_blocks=4), _kv_cache_groups=[group])
    with patch.dict(
        "sys.modules", {"vllm.v1.kv_cache_interface": NS(FullAttentionSpec=Full)}
    ):
        obj = mod._Layout(worker, caches)
        assert obj.dmtp3 == (tokens == 2176)
        assert obj.stride == stride
        assert obj.wire_size == prefix + (16 if tokens == 2176 else 11) * (
            tokens * 520 + ((tokens + 511) // 512) * 16
        )
        assert (
            obj.slab_address("m@group:0@h", [4096 + stride], [stride]) == 4096 + stride
        )
        caches["2"].storage_offset = lambda: prefix
        with pytest.raises(ValueError):
            mod._Layout(worker, caches)
        caches["2"] = view(2)
        caches["2"].stride = lambda: (stride, 512, 512, 1)
        with pytest.raises(ValueError):
            mod._Layout(worker, caches)
