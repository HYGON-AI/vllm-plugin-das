# SPDX-License-Identifier: Apache-2.0
"""Opt-in KVServe compression at the v0.33 Mooncake Store boundary."""

import copy
import itertools
import logging
import threading

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector import (
    MooncakeStoreConnector,
)

from ._kvserve_mixhq import MixHQ

logger = logging.getLogger("vllm.kvserve_store")


class _PageSizes(list):
    """Retain the logical position across Core's dedup, rotation and slicing."""

    def __init__(self, sizes, start):
        super().__init__(sizes)
        self.start = start


def _install_positioned_layout(db):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
        RankLocalStoreLayout,
    )

    class PositionedLayout(RankLocalStoreLayout):
        def prepare_values(self, chunks, block_ids, shard_ids):
            addresses, sizes, blocks = super().prepare_values(
                chunks, block_ids, shard_ids
            )
            return (
                addresses,
                [
                    _PageSizes(row, start)
                    for row, (start, _) in zip(sizes, chunks, strict=True)
                ],
                blocks,
            )

    if type(db.store_layout) is not RankLocalStoreLayout:
        raise ValueError("FP8 prefix requires the rank-local Mooncake layout")
    db.store_layout = PositionedLayout(db.metadata, db.block_size, db.hash_block_size)


class KVServeStoreConnector(MooncakeStoreConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        if (
            vllm_config.cache_config.cache_dtype != "fp8_e5m2"
            or vllm_config.parallel_config.world_size != 1
            or kv_cache_config.hisparse_host_num_blocks is not None
        ):
            raise ValueError("KVServe requires E5M2 with one GPU and device KV")
        # Core uses cache_prefix for lookup, replica checks and group lifetimes.
        # Clone both levels: other MultiConnector children must not inherit it.
        config = copy.copy(vllm_config)
        transfer = copy.copy(config.kv_transfer_config)
        extra = dict(transfer.kv_connector_extra_config)
        blocks = extra.pop("kvserve_fp8_prefix_blocks", 0)
        if type(blocks) is not int or blocks < 0:
            raise ValueError("kvserve_fp8_prefix_blocks must be a nonnegative integer")
        self._fp8_prefix_blocks = blocks
        namespace = "kvserve-e5m2-mixhq4-v2:"
        if blocks:
            namespace = f"kvserve-e5m2-mixhq4-v3-fp8-{blocks}:"
        if (
            getattr(getattr(config, "speculative_config", None), "method", None)
            == "dflash"
        ):
            namespace += "dflash-blhnc-v1:"
        extra["cache_prefix"] = namespace + str(extra.get("cache_prefix", ""))
        transfer.kv_connector_extra_config = extra
        config.kv_transfer_config = transfer
        super().__init__(config, role, kv_cache_config)

    def register_kv_caches(self, kv_caches):
        worker = self.connector_worker
        if not self._capacity_only:
            worker.store = _CompressedStore(worker, kv_caches, self._fp8_prefix_blocks)
        super().register_kv_caches(kv_caches)


class _Layout:
    dmtp3 = False
    region_size = 0

    wire_size = MixHQ.size

    # BLNHC: 11 BF16 indexer segments followed by 10 target + 1 draft QSA
    # layers. Other groups reuse the slab with unrelated byte interpretations.
    prefix = 11 * 280 * 128 * 2
    layer_size = 1120 * 2 * 512
    stride = prefix + 11 * layer_size

    def __init__(self, worker, caches):
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        self.blocks = worker.cache_config.num_gpu_blocks
        groups = []
        for i, group in enumerate(worker._kv_cache_groups):
            specs = getattr(group.kv_cache_spec, "kv_cache_specs", {})
            layers = [
                caches[name]
                for name in group.layer_names
                if type(specs.get(name)) is FullAttentionSpec
            ]
            if layers:
                groups.append((i, layers))
        if len(groups) != 1:
            raise ValueError("Expected one Qwen4 QSA group")
        self.group, layers = groups[0]
        self.layers = sorted(layers, key=lambda t: t.data_ptr())
        self.device = self.layers[0].device
        self.base = self.layers[0].untyped_storage().data_ptr()
        self.dmtp3 = len(self.layers) == 16
        if len(self.layers) not in (11, 16):
            raise ValueError("Expected 11 QSA layers and optionally 5 DMTP3 layers")
        tokens = 2176 if self.dmtp3 else 1120
        if self.dmtp3:
            self.prefix = 11 * (tokens // 4) * 128 * 2
            self.layer_size = tokens * 1024
            self.stride = self.prefix + 16 * self.layer_size
            self.wire_size = self.prefix + 16 * (tokens * 520 + 5 * 16)
        inner = (tokens * 512, 512, 1) if self.dmtp3 else (512, 1024, 1)
        for i, cache in enumerate(self.layers):
            if (
                cache.shape != (self.blocks, 2, tokens, 512)
                or cache.stride() != (self.stride, *inner)
                or cache.dtype != torch.uint8
                or cache.device.type != "cuda"
                or cache.device != self.device
                or cache.untyped_storage().data_ptr() != self.base
                or cache.untyped_storage().nbytes() != self.blocks * self.stride
                or cache.storage_offset() != self.prefix + i * self.layer_size
            ):
                raise ValueError(
                    f"Invalid Qwen4 QSA layer {i}: {cache.shape}, {cache.stride()}"
                )

    def matches(self, key):
        return int(key.rsplit("@group:", 1)[1].split("@")[0]) == self.group

    def batches(self, keys):
        start = used = 0
        for i, key in enumerate(keys):
            if self.matches(key):
                if used == MixHQ.capacity:
                    yield slice(start, i)
                    start, used = i, 0
                used += 1
        if start < len(keys):
            yield slice(start, len(keys))

    def slab_address(self, key, addresses, sizes):
        if not self.matches(key):
            return None
        if len(addresses) != 1 or sizes != [self.stride]:
            raise ValueError("Expected one complete QSA slab")
        block, offset = divmod(addresses[0] - self.base, self.stride)
        if offset or not 0 <= block < self.blocks:
            raise ValueError("Misaligned or out-of-range KVServe block")
        return addresses[0]


class _DenseLayout(_Layout):
    """One homogeneous full-attention group, in Core registration order."""

    group = 0

    def __init__(self, worker, caches):
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        (group,) = worker._kv_cache_groups
        names = set(group.layer_names)
        spec = group.kv_cache_spec
        specs = getattr(spec, "kv_cache_specs", None)
        if not names or not names.issubset(caches):
            raise ValueError("Missing KVServe dense layers")
        self.blocks = worker.cache_config.num_gpu_blocks
        self.device = caches[group.layer_names[0]].device
        bases = []
        for name, cache in caches.items():
            if name not in names:
                continue
            layer = spec if specs is None else specs.get(name)
            if type(layer) is not FullAttentionSpec or (
                layer.tokens_per_state != 1
                or layer.head_size % 128
                or layer.head_size_v % 128
                or layer.num_heads != layer.num_kv_heads
                or layer.state_content_size_bytes != layer.head_size + layer.head_size_v
                or layer.page_size_bytes != layer.unpadded_page_size_bytes
                or layer.dtype not in (torch.uint8, torch.float8_e5m2)
            ):
                raise ValueError(f"Unsupported dense KVServe spec for {name}: {layer}")
            h, n, c = layer.num_heads, layer.block_size, layer.state_content_size_bytes
            size = h * n * c
            if (
                cache.shape != (self.blocks, h, n, c)
                or cache.stride() not in ((size, n * c, c, 1), (size, c, h * c, 1))
                or cache.device != self.device
                or cache.device.type != "cuda"
                or cache.dtype != torch.uint8
                or (bases and size != self.region_size)
            ):
                raise ValueError(
                    f"Unsupported dense KVServe layout {name}: {cache.shape}, {cache.stride()}, {cache.dtype}"
                )
            self.region_size = size
            bases.append(cache.data_ptr())
        self.bases = tuple(bases)
        end = self.region_size * self.blocks
        ordered = sorted(bases)
        if any(b - a < end for a, b in itertools.pairwise(ordered)):
            raise ValueError("Overlapping KVServe layer ranges")
        self.wire_size = len(bases) * (16 + self.region_size // 128 * 68)
        if self.wire_size > 16 * 1024**2:
            raise ValueError("Dense KVServe page exceeds staging budget")
        logger.info(
            "KVServe dense regions=%d bytes/region=%d wire=%d",
            len(bases),
            self.region_size,
            self.wire_size,
        )

    def slab_address(self, key, addresses, sizes):
        if (
            not self.matches(key)
            or len(addresses) != len(self.bases)
            or sizes != [self.region_size] * len(self.bases)
        ):
            raise ValueError("Expected a complete dense KVServe page")
        offset = addresses[0] - self.bases[0]
        block, remainder = divmod(offset, self.region_size)
        if (
            remainder
            or not 0 <= block < self.blocks
            or any(
                addr != base + offset
                for addr, base in zip(addresses, self.bases, strict=True)
            )
        ):
            raise ValueError("Mismatched dense KVServe block or region order")
        return tuple(addresses)


class _CompressedStore:
    """Only substitute buffers for validated attention pages; Mamba can alias the same storage."""

    def __init__(self, worker, caches, fp8_prefix_blocks=0):
        self.store = worker.store
        layout = _DenseLayout if len(worker._kv_cache_groups) == 1 else _Layout
        self.layout = layout(worker, caches)
        self.prefix_tokens = 0
        if fp8_prefix_blocks:
            if not isinstance(self.layout, _DenseLayout):
                raise ValueError("FP8 prefix requires a dense full-attention group")
            (db,) = worker.token_dbs
            _install_positioned_layout(db)
            self.prefix_tokens = fp8_prefix_blocks * db.block_size
        self.device = self.layout.device
        if (
            torch.cuda.get_device_properties(self.device).gcnArchName.split(":")[0]
            != "gfx936"
        ):
            raise ValueError("KVServe native binaries require gfx936")
        # A cold put should never hold the decoder's staging lock.
        self.send = _Channel(self.device, self.store, self.layout)
        self.recv = _Channel(self.device, self.store, self.layout)

    def __getattr__(self, name):
        return getattr(self.store, name)

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, config):
        return self._transfer(keys, addrs, sizes, config)

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        return self._transfer(keys, addrs, sizes, None)

    def _transfer(self, keys, addrs, sizes, config):
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError("KVServe batch lengths differ")
        if self.prefix_tokens:
            return self._mixed_transfer(keys, addrs, sizes, config)
        return self._compressed(keys, addrs, sizes, config)

    def _mixed_transfer(self, keys, addrs, sizes, config):
        # A partial HBM hit or deduplication can remove the beginning of a
        # request. Never infer position from the order in the Store batch.
        if not all(isinstance(row, _PageSizes) for row in sizes):
            raise ValueError("Missing logical position for KVServe FP8 prefix")
        ids = getattr(config, "group_ids", None)
        result = []
        start = 0
        try:
            for raw, rows in itertools.groupby(
                sizes, key=lambda row: row.start < self.prefix_tokens
            ):
                part = slice(start, start + sum(1 for _ in rows))
                if ids:
                    config.group_ids = ids[part]
                batch = keys[part], addrs[part], sizes[part]
                if raw:
                    for key, addresses, lengths in zip(*batch, strict=True):
                        self.layout.slab_address(key, addresses, lengths)
                    if config is None:
                        status = self.store.batch_get_into_multi_buffers(*batch)
                    else:
                        status = self.store.batch_put_from_multi_buffers(*batch, config)
                else:
                    status = self._compressed(*batch, config)
                if len(status) != len(batch[0]):
                    raise ValueError("Incomplete Mooncake result vector")
                if raw and config is None:
                    status = [
                        n if n < 0 or n == sum(row) else -1
                        for n, row in zip(status, batch[2], strict=True)
                    ]
                result.extend(status)
                start = part.stop
        finally:
            if ids:
                config.group_ids = ids
        return result

    def _compressed(self, keys, addrs, sizes, config):
        channel = self.recv if config is None else self.send
        with (
            channel.lock,
            torch.inference_mode(),
            torch.cuda.device(self.device),
            torch.cuda.stream(channel.stream),
        ):
            ids = getattr(config, "group_ids", None)
            results = []
            try:
                if (
                    config is None
                    and isinstance(self.layout, _DenseLayout)
                    and len(keys) > MixHQ.capacity
                ):
                    return self._load_dense(keys, addrs, sizes)
                for part in self.layout.batches(keys):
                    if ids:
                        config.group_ids = ids[part]
                    results.extend(
                        self._batch(keys[part], addrs[part], sizes[part], config)
                    )
            finally:
                if ids:
                    config.group_ids = ids
                channel.stream.synchronize()
            return results

    def _load_dense(self, keys, addrs, sizes):
        # The two banks share the existing staging budget. Only fence the
        # bank about to be overwritten, and check all headers once at the end.
        channel = self.recv
        width = MixHQ.capacity // 2
        wire = self.layout.wire_size
        results = []
        channel.codec.bad.zero_()
        for start in range(0, len(keys), width):
            batch = keys[start : start + width]
            bank = start // width % 2
            base = channel.base + bank * width * wire
            pages = [
                (
                    self.layout.slab_address(key, addrs[start + j], sizes[start + j]),
                    base + j * wire,
                )
                for j, key in enumerate(batch)
            ]
            event = channel.ready[bank]
            if start >= MixHQ.capacity:
                event.synchronize()
            received = self.store.batch_get_into_multi_buffers(
                batch, [[addr] for _, addr in pages], [[wire] for _ in batch]
            )
            if len(received) != len(batch):
                raise ValueError("Incomplete Mooncake result vector")
            valid = []
            for size, page in zip(received, pages, strict=True):
                if size == wire:
                    valid.append(page)
                results.append(size if size == wire or size < 0 else -1)
            channel.codec.run(valid, False, channel.stream)
            event.record(channel.stream)
        channel.codec.check()
        logger.info(
            "KVServe get slabs=%d raw=%d wire=%d failed=%d",
            len(keys),
            len(keys) * self.layout.region_size * len(self.layout.bases),
            len(keys) * wire,
            sum(s < 0 for s in results),
        )
        return results

    def _batch(self, keys, addrs, sizes, config):
        channel = self.recv if config is None else self.send
        addresses = [list(row) for row in addrs]
        lengths = [list(row) for row in sizes]
        pages = {}
        for i, key in enumerate(keys):
            page = self.layout.slab_address(key, addrs[i], sizes[i])
            if page is not None:
                wire = channel.base + len(pages) * self.layout.wire_size
                addresses[i] = [wire]
                lengths[i] = [self.layout.wire_size]
                pages[i] = (page, wire)
        if config is not None:
            channel.codec.run(list(pages.values()), True, channel.stream)
            channel.stream.synchronize()
            status = self.store.batch_put_from_multi_buffers(
                keys, addresses, lengths, config
            )
        else:
            status = self._load(keys, addresses, lengths, pages)
        if pages:
            logger.info(
                "KVServe %s slabs=%d raw=%d wire=%d failed=%d",
                "put" if config is not None else "get",
                len(pages),
                sum(map(sum, sizes)),
                sum(map(sum, lengths)),
                sum(s < 0 for s in status),
            )
        return status

    def _load(self, keys, addresses, lengths, pages):
        # While the device decodes the first slabs, RDMA fetches the tail
        # and the raw state groups. Each slab has its own staging range.
        channel = self.recv
        order = list(range(len(keys)))
        if len(pages) >= 8:
            head = list(pages)[: (len(pages) * 3 + 3) // 4]
            groups = [head, [i for i in order if i not in head]]
        else:
            groups = [order]
        status = [-1] * len(keys)
        if pages:
            channel.codec.bad.zero_()
        for indices in groups:
            received = self.store.batch_get_into_multi_buffers(
                [keys[i] for i in indices],
                [addresses[i] for i in indices],
                [lengths[i] for i in indices],
            )
            if len(received) != len(indices):
                raise ValueError("Incomplete Mooncake result vector")
            valid = []
            for i, size in zip(indices, received, strict=True):
                if size == sum(lengths[i]):
                    status[i] = size
                    if i in pages:
                        valid.append(pages[i])
                elif size < 0:
                    status[i] = size
            channel.codec.run(valid, False, channel.stream)
        if pages:
            # Also fences all readers before staging can be reused.
            channel.codec.check()
        return status


class _Channel:
    def __init__(self, device, store, layout):
        self.lock = threading.Lock()
        self.ready = (torch.cuda.Event(), torch.cuda.Event())
        self.stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(self.stream):
            self.codec = MixHQ(device, layout.region_size, dmtp3=layout.dmtp3)
            self.buffers = torch.empty(
                (MixHQ.capacity, layout.wire_size), device=device, dtype=torch.uint8
            )
            # Materialize staging before exposing the allocation to RDMA.
            self.buffers.zero_()
            self.codec.bad.zero_()
        self.stream.synchronize()
        self.base = self.buffers.data_ptr()
        if store.register_buffer(self.base, self.buffers.nbytes) != 0:
            raise RuntimeError("Cannot register KVServe staging buffers")
