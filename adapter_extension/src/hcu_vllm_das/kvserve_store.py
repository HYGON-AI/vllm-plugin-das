# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 KVServe compression at the v0.33 Mooncake Store boundary."""

import copy
import logging
import threading

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector import (
    MooncakeStoreConnector,
)

from ._kvserve_mixhq import MixHQ

logger = logging.getLogger("vllm.kvserve_store")


class KVServeStoreConnector(MooncakeStoreConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        if (
            vllm_config.cache_config.cache_dtype != "fp8_e5m2"
            or vllm_config.model_config.hf_config.model_type
            not in ("qwen4_moe", "qwen4_exp")
            or vllm_config.parallel_config.world_size != 1
            or kv_cache_config.hisparse_host_num_blocks is not None
        ):
            raise ValueError("KVServe requires Qwen4 E5M2 with one GPU and device KV")
        # Core uses cache_prefix for lookup, replica checks and group lifetimes.
        # Clone both levels: other MultiConnector children must not inherit it.
        config = copy.copy(vllm_config)
        transfer = copy.copy(config.kv_transfer_config)
        extra = dict(transfer.kv_connector_extra_config)
        extra["cache_prefix"] = "kvserve-q4-e5m2-mixhq4-v1:" + str(
            extra.get("cache_prefix", "")
        )
        transfer.kv_connector_extra_config = extra
        config.kv_transfer_config = transfer
        super().__init__(config, role, kv_cache_config)

    def register_kv_caches(self, kv_caches):
        worker = self.connector_worker
        if not self._capacity_only:
            worker.store = _CompressedStore(worker, kv_caches)
        super().register_kv_caches(kv_caches)


class _Layout:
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
        if len(groups) != 1 or len(groups[0][1]) != 11:
            raise ValueError(
                "Expected one Qwen4 QSA group with 10 target layers and MTP"
            )
        self.group, layers = groups[0]
        self.layers = sorted(layers, key=lambda t: t.data_ptr())
        self.device = self.layers[0].device
        self.base = self.layers[0].untyped_storage().data_ptr()
        for i, cache in enumerate(self.layers):
            if (
                cache.shape != (self.blocks, 2, 1120, 512)
                or cache.stride() != (self.stride, 512, 1024, 1)
                or cache.dtype != torch.uint8
                or cache.device.type != "cuda"
                or cache.device != self.device
                or cache.untyped_storage().data_ptr() != self.base
                or cache.untyped_storage().nbytes() != self.blocks * self.stride
                or cache.storage_offset() != self.prefix + i * self.layer_size
            ):
                raise ValueError(
                    f"Invalid Qwen4 BLNHC layer {i}: {cache.shape}, {cache.stride()}"
                )

    def is_qsa(self, key):
        return int(key.rsplit("@group:", 1)[1].split("@")[0]) == self.group

    def batches(self, keys):
        start = used = 0
        for i, key in enumerate(keys):
            if self.is_qsa(key):
                if used == MixHQ.capacity:
                    yield slice(start, i)
                    start, used = i, 0
                used += 1
        if start < len(keys):
            yield slice(start, len(keys))

    def slab_address(self, key, addresses, sizes):
        if not self.is_qsa(key):
            return None
        if len(addresses) != 1 or sizes != [self.stride]:
            raise ValueError("Expected one complete QSA slab")
        block, offset = divmod(addresses[0] - self.base, self.stride)
        if offset or not 0 <= block < self.blocks:
            raise ValueError("Misaligned or out-of-range KVServe block")
        return addresses[0]


class _CompressedStore:
    """Only substitute buffers for the QSA group; Mamba can alias the same storage."""

    def __init__(self, worker, caches):
        self.store = worker.store
        self.layout = _Layout(worker, caches)
        self.device = self.layout.device
        if (
            torch.cuda.get_device_properties(self.device).gcnArchName.split(":")[0]
            != "gfx936"
        ):
            raise ValueError("KVServe native binaries require gfx936")
        # A cold put should never hold the decoder's staging lock.
        self.send = _Channel(self.device, self.store)
        self.recv = _Channel(self.device, self.store)

    def __getattr__(self, name):
        return getattr(self.store, name)

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, config):
        return self._transfer(keys, addrs, sizes, config)

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        return self._transfer(keys, addrs, sizes, None)

    def _transfer(self, keys, addrs, sizes, config):
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError("KVServe batch lengths differ")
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

    def _batch(self, keys, addrs, sizes, config):
        channel = self.recv if config is None else self.send
        addresses = [list(row) for row in addrs]
        lengths = [list(row) for row in sizes]
        pages = {}
        for i, key in enumerate(keys):
            page = self.layout.slab_address(key, addrs[i], sizes[i])
            if page is not None:
                wire = channel.base + len(pages) * MixHQ.size
                addresses[i] = [wire]
                lengths[i] = [MixHQ.size]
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
    def __init__(self, device, store):
        self.lock = threading.Lock()
        self.stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(self.stream):
            self.codec = MixHQ(device)
            self.buffers = torch.empty(
                (MixHQ.capacity, MixHQ.size), device=device, dtype=torch.uint8
            )
            # Materialize staging before exposing the allocation to RDMA.
            self.buffers.zero_()
            self.codec.bad.zero_()
        self.stream.synchronize()
        self.base = self.buffers.data_ptr()
        if store.register_buffer(self.base, self.buffers.nbytes) != 0:
            raise RuntimeError("Cannot register KVServe staging buffers")
