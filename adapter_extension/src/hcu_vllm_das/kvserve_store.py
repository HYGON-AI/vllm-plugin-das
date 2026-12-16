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

    def pages(self, key, addresses, sizes):
        # PoolKey ends in @group:<n>@<hash>. Pointers alone cannot identify QSA.
        group = int(key.rsplit("@group:", 1)[1].split("@")[0])
        if group != self.group:
            return []
        if len(addresses) != 1 or sizes != [self.stride]:
            raise ValueError("Expected one complete QSA slab")
        block, offset = divmod(addresses[0] - self.base, self.stride)
        if offset or not 0 <= block < self.blocks:
            raise ValueError("Misaligned or out-of-range KVServe block")
        return [layer[block] for layer in self.layers]


class _CompressedStore:
    """Only substitute buffers for the QSA group; Mamba can alias the same storage."""

    def __init__(self, worker, caches):
        self.store = worker.store
        self.lock = threading.Lock()
        self.layout = _Layout(worker, caches)
        self.device = self.layout.device
        if (
            torch.cuda.get_device_properties(self.device).gcnArchName.split(":")[0]
            != "gfx936"
        ):
            raise ValueError("KVServe native binaries require gfx936")
        self.stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(self.stream):
            self.codec = MixHQ(1120, self.device)
            self.buffers = torch.empty(
                (8 * len(self.layout.layers), self.codec.size),
                device=self.device,
                dtype=torch.uint8,
            )
        if (
            self.store.register_buffer(self.buffers.data_ptr(), self.buffers.nbytes)
            != 0
        ):
            raise RuntimeError("Cannot register KVServe staging buffers")

    def __getattr__(self, name):
        return getattr(self.store, name)

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, config):
        return self._transfer(keys, addrs, sizes, config)

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        return self._transfer(keys, addrs, sizes, None)

    def _transfer(self, keys, addrs, sizes, config):
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError("KVServe batch lengths differ")
        with (
            self.lock,
            torch.inference_mode(),
            torch.cuda.device(self.device),
            torch.cuda.stream(self.stream),
        ):
            ids = getattr(config, "group_ids", None)
            results = []
            try:
                for start in range(0, len(keys), 8):
                    part = slice(start, start + 8)
                    if ids:
                        config.group_ids = ids[part]
                    results.extend(
                        self._batch(keys[part], addrs[part], sizes[part], config)
                    )
            finally:
                if ids:
                    config.group_ids = ids
                self.stream.synchronize()
            return results

    def _batch(self, keys, addrs, sizes, config):
        addresses = [list(row) for row in addrs]
        lengths = [list(row) for row in sizes]
        pages = []
        for i, key in enumerate(keys):
            block = self.layout.pages(key, addrs[i], sizes[i])
            if block:
                # Retain the original index buffer; encode only the dense suffix.
                wires = self.buffers[len(pages) : len(pages) + len(block)]
                addresses[i].append(wires.data_ptr())
                lengths[i] = [self.layout.prefix, wires.nbytes]
                pages.extend(
                    (i, page, wire) for page, wire in zip(block, wires, strict=True)
                )
        if config is not None:
            for _, page, wire in pages:
                self.codec.encode(page, wire, self.stream)
            self.stream.synchronize()
            status = self.store.batch_put_from_multi_buffers(
                keys, addresses, lengths, config
            )
        else:
            status = self.store.batch_get_into_multi_buffers(keys, addresses, lengths)
            if len(status) != len(keys):
                raise ValueError("Incomplete Mooncake result vector")
            for i, received in enumerate(status):
                if received >= 0 and received != sum(lengths[i]):
                    status[i] = -1
            valid = [(page, wire) for i, page, wire in pages if status[i] >= 0]
            if valid:
                self.codec.validate([w for _, w in valid])
                for page, wire in valid:
                    self.codec.decode(wire, page, self.stream)
                # The next synchronous RDMA get can overwrite staging on a
                # different stream. Finish all readers before reusing it.
                self.stream.synchronize()
        if pages:
            logger.info(
                "KVServe %s pages=%d raw=%d wire=%d failed=%d",
                "put" if config is not None else "get",
                len(pages),
                sum(map(sum, sizes)),
                sum(map(sum, lengths)),
                sum(s < 0 for s in status),
            )
        return status
