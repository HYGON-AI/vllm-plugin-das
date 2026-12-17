# SPDX-License-Identifier: Apache-2.0
"""V41 private Engram tables sharded TP-major across PCP, via owned classes.

Native hashing, vocabulary validation, bucket loader, lookup and residual gate
are retained. PCP hash/head collectives stay on the eager default stream.
"""
from __future__ import annotations

import hashlib
import inspect
from types import FunctionType
import weakref
import torch
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.distributed import (get_pcp_group, get_tensor_model_parallel_rank,
                              tensor_model_parallel_all_gather)
from vllm.models.deepseek_v41.common import engram as native
from vllm.logger import init_logger
from .engram_host import allocate_mapped, allocate_table, check_table_storage
from .dsa_prefill_pages import active_prefill_pages

logger = init_logger(__name__)


def validate_engram_config(cfg):
    settings = cfg.engram_config
    if settings is None:
        raise ValueError('HCU PCP Engram requires an explicit resolved Engram config')
    if (not settings.cpu_offload or settings.dp_shared_memory
            or settings.embedding_across_dp or settings.use_thp):
        raise ValueError('HCU PCP Engram requires private CPU offload, no DP sharing/across-DP or THP')
    if cfg.parallel_config.data_parallel_size != 1:
        raise ValueError('HCU PCP Engram requires DP1; DP and PCP shards cannot be mixed')


class HcuV41PcpEmbedding(native.ParallelEngramEmbedding):
    def __init__(self, *args, **kwargs):
        cfg = get_current_vllm_config()
        validate_engram_config(cfg)
        p = cfg.parallel_config.prefill_context_parallel_size
        group = get_pcp_group()
        if p <= 1 or group.world_size != p or not 0 <= group.rank_in_group < p:
            raise RuntimeError('HCU PCP Engram group/config membership mismatch')
        flags = inspect.signature(native.ParallelEngramEmbedding.__init__).bind(self, *args, **kwargs)
        flags.apply_defaults()
        if (not flags.arguments['cpu_offload'] or flags.arguments['dp_shared_memory']
                or flags.arguments['use_thp']):
            raise ValueError('HCU PCP Engram constructor flags do not select private registered storage')
        self._hcu_pcp_size, self._hcu_pcp_rank = p, group.rank_in_group
        super().__init__(*args, **kwargs)
        logger.info('HCU_V41_PCP_ENGRAM: %.2f GiB/rank, heads=%d, shards=%d, shard=%d',
                    self.part_num_embeddings * (self.dim + self.dim // self.block_size) / 1024**3,
                    self.part_n_hash_cols, self.tp_size * p,
                    get_tensor_model_parallel_rank() * p + group.rank_in_group)

    def _get_shard_info(self):
        if self.dp_size != 1:
            raise RuntimeError('HCU PCP Engram does not support Engram-DP shards')
        return (self.tp_size * self._hcu_pcp_size,
                get_tensor_model_parallel_rank() * self._hcu_pcp_size + self._hcu_pcp_rank)

    def _allocate_weights(self):
        if torch.get_default_device().type == 'meta':
            return super()._allocate_weights()
        return allocate_table(self, allocator=allocate_mapped)

    def _storage(self):
        check_table_storage(self)
        # Native op queries hipified HostGetDevicePointer and retains each CPU
        # tensor, rather than assuming host VA == device VA or making a copy.
        return super()._storage()


def _embedding_factory():
    function = native.Engram._create_embedding
    expected = 'ef2909d6afcc990d4a36677768da25e46f8f88bf779830469a143c436f42ae5c'
    actual = hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
    if actual != expected or function.__globals__.get('ParallelEngramEmbedding') is not native.ParallelEngramEmbedding:
        raise RuntimeError(f'HCU PCP Engram embedding construction source changed: {actual}')
    namespace = dict(function.__globals__, ParallelEngramEmbedding=HcuV41PcpEmbedding)
    clone = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    clone.__kwdefaults__, clone.__annotations__ = function.__kwdefaults__, function.__annotations__
    return clone


def _engram_prefetch_streams(_streams={}):
    return _streams


def _engram_prefetch_events(_events=weakref.WeakKeyDictionary()):
    return _events


def _wait_prefetch(layer):
    events = _engram_prefetch_events()
    try:
        entry = events.get(layer)
    except TypeError:
        return
    if entry is None:
        return
    stream, done = entry
    if done is None:
        # Lookup may have enqueued work before failing to record its event.
        stream.synchronize()
    else:
        with torch.cuda.device(stream.device):
            layer._finish_prefetch(done)
    del events[layer]


def _drain_prefetch(stream, packed, _quarantine=[]):
    # HIP-mapped CPU storage is outside the device caching allocator. Keep its
    # owner alive through the last lookup even when embed was never reached.
    try:
        stream.synchronize()
    except BaseException:
        _quarantine.append(packed)
        logger.exception('Engram prefetch drain failed, retaining mapped storage until exit')


def _engram_prefetch_stream(device):
    streams = _engram_prefetch_streams()
    key = (device.type, device.index)
    stream = streams.get(key)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        streams[key] = stream
    return stream


class HcuV41PcpEngram(native.Engram):
    # Exact native argument forwarding through a private class-name substitution,
    # rather than mirroring the embedding constructor's argument list.
    _create_embedding = _embedding_factory()

    def __init__(self, *args, **kwargs):
        bound = inspect.signature(native.Engram.__init__).bind(self, *args, **kwargs)
        if bound.arguments['use_sequence_parallel']:
            raise ValueError('HCU PCP Engram does not support sequence parallelism')
        super().__init__(*args, **kwargs)

    def _init_staging(self, max_tokens, head_dim):
        from .dsv41.profile_worker import profile_token_capacity

        table = self.embed_tokens
        slot = profile_token_capacity(
            get_current_vllm_config(), table._hcu_pcp_size, max_tokens)
        self.staged_rows = torch.empty(slot * table._hcu_pcp_size,
                                       table.part_n_hash_cols, head_dim, dtype=torch.bfloat16)
        # The PCP path manages its own per-layer completion events.
        self._prefetch_stream = self._prefetch_done = None
        self._hcu_prepared = None

    def _group(self):
        group = get_pcp_group()
        table = self.embed_tokens
        if (group.world_size != table._hcu_pcp_size
                or group.rank_in_group != table._hcu_pcp_rank):
            raise RuntimeError('HCU PCP Engram group membership changed after construction')
        return group

    def prepare_embeddings(self, hash_ids):
        self._hcu_prepared = None
        _wait_prefetch(self)
        table, group = self.embed_tokens, self._group()
        if (hash_ids.ndim != 2 or hash_ids.dtype != torch.int32
                or hash_ids.shape[1] != table.n_hash_cols):
            raise ValueError('HCU PCP Engram requires int32 [local tokens, hash heads]')
        count = hash_ids.shape[0]
        # Engram prepares hashes before decoder replay. For every host-planned
        # text prefill, including continuation chunks, Core pads this forward
        # to the common PCP dispatch extent. No per-layer size exchange is needed.
        pages = active_prefill_pages()
        desc = get_forward_context().batch_descriptor if pages is not None else None
        if desc is None:
            counts = group.all_gather(torch.tensor([count], dtype=torch.int64, device=hash_ids.device), dim=0)
            vals = counts.tolist()
            if len(vals) != group.world_size or any(v < 0 for v in vals):
                raise RuntimeError('HCU PCP Engram count collective has incompatible membership')
            slot = max(vals)
        else:
            slot = desc.num_tokens
            if slot < count:
                raise ValueError('HCU PCP Engram rows exceed the common batch descriptor')
        if slot * group.world_size > self.staged_rows.shape[0]:
            raise ValueError('HCU PCP Engram hash rows exceed persistent staging capacity')
        if slot:
            padded = hash_ids
            if count != slot:
                padded = hash_ids.new_full((slot, table.n_hash_cols), native.DEAD_ID)
                padded[:count].copy_(hash_ids)
            gathered = group.all_gather(padded.contiguous(), dim=0)
            if gathered.shape != (slot * group.world_size, table.n_hash_cols):
                raise RuntimeError('HCU PCP Engram hash collective returned an invalid row layout')
            if gathered.is_cuda and self.embed_tokens.cpu_offload:
                self._prefetch_lookup(gathered)
            else:
                super().prepare_embeddings(gathered)
        self._hcu_prepared = (count, slot)

    def _prefetch_lookup(self, gathered):
        events = _engram_prefetch_events()
        try:
            weakref.ref(self)
        except TypeError:
            native.Engram.prepare_embeddings(self, gathered)
            return
        rows = self.staged_rows[: gathered.shape[0]]
        assert rows.shape[0] == gathered.shape[0], 'engram staging buffer too small'
        # In PCP/DP1 Core may inline a large host lookup. Pin the mapped
        # storage on that stream as well as on the background path.
        _, inline_min = native._engram_lookup_thresholds(gathered.device)
        if inline_min is not None and gathered.shape[0] >= inline_min:
            stream = torch.cuda.current_stream(gathered.device)
        else:
            stream = _engram_prefetch_stream(gathered.device)
        packed = self.embed_tokens._packed
        # current_stream() may rewrap the same device stream on every call.
        # Finalizers retain both objects until teardown, even across path switches.
        guards = getattr(self, '_hcu_prefetch_guards', None)
        if guards is None:
            self._hcu_prefetch_guards = guards = set()
        handle = getattr(stream, 'cuda_stream', id(stream))
        guard_key = (gathered.device.type, gathered.device.index, handle, id(packed))
        if guard_key not in guards:
            guard = weakref.finalize(self, _drain_prefetch, stream, packed)
            guard.atexit = False
            guards.add(guard_key)
        # Core owns the stream dependency, lookup policy and event recording.
        # Keep its fields scoped to this call: _ready_rows must not wait twice.
        with torch.cuda.device(gathered.device):
            rows.record_stream(stream)
            done = torch.cuda.Event()
            self._prefetch_stream, self._prefetch_done = stream, done
            try:
                super().prepare_embeddings(gathered)
            except BaseException:
                events[self] = (stream, None)
                _wait_prefetch(self)
                raise
            finally:
                self._prefetch_stream = self._prefetch_done = None
            events[self] = (stream, done)

    def embed(self, hash_ids):
        state, self._hcu_prepared = self._hcu_prepared, None
        _wait_prefetch(self)
        if state is None:
            raise RuntimeError('HCU PCP Engram embed requires successful prepare for this step')
        count, slot = state
        if hash_ids.ndim != 2 or tuple(hash_ids.shape) != (count, self.embed_tokens.n_hash_cols):
            raise ValueError('HCU PCP Engram local row/head extent changed after prepare')
        table, group = self.embed_tokens, self._group()
        if not slot:
            return self.staged_rows.new_empty((0, table.n_hash_cols, table.dim))
        staged = self._ready_rows(slot * group.world_size).contiguous()
        if staged.shape != (slot * group.world_size, table.part_n_hash_cols, table.dim):
            raise RuntimeError('HCU PCP Engram staging returned an invalid row layout')
        # Each source owns a shard of the heads. Its rows are already grouped
        # by destination PCP rank, with the same padded row count for each.
        received = torch.empty_like(staged)
        torch.distributed.all_to_all_single(received, staged, group=group.device_group)
        shards = received.view(group.world_size, slot, table.part_n_hash_cols, table.dim)
        rows = shards[:, :count].transpose(0, 1).reshape(
            count, group.world_size * table.part_n_hash_cols, table.dim)
        if table.tp_size > 1:
            rows = tensor_model_parallel_all_gather(rows, dim=1)
        return rows[:, :table.n_hash_cols]
