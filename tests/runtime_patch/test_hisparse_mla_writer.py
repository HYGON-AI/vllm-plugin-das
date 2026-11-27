# SPDX-License-Identifier: Apache-2.0
"""The wheel writer must consume the real HiSparse resident view and slots."""
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.hisparse import alignment
from vllm_hcu.hisparse.upstream.index_group import HiSparseMLAIndexGroup
from vllm_hcu.hisparse.upstream.runtime import HiSparseCacheHandle, PagedCacheView
from vllm_hcu.hisparse.upstream.sparse_mla_attention import SparseMLACommonImpl


@pytest.fixture
def writer(monkeypatch):
    from vllm import _custom_ops, forward_context
    from vllm.config import CUDAGraphMode
    from vllm_hcu.hisparse.upstream import runtime
    calls = []
    metadata = NS(num_actual_tokens=2, num_decode_tokens=0, num_reqs=1,
                  max_query_len=2, req_id_per_token=torch.tensor([0, 0]))
    context = NS(attn_metadata={'layer': metadata}, cudagraph_runtime_mode=CUDAGraphMode.NONE)
    monkeypatch.setattr(forward_context, 'get_forward_context', lambda: context)
    monkeypatch.setattr(runtime, 'get_forward_context', lambda: context)
    state = NS(begin_forward=lambda: calls.append('prepare'), max_swap_rows=8,
               max_num_reqs=2, eager_host_mirror=False, is_group_leader=True)
    handle = HiSparseCacheHandle(state)
    resident = torch.zeros(8, 2, 4)
    handle.view = PagedCacheView(resident, resident, 2, 2)
    handle.slot_mapping = torch.tensor([4, 5, -1, -1])
    handle.submit_layer_mirror = lambda: calls.append('finish')
    group = object.__new__(HiSparseMLAIndexGroup)
    group.caches = [handle]
    group.has_indexer = False
    impl = object.__new__(SparseMLACommonImpl)
    impl.index_group, impl.index_group_index = group, 0
    layer = NS(impl=impl, hisparse_cache=handle, layer_name='layer')
    source = torch.full((16, 2, 4), -99.)

    def concat(kv, pe, cache, slots, *, kv_cache_dtype, scale):
        calls.append(('write', kv, pe, cache, slots, kv_cache_dtype, scale))
        cache.view(-1, 4)[slots] = kv

    monkeypatch.setattr(_custom_ops, 'concat_and_cache_mla', concat)
    alignment.bind_mla_cache_writer(layer)
    return NS(layer=layer, handle=handle, context=context, metadata=metadata,
              calls=calls, source=source, resident=resident)


@pytest.mark.parametrize('context_kind', ['dict', 'list', 'resolved'])
def test_hisparse_native_writer_uses_resident_rows_then_finishes(writer, context_kind):
    if context_kind == 'list':
        writer.context.attn_metadata = [{'layer': writer.metadata}]
    elif context_kind == 'resolved':
        writer.context.attn_metadata = writer.metadata
    kv = torch.arange(16, dtype=torch.float32).view(4, 4)
    pe, scale = torch.zeros(4, 1, 2), torch.ones(1)
    # The wheel supplies SOURCE slots. They must not reach concat_and_cache.
    writer.layer.impl.do_kv_cache_update(kv, pe, writer.source,
        torch.tensor([100, 101, 102, 103]), 'fp8_ds_mla', scale)
    assert writer.calls[0] == 'prepare' and writer.calls[-1] == 'finish'
    call = writer.calls[1]
    assert call[0] == 'write' and call[3] is writer.resident
    assert call[1].shape == (2, 4) and call[2].shape == (2, 2)
    assert call[4].tolist() == [4, 5] and call[6] is scale
    assert torch.equal(writer.resident.view(-1, 4)[[4, 5]], kv[:2])
    assert torch.all(writer.source == -99)
    assert writer.layer._hcu_hisparse_writer_prepared
    wrapped = writer.layer.impl.do_kv_cache_update
    alignment.bind_mla_cache_writer(writer.layer)
    assert writer.layer.impl.do_kv_cache_update is wrapped


def test_hisparse_dummy_writer_does_not_require_bound_cache(writer):
    writer.context.attn_metadata = None
    writer.handle.view = None
    writer.layer.impl.do_kv_cache_update(torch.ones(2, 4), torch.ones(2, 1, 2),
        writer.source, torch.tensor([0, 1]), 'fp8_ds_mla', torch.ones(1))
    assert writer.calls == ['prepare']
    assert not writer.layer._hcu_hisparse_writer_prepared


def test_hisparse_wheel_unified_update_uses_same_resident_writer(writer, monkeypatch):
    from vllm.model_executor.layers.attention import mla_attention as native
    writer.layer.use_pcp = False
    source_slots = torch.tensor([100, 101])
    monkeypatch.setattr(native, 'get_attention_context', lambda name:
        (writer.metadata, writer.layer, writer.source, source_slots))
    monkeypatch.setattr(native, 'maybe_gather_mla_latent_cache_inputs',
                        lambda kv, pe, slots, *args: (kv, pe, slots))
    result = native.unified_mla_kv_cache_update(torch.ones(2, 4), torch.ones(2, 1, 2),
                                              'layer', 'fp8_ds_mla', torch.ones(1))
    assert result.numel() == 0 and result.device.type == 'cpu'
    assert writer.calls[0] == 'prepare' and writer.calls[-1] == 'finish'
    assert writer.calls[1][3] is writer.resident
    assert writer.calls[1][4].tolist() == [4, 5]


@pytest.mark.parametrize('slot', [0, 1, -1])
def test_hisparse_writer_rejects_null_or_invalid_resident_slots(writer, slot):
    writer.handle.slot_mapping[0] = slot
    with pytest.raises(RuntimeError, match='NULL or invalid resident slot'):
        writer.layer.impl.do_kv_cache_update(torch.ones(2, 4), torch.ones(2, 1, 2),
            writer.source, torch.tensor([100, 101]), 'fp8_ds_mla', torch.ones(1))
    assert writer.calls == ['prepare']


def test_hisparse_failed_writer_does_not_publish_mirror(writer, monkeypatch):
    from vllm import _custom_ops
    def fail(*args, **kwargs):
        raise ValueError('injected writer error')
    monkeypatch.setattr(_custom_ops, 'concat_and_cache_mla', fail)
    with pytest.raises(ValueError, match='injected writer'):
        writer.layer.impl.do_kv_cache_update(torch.ones(2, 4), torch.ones(2, 1, 2),
            writer.source, torch.tensor([100, 101]), 'fp8_ds_mla', torch.ones(1))
    assert writer.calls == ['prepare']
    assert not writer.layer._hcu_hisparse_writer_prepared


def test_hisparse_forward_consumes_writer_preparation_once(writer):
    class Layer:
        def __init__(self): pass
        def forward_impl(self, q, attn_metadata):
            return attn_metadata
    module = ModuleType('test.hisparse_writer'); module.MLAAttention = Layer
    alignment.install_mla_layer(module)
    layer = object.__new__(Layer)
    vars(layer).update(vars(writer.layer))
    layer._hcu_hisparse_writer_prepared = True
    assert layer.forward_impl(None, writer.metadata) is writer.metadata
    assert writer.calls == []
    assert not layer._hcu_hisparse_writer_prepared
    # A forward without an update still prepares its metadata normally.
    layer.forward_impl(None, writer.metadata)
    assert writer.calls == ['prepare']


def test_hisparse_dp_dummy_with_metadata_never_writes_null_resident_slots(writer):
    writer.handle.slot_mapping.zero_()
    token = alignment.DUMMY_RUN.set(True)
    try:
        writer.layer.impl.do_kv_cache_update(torch.ones(2, 4), torch.ones(2, 1, 2),
            writer.source, torch.tensor([-1, -1]), 'fp8_ds_mla', torch.ones(1))
    finally:
        alignment.DUMMY_RUN.reset(token)
    assert writer.calls == ['prepare']
    assert writer.handle.dummy_batch and writer.handle.num_actual_tokens == 0
    assert writer.resident.eq(0).all()
    assert not writer.layer._hcu_hisparse_writer_prepared


def test_hisparse_dp_dummy_forward_uses_native_zero_output_path(writer):
    class Layer:
        def __init__(self): pass
        def forward_impl(self, q, attn_metadata, output):
            assert attn_metadata is None
            return output.zero_()
    module = ModuleType('test.hisparse_dummy_forward'); module.MLAAttention = Layer
    alignment.install_mla_layer(module)
    layer = object.__new__(Layer)
    vars(layer).update(vars(writer.layer))
    output = torch.full((2, 4), 7.)
    token = alignment.DUMMY_RUN.set(True)
    try:
        result = layer.forward_impl(None, writer.metadata, output=output)
    finally:
        alignment.DUMMY_RUN.reset(token)
    assert result is output and result.eq(0).all()
    assert writer.handle.dummy_batch
    assert writer.calls == ['prepare']
