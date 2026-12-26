# SPDX-License-Identifier: Apache-2.0
"""CPU checks for conservative D576 admission and native sink semantics."""
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from hcu_vllm_das import hy4_d576 as owned


def metadata(n=2):
    return NS(fp8_extra_metadata=NS(num_decodes=0, num_prefills=n),
              fp8_use_mixed_batch=False, num_reqs=n, topk_tokens=2048)


def test_padding_excludes_only_authoritative_empty_rows():
    common = NS(_num_computed_tokens_cpu=torch.tensor([4096, 0]))
    m = metadata()
    assert owned.long_context_prefill(m, common, torch.tensor([4, 0]))
    assert not owned.long_context_prefill(m, common, torch.tensor([4, 1]))
    assert not owned.long_context_prefill(m, common)
    assert not owned.long_context_prefill(m, common, torch.tensor([0, 0]))
    assert not owned.long_context_prefill(m, common, torch.tensor([4., 0.]))
    assert not owned.long_context_prefill(m, common, torch.tensor([4, -1]))


def test_upper_bound_and_mixed_batches_cannot_enable_mls():
    m = metadata(1)
    common = NS(seq_lens_cpu_upper_bound=torch.tensor([10000]))
    assert not owned.long_context_prefill(m, common)
    common._num_computed_tokens_cpu = torch.tensor([4096])
    m.fp8_extra_metadata.num_decodes = 1
    assert not owned.long_context_prefill(m, common)


def test_033_bf16_metadata_uses_native_phase_counts():
    m = metadata(1)
    m.fp8_extra_metadata = None
    m.num_decodes, m.num_prefills = 0, 1
    common = NS(_num_computed_tokens_cpu=torch.tensor([4096]))
    assert owned.long_context_prefill(m, common)
    m.num_decodes = 1
    assert not owned.long_context_prefill(m, common)


def test_native_sink_output_is_not_scaled_twice_and_empty_lse_is_fixed(monkeypatch):
    seen = []
    output = torch.full((2, 2, 512), 0.25)
    sink = torch.tensor([0., 1.])

    def native(q, kv, indices, scale, d_v, *, attn_sink):
        seen.append(indices.clone())
        assert attn_sink is sink
        return output, torch.tensor([[0., 0.], [-torch.inf, -torch.inf]]), torch.tensor([[2., 3.], [torch.inf, torch.inf]])

    monkeypatch.setitem(sys.modules, 'flash_mla', NS(flash_mla_sparse_fwd=native))
    indices = torch.arange(4, dtype=torch.int32).reshape(1, 1, 4).expand(2, 1, 4)
    result, maximum, lse = owned.resident_d576_with_sink(
        torch.empty(2, 2, 576), None, indices, 1., sink, torch.tensor([2, 0]))
    assert result is output
    assert torch.equal(seen[0], torch.tensor([[[0, 1, -1, -1]], [[-1, -1, -1, -1]]]))
    torch.testing.assert_close(lse[0], torch.logaddexp(torch.tensor([2., 3.]), sink))
    torch.testing.assert_close(lse[1], sink)
    assert torch.isneginf(maximum[1]).all()


def test_geometry_requires_resident_bf16_and_topk2048():
    q = torch.empty(1, 64, 576, dtype=torch.bfloat16)
    kv = torch.empty(2048, 1, 576, dtype=torch.bfloat16)
    ids = torch.empty(1, 1, 2048, dtype=torch.int32)
    assert owned.resident_geometry(q, kv, ids)
    assert not owned.resident_geometry(q.float(), kv, ids)
    assert not owned.resident_geometry(q, kv[:2047], ids)
    assert not owned.resident_geometry(q, kv, ids[:, :, :1024])


def test_pcp_metadata_snapshots_exact_cpu_prefix_and_preserves_delegate():
    batch = NS(num_computed_tokens_np=np.array([4096, 0], dtype=np.int32),
               num_scheduled_tokens=np.array([3, 0], dtype=np.int32))
    delegate = NS(get_extra_common_attn_kwargs=lambda *a: {'keep': 1},
                  get_extra_attn_kwargs=lambda *a: {'other': 2})
    snapshot = owned.PCPMetadata(batch, delegate)
    batch.num_computed_tokens_np[:] = 0
    assert snapshot.get_extra_common_attn_kwargs(0, 2)['keep'] == 1
    assert snapshot.prefix.tolist() == [4096, 0]
    assert snapshot.get_extra_attn_kwargs(NS(), 2) == {'other': 2}
    assert snapshot.get_extra_attn_kwargs(NS(supports_pcp_actual_tokens=True), 2)['pcp_actual_tokens_cpu'].tolist() == [3, 0]


@pytest.mark.parametrize('phases,capture,enabled,expected', [
    ([True], False, True, True), ([False], False, True, False),
    ([True, False], False, True, False), ([True], True, True, False),
    ([True], False, False, False), ([], False, True, False),
])
def test_standard_dp_metadata_publishes_only_exact_prefill_prefixes(monkeypatch, phases, capture, enabled, expected):
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    from hcu_vllm_das.models.hy4_standard import d576_model_state as states
    monkeypatch.setattr(states, 'enabled', lambda: enabled)
    count = len(phases)
    batch = NS(num_reqs=count, is_prefilling_np=np.array(phases, dtype=np.bool_),
               num_computed_tokens_np=np.full(count, 2048, dtype=np.int32),
               num_scheduled_tokens=np.full(count, 2048, dtype=np.int32))
    delegate = NS(get_extra_attn_kwargs=lambda *a: {'keep': 7})
    monkeypatch.setattr(DefaultModelState, 'prepare_attn', lambda self, *args: args[-1])
    state = states.HYV4D576ModelState.__new__(states.HYV4D576ModelState)
    metadata = state.prepare_attn(batch, None, None, None, None, None,
                                  for_capture=capture, model_specific_attn_metadata=delegate)
    if expected:
        batch.num_computed_tokens_np[:] = 0
        assert isinstance(metadata, owned.PCPMetadata)
        assert metadata.prefix.tolist() == [2048] * count
        assert metadata.get_extra_attn_kwargs(NS(), count) == {'keep': 7}
    else:
        assert metadata is delegate


def test_standard_decode_model_selects_exact_prefill_metadata_state():
    from hcu_vllm_das.models.hy4_standard.vl_model import HYV4VLForConditionalGeneration
    from hcu_vllm_das.models.hy4_standard.d576_model_state import HYV4D576ModelState
    assert HYV4VLForConditionalGeneration.get_model_state_cls(NS(_hy4_role='decode')) is HYV4D576ModelState


@pytest.mark.parametrize('delegated', [False, True])
def test_real_033_common_metadata_and_builder_receive_exact_prefix_separately(delegated):
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.models.hy_v4.nvidia.flashmla_sparse import HYV4FlashMLASparseImpl
    from hcu_vllm_das.hy4_d576_backend import wrap_backend

    batch = NS(num_computed_tokens_np=np.array([4096, 0], dtype=np.int32),
               num_scheduled_tokens=np.array([3, 0], dtype=np.int32))
    extra_value = object()
    delegate = NS(get_extra_common_attn_kwargs=lambda *a: {},
                  get_extra_attn_kwargs=lambda *a: {'model_metadata': extra_value}) if delegated else None
    snapshot = owned.PCPMetadata(batch, delegate)
    starts = torch.tensor([0, 3, 3], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=starts, query_start_loc_cpu=starts,
        seq_lens=torch.tensor([4099, 0], dtype=torch.int32),
        num_reqs=2, num_actual_tokens=3, max_query_len=3, max_seq_len=4099,
        block_table_tensor=torch.zeros(2, 1, dtype=torch.int32),
        slot_mapping=torch.arange(3, dtype=torch.int64),
        **snapshot.get_extra_common_attn_kwargs(0, 2))
    assert not hasattr(common, '_num_computed_tokens_cpu')

    class Builder:
        vllm_config = NS(model_config=NS(enforce_eager=True),
                         parallel_config=NS(decode_context_parallel_size=1))

        def build(self, common_prefix_len, common_attn_metadata, fast_build, *, model_metadata=None):
            assert common_attn_metadata is common
            assert model_metadata is (extra_value if delegated else None)
            return metadata()

    class Backend:
        get_impl_cls = staticmethod(lambda: HYV4FlashMLASparseImpl)
        get_builder_cls = staticmethod(lambda: Builder)

    builder = wrap_backend(Backend).get_builder_cls()()
    extra = snapshot.get_extra_attn_kwargs(builder, 2)
    assert extra['pcp_num_computed_tokens_cpu'].tolist() == [4096, 0]
    assert builder.build(0, common, **extra).hyv4_long_d576_prefill
    snapshot.prefix[0] = 0
    assert not builder.build(0, common, **extra).hyv4_long_d576_prefill


def test_wrapper_uses_fallback_outside_selected_forward():
    out = object()
    calls = []
    wrapper = owned.sparse_entry(lambda *args: (calls.append(args) or out))
    assert wrapper(None, None, None, 1.) is out
    assert len(calls) == 1


def test_backend_context_is_restored_on_failure():
    from hcu_vllm_das.hy4_d576_backend import wrap_backend

    class Impl:
        dcp_world_size = 1

        def _bf16_prefill_kernel(self):
            return flash_mla_sparse_fwd()  # noqa: F821 - private namespace anchor

        def forward_mqa(self, q, kv, metadata, layer):
            assert owned.selected.get()
            raise RuntimeError('kernel failed')

    Impl._bf16_prefill_kernel.__globals__.setdefault('flash_mla_sparse_fwd', lambda: None)

    class Backend:
        get_impl_cls = staticmethod(lambda: Impl)
        get_builder_cls = staticmethod(lambda: object)

    backend = wrap_backend(Backend)
    with pytest.raises(RuntimeError, match='kernel failed'):
        backend.get_impl_cls()().forward_mqa(None, None, NS(hyv4_long_d576_prefill=True), None)
    assert not owned.selected.get()


def test_real_core_bf16_wrapper_reaches_native_mls_and_preserves_out(monkeypatch):
    from hcu_adapter.infra.native_namespace import bind_native
    from vllm.models.hy_v4.nvidia.flashmla_sparse import HYV4FlashMLASparseImpl
    from hcu_vllm_das.hy4_d576_backend import wrap_backend

    output = torch.full((1, 64, 512), 0.125, dtype=torch.bfloat16)
    seen = []

    def native(q, kv, indices, scale, d_v, *, attn_sink):
        seen.append(indices)
        return output, torch.zeros(1, 64), torch.zeros(1, 64)

    monkeypatch.setitem(sys.modules, 'flash_mla', NS(flash_mla_sparse_fwd=native))

    class Impl:
        dcp_world_size, prefill_padding, softmax_scale = 1, 64, 1.
        sinks = torch.zeros(64)
        _sinks_for_query = HYV4FlashMLASparseImpl._sinks_for_query
        _should_use_bf16_small_head_kernel = staticmethod(lambda *args: False)
        _bf16_prefill_kernel = bind_native(
            HYV4FlashMLASparseImpl._bf16_prefill_kernel,
            {'flash_mla_sparse_fwd': lambda *a, **kw: pytest.fail('fell back')})

        def forward_mqa(self, q, kv, metadata, layer):
            return self._bf16_prefill_kernel(q, kv, metadata.indices, metadata.lengths, out=layer)

    class Backend:
        get_impl_cls = staticmethod(lambda: Impl)
        get_builder_cls = staticmethod(lambda: object)

    q = torch.zeros(1, 64, 576, dtype=torch.bfloat16)
    kv = torch.zeros(2048, 1, 576, dtype=torch.bfloat16)
    metadata = NS(hyv4_long_d576_prefill=True, indices=torch.zeros(1, 2048, dtype=torch.int32),
                  lengths=torch.tensor([1]))
    dest = torch.empty_like(output)
    result, lse = wrap_backend(Backend).get_impl_cls()().forward_mqa(q, kv, metadata, dest)
    assert result.data_ptr() == dest.data_ptr()
    torch.testing.assert_close(result, output)
    torch.testing.assert_close(lse, torch.full((1, 64), torch.log(torch.tensor(2.)).item()))
    assert seen[0][0, 0, 0] == 0 and bool((seen[0][0, 0, 1:] == -1).all())
