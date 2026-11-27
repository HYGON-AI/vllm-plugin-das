# SPDX-License-Identifier: Apache-2.0
"""Real wheel/aligned FlashMLA methods with CPU tensors and kernel spies."""
import importlib
import inspect
from types import ModuleType, SimpleNamespace as NS
from typing import get_type_hints

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_flashmla_sparse as patch


@pytest.fixture
def flash_runtime(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('FlashMLA compatibility tests must not initialize a device')

    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch.cuda, 'current_device', forbidden)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    from vllm_hcu.hisparse.upstream import flashmla_sparse as aligned
    from vllm_hcu.hisparse.upstream import flashmla_compat
    from vllm_hcu.v1.attention.ops import flashmla as hcu_ops

    def make(*, upstream=True, rocm=True):
        source = aligned if upstream else importlib.import_module(patch.TARGET_MODULE)
        # Inherit the real methods and their globals, isolating patch mutations
        # so the rest of the runtime suite retains the original classes.
        class Builder(source.FlashMLASparseMetadataBuilder):
            pass

        class Impl(source.FlashMLASparseImpl):
            pass

        flash = ModuleType(patch.TARGET_MODULE)
        flash.__dict__.update(source.__dict__)
        flash.__name__ = patch.TARGET_MODULE
        flash.FlashMLASparseMetadataBuilder = Builder
        flash.FlashMLASparseImpl = Impl
        platform = NS(is_rocm=lambda: rocm,
                      is_device_capability_family=lambda family: False)
        flash.current_platform = platform
        monkeypatch.setattr(source, 'current_platform', platform)
        calls = NS(decode=[], prefill=[], schedules=[])

        def schedule():
            result = object()
            calls.schedules.append(result)
            return result, None

        def decode(**kwargs):
            calls.decode.append(kwargs)
            q = kwargs['q']
            return q.clone(), torch.ones(q.shape[0], q.shape[2], q.shape[1])

        def prefill(q, kv, indices, scale, d_v=512, attn_sink=None,
                    topk_length=None):
            calls.prefill.append((q, kv, indices, scale, topk_length))
            return torch.full_like(q, 7), None, torch.ones(q.shape[:2])

        monkeypatch.setattr(hcu_ops, 'get_mla_metadata', schedule)
        monkeypatch.setattr(hcu_ops, 'flash_mla_with_kvcache', decode)
        monkeypatch.setattr(hcu_ops, 'flash_mla_sparse_fwd', prefill)
        # Non-ROCm dispatch executes the original methods with their original
        # module globals. Keep the aligned out-buffer adapter in that path.
        monkeypatch.setattr(source, 'get_mla_metadata', schedule)
        monkeypatch.setattr(source, 'flash_mla_with_kvcache', decode)
        if upstream:
            monkeypatch.setattr(flashmla_compat, 'native_sparse_fwd', prefill)
        else:
            monkeypatch.setattr(source, 'flash_mla_sparse_fwd', prefill)
        return NS(flash=flash, source=source, Builder=Builder, Impl=Impl,
                  calls=calls, platform=platform)
    return make


@pytest.mark.parametrize('upstream', [False, True])
def test_hisparse_flashmla_accepts_real_wheel_and_aligned_contracts(
        flash_runtime, upstream):
    runtime = flash_runtime(upstream=upstream)
    assert patch.apply_to_module(runtime.flash) is True
    assert patch.apply_to_module(runtime.flash) is False
    assert inspect.unwrap(runtime.Impl._fp8_flash_mla_kernel).__module__ == runtime.source.__name__
    fp8 = inspect.signature(runtime.Impl._fp8_flash_mla_kernel).parameters
    bf16 = inspect.signature(runtime.Impl._bf16_flash_mla_kernel).parameters
    assert ('topk_length' in fp8) is upstream
    assert ('out' in bf16) is upstream
    assert bf16['topk_length'].default is None
    assert bf16['actual_num_heads'].default is None
    if upstream:
        assert fp8['topk_length'].default is None and bf16['out'].default is None
    assert tuple(inspect.signature(runtime.Builder.__init__).parameters) == (
        'self', 'kv_cache_spec', 'layer_names', 'vllm_config', 'device')
    assert tuple(inspect.signature(runtime.Builder.build).parameters) == (
        'self', 'common_prefix_len', 'common_attn_metadata', 'fast_build')
    assert tuple(inspect.signature(runtime.Builder._build_fp8_separate_prefill_decode).parameters) == (
        'self', 'common_attn_metadata', 'metadata')
    assert runtime.Builder.metadata_cls is runtime.source.FlashMLASparseMetadata
    assert runtime.flash.FlashMLASparseMetadata is runtime.Builder.metadata_cls
    cls = runtime.source.FlashMLASparseMetadata
    assert get_type_hints(inspect.unwrap(runtime.Impl._fp8_flash_mla_kernel))['kernel_metadata'] is cls.FP8KernelMetadata
    assert get_type_hints(inspect.unwrap(runtime.Builder.build))['return'] is cls
    assert get_type_hints(runtime.Builder._build_fp8_separate_prefill_decode)['return'] is cls.FP8SeparatePrefillDecode


def test_hisparse_alignment_install_then_patch_actual_classes(flash_runtime, monkeypatch):
    from vllm_hcu.hisparse import alignment
    runtime = flash_runtime()
    aligned = runtime.source
    for owner, names in (
        (aligned.FlashMLASparseMetadataBuilder,
         ('__init__', 'build', '_vllm_hcu_original_init', '_vllm_hcu_original_build')),
        (aligned.FlashMLASparseImpl,
         ('_fp8_flash_mla_kernel', '_bf16_flash_mla_kernel',
          '_vllm_hcu_original_fp8_kernel', '_vllm_hcu_original_bf16_kernel')),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, getattr(owner, name, None), raising=False)
    alignment.install_sparse_backend(runtime.flash)
    assert runtime.flash.FlashMLASparseImpl is aligned.FlashMLASparseImpl
    assert runtime.flash.FlashMLASparseMetadataBuilder is aligned.FlashMLASparseMetadataBuilder
    assert patch.apply_to_module(runtime.flash) is True
    assert patch.apply_to_module(runtime.flash) is False
    assert runtime.flash.FlashMLASparseMetadata is aligned.FlashMLASparseMetadata
    assert runtime.flash.FlashMLASparseMetadataBuilder.metadata_cls is aligned.FlashMLASparseMetadata


@pytest.mark.parametrize('rocm', [False, True])
@pytest.mark.parametrize('argument', ['omitted', 'none', 'positional', 'keyword'])
def test_hisparse_aligned_fp8_preserves_topk_length_and_schedule(
        flash_runtime, rocm, argument):
    runtime = flash_runtime(rocm=rocm)
    assert patch.apply_to_module(runtime.flash)
    impl = object.__new__(runtime.Impl)
    impl.softmax_scale = .25
    impl.fp8_decode_padded_heads = 64
    q = torch.arange(2 * 3 * 24 * 4, dtype=torch.float32).view(2, 3, 24, 4)
    cache = torch.zeros(4, 2, 8)
    indices = torch.zeros(2, 3, 4, dtype=torch.int32)
    metadata = runtime.source.FlashMLASparseMetadata.FP8KernelMetadata(
        object(), torch.zeros(2, 1, dtype=torch.int32), torch.tensor([8, 8]))
    lengths = torch.tensor([2], dtype=torch.int32) if argument in ('positional', 'keyword') else None
    args, kwargs = [q, cache, indices, metadata], {}
    if argument == 'positional':
        args.append(lengths)
    elif argument != 'omitted':
        kwargs['topk_length'] = lengths
    output, lse = impl._fp8_flash_mla_kernel(*args, **kwargs)
    call, = runtime.calls.decode
    assert call['topk_length'] is lengths
    assert call['indices'] is indices
    assert call['block_table'] is metadata.dummy_block_table
    assert call['cache_seqlens'] is metadata.cache_lens
    assert call['q'].shape == (2, 3, 64, 4)
    assert torch.count_nonzero(call['q'][:, :, 24:]) == 0
    assert torch.equal(output, q) and lse.shape == (2, 24, 3)
    if lengths is None:
        assert call['tile_scheduler_metadata'] is metadata.scheduler_metadata
        assert runtime.calls.schedules == []
    else:
        fresh, = runtime.calls.schedules
        assert call['tile_scheduler_metadata'] is fresh
    assert metadata.chunk_scheduler_metadata == {}


@pytest.mark.parametrize('rocm', [False, True])
@pytest.mark.parametrize('argument', ['omitted', 'positional', 'keyword'])
def test_hisparse_aligned_bf16_preserves_length_heads_and_out(
        flash_runtime, rocm, argument):
    runtime = flash_runtime(rocm=rocm)
    assert patch.apply_to_module(runtime.flash)
    impl = object.__new__(runtime.Impl)
    impl.softmax_scale, impl.prefill_padding = .25, 64
    q, cache = torch.zeros(2, 64, 4), torch.zeros(4, 4)
    indices, lengths = torch.zeros(2, 3, dtype=torch.int32), torch.tensor([1, 2])
    out = torch.full_like(q, -1) if argument != 'omitted' else None
    args, kwargs = [q, cache, indices, lengths, 24], {}
    if argument == 'positional':
        args.append(out)
    elif argument == 'keyword':
        kwargs['out'] = out
    output, lse = impl._bf16_flash_mla_kernel(*args, **kwargs)
    call, = runtime.calls.prefill
    assert call[-1] is lengths
    assert output.shape == (2, 24, 4) and lse.shape == (2, 24)
    assert torch.all(output == 7)
    if out is not None:
        assert output.data_ptr() == out.data_ptr()
        assert torch.all(out == 7)


@pytest.mark.parametrize('bad_out', ['shape', 'dtype'])
def test_hisparse_aligned_bf16_validates_output_buffer(flash_runtime, bad_out):
    runtime = flash_runtime()
    assert patch.apply_to_module(runtime.flash)
    impl = object.__new__(runtime.Impl)
    impl.softmax_scale = .25
    out = torch.empty(1, 64, 4) if bad_out == 'shape' else torch.empty(2, 64, 4, dtype=torch.int32)
    with pytest.raises(ValueError, match='output buffer geometry'):
        impl._bf16_flash_mla_kernel(torch.zeros(2, 64, 4), torch.zeros(4, 4),
                                   torch.zeros(2, 3, dtype=torch.int32), out=out)


@pytest.mark.parametrize('rocm', [False, True])
def test_hisparse_wheel_kernels_keep_legacy_calls(flash_runtime, rocm):
    runtime = flash_runtime(upstream=False, rocm=rocm)
    assert patch.apply_to_module(runtime.flash)
    impl = object.__new__(runtime.Impl)
    impl.softmax_scale, impl.prefill_padding, impl.fp8_decode_padded_heads = .25, 64, 64
    q = torch.zeros(1, 1, 24, 4)
    cache, indices = torch.zeros(4, 4), torch.zeros(1, 1, 3, dtype=torch.int32)
    metadata = runtime.source.FlashMLASparseMetadata.FP8KernelMetadata(
        object(), torch.zeros(1, 1), torch.ones(1))
    output, lse = impl._fp8_flash_mla_kernel(q, cache, indices, metadata)
    assert output.shape == q.shape and lse.shape == (1, 24, 1)
    assert runtime.calls.decode[0].get('topk_length') is None
    output, lse = impl._bf16_flash_mla_kernel(torch.zeros(1, 64, 4), cache, indices)
    assert output.shape == (1, 64, 4) and lse.shape == (1, 64)


@pytest.mark.parametrize('mixed_batch', [False, True])
def test_hisparse_aligned_builder_retains_upstream_metadata_types(
        flash_runtime, monkeypatch, mixed_batch):
    runtime = flash_runtime()
    from vllm_hcu.platforms import envs as henvs
    monkeypatch.setattr(henvs, 'VLLM_HCU_USE_FP8_MIXED_BATCH', mixed_batch, raising=False)
    base = runtime.source.SparseMLACommonMetadataBuilder
    init_calls, build_calls = [], []

    def base_init(self, spec, names, config, device):
        init_calls.append((spec, names, config, device))
        self.vllm_config, self.model_config, self.device = config, config.model_config, device
        self.topk_tokens, self.use_pcp, self.dcp_world_size = 4, False, 1

    def base_build(self, prefix, common, fast_build=False):
        build_calls.append((prefix, common, fast_build))
        metadata = self.metadata_cls(num_reqs=1, max_query_len=2, max_seq_len=8,
            num_actual_tokens=2, query_start_loc=common.query_start_loc_cpu,
            slot_mapping=torch.tensor([0, 1]), block_table=torch.zeros(1, 1),
            req_id_per_token=torch.tensor([0, 0]),
            num_decodes=1, num_decode_tokens=2)
        assert metadata.shardq is None  # Defaults on the plugin dataclass, even with the old wheel.
        return metadata

    monkeypatch.setattr(base, '__init__', base_init)
    monkeypatch.setattr(base, 'build', base_build)
    monkeypatch.setattr(base, '_init_reorder_batch_threshold', lambda *a, **k: None)
    assert patch.apply_to_module(runtime.flash)
    config = NS(model_config=NS(get_num_attention_heads=lambda p: 24, max_model_len=200000,
                               architectures=['KimiK3ForConditionalGeneration']),
        cache_config=NS(cache_dtype='fp8_ds_mla'), scheduler_config=NS(max_num_seqs=2),
        parallel_config=NS(prefill_context_parallel_size=1, decode_context_parallel_size=1,
                           cp_kv_cache_interleave_size=1, tensor_parallel_size=4,
                           pipeline_parallel_size=1, data_parallel_size=2,
                           enable_expert_parallel=False))
    spec, names, device = object(), ['layer'], torch.device('cpu')
    builder = runtime.Builder(spec, names, vllm_config=config, device=device)
    assert init_calls == [(spec, names, config, device)]
    common = NS(num_actual_tokens=2, query_start_loc_cpu=torch.tensor([0, 2]),
                seq_lens=torch.tensor([8]))
    metadata = builder.build(0, common, fast_build=True)
    assert build_calls == [(0, common, True)]
    cls = runtime.source.FlashMLASparseMetadata
    assert type(metadata) is cls
    assert metadata.fp8_use_mixed_batch is mixed_batch
    if mixed_batch:
        assert type(metadata.fp8_extra_metadata) is cls.FP8KernelMetadata
    else:
        assert type(metadata.fp8_extra_metadata) is cls.FP8SeparatePrefillDecode
        assert type(metadata.fp8_extra_metadata.decode.kernel_metadata) is cls.FP8KernelMetadata
        assert metadata.fp8_extra_metadata.decode.decode_query_len == 2
    assert metadata.pcp_world_size == metadata.cp_kv_cache_interleave_size == 1


@pytest.mark.parametrize('owner,name,signature', [
    ('Impl', '_fp8_flash_mla_kernel', '(self, q, kv_c_and_k_pe_cache, topk_indices, kernel_metadata, topk_length)'),
    ('Impl', '_fp8_flash_mla_kernel', '(self, q, kv_c_and_k_pe_cache, topk_indices, kernel_metadata, topk_length=1)'),
    ('Impl', '_fp8_flash_mla_kernel', '(self, q, kv_c_and_k_pe_cache, topk_indices, kernel_metadata, unknown=None)'),
    ('Impl', '_bf16_flash_mla_kernel', '(self, q, kv_c_and_k_pe_cache, topk_indices, topk_length=None, actual_num_heads=None, out=1)'),
    ('Builder', '__init__', '(self, kv_cache_spec, layer_names, device, vllm_config)'),
    ('Builder', 'build', '(self, common_prefix_len, common_attn_metadata, fast_build=True)'),
    ('Builder', '_build_fp8_separate_prefill_decode', '(self, common_attn_metadata)'),
])
def test_hisparse_flashmla_rejects_unaudited_signature_drift(
        flash_runtime, owner, name, signature):
    runtime = flash_runtime()
    namespace = {}
    exec('def incompatible' + signature + ': pass', namespace)
    setattr(getattr(runtime, owner), name, namespace['incompatible'])
    before = runtime.flash.flash_mla_with_kvcache
    with pytest.raises(patch.PatchCompatibilityError, match=name):
        patch.apply_to_module(runtime.flash)
    assert not getattr(runtime.flash, patch._MARKER, False)
    assert runtime.flash.flash_mla_with_kvcache is before


@pytest.mark.parametrize('mixed', [False, True])
def test_hisparse_aligned_builder_constructs_real_hcu_scheduler_without_facade_globals(monkeypatch, mixed):
    """The inherited methods execute with their defining module's globals."""
    from vllm_hcu.hisparse.upstream import flashmla_sparse as aligned
    from vllm_hcu.hisparse.upstream import flashmla_compat
    from vllm_hcu.v1.attention.ops import flashmla as hcu_ops

    def forbidden(*args, **kwargs):
        pytest.fail('constructing lazy scheduler metadata must not initialize a device')
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch.cuda, 'current_device', forbidden)
    # No source-global or provider monkeypatches: exercise the deployed HCU
    # constructor, including the original separate-prefill/decode startup path.
    builder = object.__new__(aligned.FlashMLASparseMetadataBuilder)
    builder.max_model_len_tensor = torch.tensor([200000], dtype=torch.int32)
    builder.dummy_block_table = torch.zeros((1, 1), dtype=torch.int32)
    builder.pcp_dcp_kv_gather = False
    if mixed:
        metadata = builder._build_fp8_mixed_decode_prefill()
    else:
        metadata = builder._build_fp8_separate_prefill_decode(
            NS(num_actual_tokens=1, query_start_loc_cpu=torch.tensor([0, 1]),
               seq_lens=torch.tensor([1], dtype=torch.int32)),
            NS(num_decodes=1, num_prefills=0, num_decode_tokens=1),
        ).decode.kernel_metadata
    assert aligned.get_mla_metadata is hcu_ops.get_mla_metadata
    assert aligned.FlashMLASchedMeta is hcu_ops.FlashMLASchedMeta
    assert aligned.flash_mla_with_kvcache is hcu_ops.flash_mla_with_kvcache
    assert flashmla_compat.native_sparse_fwd is hcu_ops.flash_mla_sparse_fwd
    assert isinstance(metadata.scheduler_metadata, hcu_ops.FlashMLASchedMeta)
    assert not metadata.scheduler_metadata.have_initialized
    assert metadata.scheduler_metadata.tile_scheduler_metadata is None
    assert metadata.dummy_block_table.data_ptr() == builder.dummy_block_table.data_ptr()


def test_hisparse_hcu_route_with_native_flashmla_extension_missing():
    """Fresh import and both kernel dispatches while the CUDA extension is absent."""
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent('''
        import importlib
        import importlib.abc
        import sys
        from types import SimpleNamespace as NS
        class MissingCUDAFlashMLA(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'vllm._flashmla_C' or fullname.startswith('vllm._flashmla_C.'):
                    raise ModuleNotFoundError('simulated missing native FlashMLA', name=fullname)
        sys.meta_path.insert(0, MissingCUDAFlashMLA())
        try:
            importlib.import_module('vllm._flashmla_C')
        except ModuleNotFoundError as error:
            assert error.name == 'vllm._flashmla_C'
        else:
            raise AssertionError('native CUDA extension must remain unavailable')
        import torch
        def forbidden(*args, **kwargs):
            raise AssertionError('CPU regression must not initialize a device')
        torch.cuda._lazy_init = forbidden
        torch.cuda.current_device = forbidden
        torch.cuda.is_available = lambda: False
        from vllm_hcu.hisparse import alignment
        from vllm_hcu.hisparse.upstream import attn_utils, sparse_mla_attention
        from vllm_hcu.hisparse.upstream import flashmla_sparse as aligned
        from vllm_hcu.hisparse.upstream import flashmla_compat
        from vllm_hcu.v1.attention.ops import flashmla as hcu
        assert hcu._is_flashmla_available()[0]
        assert aligned.get_mla_metadata is hcu.get_mla_metadata
        assert flashmla_compat.native_sparse_fwd is hcu.flash_mla_sparse_fwd
        builder = object.__new__(aligned.FlashMLASparseMetadataBuilder)
        builder.max_model_len_tensor = torch.tensor([200000], dtype=torch.int32)
        builder.dummy_block_table = torch.zeros(1, 1, dtype=torch.int32)
        builder.pcp_dcp_kv_gather = False
        meta = builder._build_fp8_mixed_decode_prefill()
        separate = builder._build_fp8_separate_prefill_decode(
            NS(num_actual_tokens=1, query_start_loc_cpu=torch.tensor([0, 1]),
               seq_lens=torch.tensor([1], dtype=torch.int32)),
            NS(num_decodes=1, num_prefills=0, num_decode_tokens=1))
        assert isinstance(meta.scheduler_metadata, hcu.FlashMLASchedMeta)
        assert isinstance(separate.decode.kernel_metadata.scheduler_metadata, hcu.FlashMLASchedMeta)
        # Exercise the production install order, then CPU kernel spies at the
        # plugin boundary; the scheduler above is the real HCU implementation.
        facade = importlib.import_module('vllm.v1.attention.backends.mla.flashmla_sparse')
        alignment.install_sparse_backend(facade)
        calls = []
        def decode(**kwargs):
            calls.append('fp8')
            q = kwargs['q']
            return q.clone(), torch.zeros(q.shape[0], q.shape[2], q.shape[1])
        def prefill(q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None):
            calls.append('bf16')
            return q.clone(), None, torch.zeros(q.shape[:2])
        hcu.flash_mla_with_kvcache = decode
        hcu.flash_mla_sparse_fwd = prefill
        from vllm_hcu.patch.worker.op_opt import patch_flashmla_sparse as patch
        patch.apply_to_module(facade)
        facade.current_platform = NS(is_rocm=lambda: True)
        from vllm_hcu.v1.attention.backends.mla.flashmla_sparse import HcuFlashMLASparseBackend
        assert HcuFlashMLASparseBackend.get_impl_cls() is aligned.FlashMLASparseImpl
        impl = object.__new__(aligned.FlashMLASparseImpl)
        impl.softmax_scale, impl.fp8_decode_padded_heads = .25, 64
        q = torch.ones(1, 1, 24, 4)
        out, _ = impl._fp8_flash_mla_kernel(q, torch.zeros(2, 64, 8),
            torch.zeros(1, 1, 2, dtype=torch.int32), meta)
        assert torch.equal(out, q)
        impl.prefill_padding = 64
        q = torch.ones(1, 64, 4)
        out, _ = impl._bf16_flash_mla_kernel(q, torch.zeros(2, 64, 4),
            torch.zeros(1, 2, dtype=torch.int32), actual_num_heads=24)
        assert torch.equal(out, q[:, :24])
        assert calls == ['fp8', 'bf16']
        assert 'vllm._flashmla_C' not in sys.modules
        print('missing-native-extension HCU import/scheduler/FP8/BF16 dispatch PASS')
    ''')
    env = {**os.environ, 'VLLM_PLUGINS': '__disabled__',
           'VLLM_HCU_HISPARSE_ALIGNMENT': '1', 'HIP_VISIBLE_DEVICES': '',
           'CUDA_VISIBLE_DEVICES': '', 'ROCR_VISIBLE_DEVICES': ''}
    result = subprocess.run([sys.executable, '-c', script], env=env,
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'dispatch PASS' in result.stdout
