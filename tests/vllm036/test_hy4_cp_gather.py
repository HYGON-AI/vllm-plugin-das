# SPDX-License-Identifier: Apache-2.0
"""HY4-local gather binding and conservative prefill dispatch."""
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das import hy4_cp_gather as gather
from hcu_vllm_das import hy4_d576_backend as backend


def test_binding_is_local_and_delegates_other_ops(monkeypatch):
    original_ops = NS(cp_gather_and_upconvert_fp8_kv_cache=lambda: 'native',
                      other=lambda: 'other')
    namespace = {'ops': original_ops}
    exec('def forward(): return ops.cp_gather_and_upconvert_fp8_kv_cache(), ops.other()', namespace)
    forward = namespace['forward']
    monkeypatch.setattr(gather, 'cp_gather_and_upconvert_fp8_kv_cache', lambda: 'triton')
    bound = gather.bind_prefill(forward)
    assert gather.bind_prefill(forward) is bound
    assert bound() == ('triton', 'other')
    assert forward() == ('native', 'other')
    assert forward.__globals__['ops'] is original_ops
    original_ops.other = lambda: 'updated'
    assert bound() == ('triton', 'updated')


def test_disabled_gather_preserves_native_five_argument_abi(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_ENABLE_TRITON_CP_GATHER', '0')
    calls = []
    monkeypatch.setattr(gather.ops, 'cp_gather_and_upconvert_fp8_kv_cache',
                        lambda *args: calls.append(args))
    import torch
    args = [torch.empty(3, 1, 656, dtype=torch.uint8),
            torch.empty(3, 576, dtype=torch.bfloat16),
            torch.zeros((3, 1), dtype=torch.int32),
            torch.arange(3, dtype=torch.int32), 3]
    gather.cp_gather_and_upconvert_fp8_kv_cache(*args)
    assert len(calls) == 1 and len(calls[0]) == 5
    assert all(actual is original for actual, original in zip(calls[0], args))
    with pytest.raises(RuntimeError, match='same device'):
        gather.cp_gather_and_upconvert_fp8_kv_cache(args[0].to('meta'), *args[1:])
    with pytest.raises(RuntimeError, match='int32'):
        gather.cp_gather_and_upconvert_fp8_kv_cache(*args[:2], args[2].long(), *args[3:])
    assert len(calls) == 1


@pytest.mark.parametrize('enabled,dtype,dedup,rows,decode_tokens,expected', [
    (False, 'fp8_ds_mla', False, 3, 0, 'native'),
    (True, 'fp8_ds_mla', False, 3, 0, 'triton'),
    (True, 'fp8_ds_mla', True, 3, 0, 'native'),
    (True, 'nvfp4', False, 3, 0, 'native'),
    (True, 'bfloat16', False, 3, 0, 'native'),
    (True, 'fp8_ds_mla', False, 1, 1, 'native'),
    (True, 'fp8_ds_mla', False, 3, 1, 'triton'),
])
def test_hy4_backend_rebinds_only_non_deduplicated_fp8_prefill(
        monkeypatch, enabled, dtype, dedup, rows, decode_tokens, expected):
    namespace = {'ops': NS(cp_gather_and_upconvert_fp8_kv_cache=lambda: 'native'),
                 'flash_mla_sparse_fwd': lambda: None}
    exec('def prefill(self, q, cache, indices, metadata): return ops.cp_gather_and_upconvert_fp8_kv_cache()', namespace)
    exec('def bf16(self): return flash_mla_sparse_fwd()', namespace)
    implementation = type('Impl', (), {
        '_forward_fp8_kv_separate_prefill_decode': namespace['prefill'],
        '_bf16_prefill_kernel': namespace['bf16'],
    })
    class Base:
        get_impl_cls = staticmethod(lambda: implementation)
        get_builder_cls = staticmethod(lambda: object)
    monkeypatch.setenv('VLLM_HCU_ENABLE_TRITON_CP_GATHER', str(int(enabled)))
    monkeypatch.setattr(gather, 'cp_gather_and_upconvert_fp8_kv_cache', lambda: 'triton')
    impl = backend.wrap_backend(Base).get_impl_cls()()
    impl.kv_cache_dtype = dtype
    metadata = NS(fp8_extra_metadata=NS(hcu_workspace_dedup=dedup,
                                      num_decode_tokens=decode_tokens))
    assert impl._forward_fp8_kv_separate_prefill_decode(NS(shape=(rows,)), None, None, metadata) == expected
    assert implementation._forward_fp8_kv_separate_prefill_decode.__globals__['ops'] is namespace['ops']


@pytest.mark.parametrize('prefill_tokens', [0, 2], ids=['pure-decode', 'decode-subset'])
def test_decode_never_binds_prefill(monkeypatch, prefill_tokens):
    namespace = {'ops': NS(other=lambda: None), 'flash_mla_sparse_fwd': lambda: None}
    exec('def prefill(self, q, cache, indices, metadata): return ops.other(), q', namespace)
    exec('def bf16(self): return flash_mla_sparse_fwd()', namespace)
    class Impl:
        kv_cache_dtype = 'fp8_ds_mla'
        _forward_fp8_kv_separate_prefill_decode = namespace['prefill']
        _bf16_prefill_kernel = namespace['bf16']
    class Base:
        get_impl_cls = staticmethod(lambda: Impl)
        get_builder_cls = staticmethod(lambda: object)
    monkeypatch.setenv('VLLM_HCU_ENABLE_TRITON_CP_GATHER', '1')
    monkeypatch.setattr(gather, 'bind_prefill',
                        lambda _: pytest.fail('decode attempted to bind prefill'))
    impl = backend.wrap_backend(Base).get_impl_cls()()
    metadata = NS(fp8_extra_metadata=NS(num_decode_tokens=1, num_prefill_tokens=prefill_tokens))
    q = NS(shape=(1,))
    for _ in range(10):
        assert impl._forward_fp8_kv_separate_prefill_decode(q, None, None, metadata) == (None, q)


def test_binding_is_reused_across_layers_and_keyed_by_native_function(monkeypatch):
    from hcu_adapter.infra import native_namespace

    namespace = {'ops': NS(cp_gather_and_upconvert_fp8_kv_cache=lambda: 'native'),
                 'flash_mla_sparse_fwd': lambda: None}
    exec('def prefill(self, q, cache, indices, metadata): return ops.cp_gather_and_upconvert_fp8_kv_cache()', namespace)
    exec('def bf16(self): return flash_mla_sparse_fwd()', namespace)
    class Impl:
        kv_cache_dtype = 'fp8_ds_mla'
        _forward_fp8_kv_separate_prefill_decode = namespace['prefill']
        _bf16_prefill_kernel = namespace['bf16']
    class Base:
        get_impl_cls = staticmethod(lambda: Impl)
        get_builder_cls = staticmethod(lambda: object)
    monkeypatch.setenv('VLLM_HCU_ENABLE_TRITON_CP_GATHER', '1')
    monkeypatch.setattr(gather, 'cp_gather_and_upconvert_fp8_kv_cache', lambda: 'triton')
    owned = backend.wrap_backend(Base).get_impl_cls()
    bind = native_namespace.bind_native
    calls = []
    def counted(forward, substitutions):
        calls.append(forward)
        return bind(forward, substitutions)
    monkeypatch.setattr(native_namespace, 'bind_native', counted)
    layers = [owned(), owned()]
    q = NS(shape=(3,))
    metadata = NS(fp8_extra_metadata=NS(num_decode_tokens=1))
    for i in range(10):
        assert layers[i % 2]._forward_fp8_kv_separate_prefill_decode(q, None, None, metadata) == 'triton'
    assert calls == [namespace['prefill']]
    exec('def replacement(self, q, cache, indices, metadata): return "updated", ops.cp_gather_and_upconvert_fp8_kv_cache()', namespace)
    monkeypatch.setattr(Impl, '_forward_fp8_kv_separate_prefill_decode', namespace['replacement'])
    assert layers[0]._forward_fp8_kv_separate_prefill_decode(q, None, None, metadata) == ('updated', 'triton')
    assert calls == [namespace['prefill'], namespace['replacement']]


def test_gather_can_select_factory_with_mls_disabled(monkeypatch):
    import torch
    from hcu_vllm_das import environment
    from vllm.models.hy_v4.nvidia import attention
    from vllm import platforms
    from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as adapter

    monkeypatch.setenv('VLLM_HCU_HYV4_D576_MLS', '0')
    monkeypatch.setenv('VLLM_HCU_ENABLE_TRITON_CP_GATHER', '1')
    monkeypatch.setattr(environment, 'custom_ops_enabled', lambda: True)
    monkeypatch.setattr(platforms, 'current_platform', NS(is_rocm=lambda: True, device_name='hcu'))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: NS(gcnArchName='gfx938'))
    base, wrapped = type('Base', (), {}), type('Wrapped', (), {})
    monkeypatch.setattr(adapter, 'HcuSparseFlashMLABackend', base, raising=False)
    monkeypatch.setattr(backend, 'wrap_backend', lambda owner: wrapped if owner is base else None)
    monkeypatch.setattr(attention, 'MLAAttention', lambda **kwargs: kwargs['attn_backend'])
    assert backend.make_attention(use_sparse=True, attn_backend=base) is wrapped


def test_packed_kv_factory_requires_pure_prefill_producer(monkeypatch):
    import torch
    from hcu_vllm_das import environment
    from vllm.models.hy_v4.nvidia import attention
    from vllm import platforms
    from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as adapter

    monkeypatch.setenv('HCU_VLLM_HY4_PACK_KV', '1')
    monkeypatch.setenv('HCU_VLLM_HY4_DIRECT_QUERY', '0')
    monkeypatch.setattr(environment, 'custom_ops_enabled', lambda: True)
    monkeypatch.setattr(backend.policy, 'enabled', lambda: True)
    monkeypatch.setattr(backend.gather, 'enabled', lambda: True)
    monkeypatch.setattr(platforms, 'current_platform', NS(is_rocm=lambda: True, device_name='hcu'))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: NS(gcnArchName='gfx938'))
    base, wrapped = type('Base', (), {}), type('Wrapped', (), {})
    monkeypatch.setattr(adapter, 'HcuSparseFlashMLABackend', base, raising=False)
    monkeypatch.setattr(backend, 'wrap_backend', lambda owner: wrapped)
    monkeypatch.setattr(backend, '_is_pure_prefill_producer', lambda: False)
    monkeypatch.setattr(attention, 'MLAAttention', lambda **kwargs: kwargs['attn_backend'])
    assert backend.make_attention(use_sparse=True, attn_backend=base) is wrapped
