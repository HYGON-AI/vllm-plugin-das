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
    args = [object() for _ in range(4)] + [3]
    gather.cp_gather_and_upconvert_fp8_kv_cache(*args)
    assert calls == [tuple(args)]


@pytest.mark.parametrize('enabled,dtype,dedup,expected', [
    (False, 'fp8_ds_mla', False, 'native'),
    (True, 'fp8_ds_mla', False, 'triton'),
    (True, 'fp8_ds_mla', True, 'native'),
    (True, 'nvfp4', False, 'native'),
    (True, 'bfloat16', False, 'native'),
])
def test_hy4_backend_rebinds_only_non_deduplicated_fp8_prefill(
        monkeypatch, enabled, dtype, dedup, expected):
    namespace = {'ops': NS(cp_gather_and_upconvert_fp8_kv_cache=lambda: 'native'),
                 'flash_mla_sparse_fwd': lambda: None}
    exec('def prefill(self, q, cache, indices, metadata): return ops.cp_gather_and_upconvert_fp8_kv_cache()', namespace)
    exec('def bf16(self): return flash_mla_sparse_fwd()', namespace)
    implementation = type('Impl', (), {
        '_forward_fp8_kv_separate_prefill_decode': namespace['prefill'],
        '_bf16_flash_mla_kernel': namespace['bf16'],
    })
    class Base:
        get_impl_cls = staticmethod(lambda: implementation)
        get_builder_cls = staticmethod(lambda: object)
    monkeypatch.setenv('VLLM_HCU_ENABLE_TRITON_CP_GATHER', str(int(enabled)))
    monkeypatch.setattr(gather, 'cp_gather_and_upconvert_fp8_kv_cache', lambda: 'triton')
    impl = backend.wrap_backend(Base).get_impl_cls()()
    impl.kv_cache_dtype = dtype
    metadata = NS(fp8_extra_metadata=NS(hcu_workspace_dedup=dedup))
    assert impl._forward_fp8_kv_separate_prefill_decode(None, None, None, metadata) == expected
    assert implementation._forward_fp8_kv_separate_prefill_decode.__globals__['ops'] is namespace['ops']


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
