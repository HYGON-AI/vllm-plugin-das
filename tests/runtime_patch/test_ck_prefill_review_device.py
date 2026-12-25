"""Opt-in, model-free gfx936 CK/native output and final-state qualification.

The operator owns the physical-card lock. This test never selects another card
and reports no throughput; CPU policy tests cover unavailable optional packages.
"""
import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get('VLLM_HCU_RUN_REVIEW_DEVICE_TESTS') != '1',
    reason='explicit physical-card owner authorization required')


@pytest.mark.parametrize('lengths,snapshot,grouped,audit', [
    ((8192,), False, False, False),
    ((32769,), True, False, False),
    ((8192, 32769), True, True, False),
    ((4096, 4096), True, True, True),
    ((8192, 0), True, False, False),
])
def test_real_ck_prefill_and_padded_fallback(monkeypatch, lengths, snapshot, grouped, audit):
    import inspect
    import torch
    import torch.nn.functional as F
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as core
    from vllm_hcu.patch.worker.op_opt import _ck_gdn_prefill as ck
    from vllm_hcu.patch.worker.op_opt import _gdn_backend as backend

    assert torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] == 'gfx936'
    native = inspect.unwrap(core.ChunkGatedDeltaRule.forward_native)
    assert native.__code__.co_filename.endswith('qwen_gdn_linear_attn.py')
    assert ck._load_ck_kernels() is not None, 'positive CK path must be installed'
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_PREFILL', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_CPU_METADATA', str(int(snapshot)))
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_GROUPED', str(int(grouped)))
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_GROUP_TOKENS', '65536')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_AUDIT', str(int(audit)))
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    calls = []

    class Rule:
        def forward_native(self, q, k, v, g, beta, initial_state, output_final_state,
                           cu_seqlens=None, chunk_indices=None, chunk_offsets=None,
                           use_qk_l2norm_in_kernel=True, core_attn_out=None):
            calls.append('original')
            return native(None, q, k, v, g, beta, initial_state, output_final_state,
                          cu_seqlens, chunk_indices, chunk_offsets,
                          use_qk_l2norm_in_kernel, core_attn_out)

    assert ck.install(SimpleNamespace(ChunkGatedDeltaRule=Rule))
    torch.manual_seed(67920261218)
    total = sum(lengths)
    q, k = [F.normalize(torch.randn(1, total, 16, 128, device='cuda'), dim=-1)
            .to(torch.bfloat16).contiguous() for _ in range(2)]
    v = torch.randn(1, total, 32, 128, device='cuda', dtype=torch.bfloat16)
    g = -torch.rand(1, total, 32, device='cuda', dtype=torch.float32) * .2
    beta = torch.sigmoid(torch.randn_like(g))
    state = torch.randn(len(lengths), 32, 128, 128, device='cuda') * .02
    before = state.clone()
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    cu = torch.tensor(bounds, dtype=torch.int32, device='cuda')
    if snapshot:
        setattr(cu, ck._HOST_BOUNDS, tuple(bounds))
    with torch.inference_mode():
        expected = native(None, q, k, v, g, beta, state, True,
                          cu_seqlens=cu, use_qk_l2norm_in_kernel=False)
        if audit:
            def reject_reset(*args, **kwargs):
                pytest.fail('grouped audit must preserve worker peak statistics')

            monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', reject_reset)
            peak_before = torch.cuda.max_memory_allocated(q.device)
        actual = Rule().forward_native(q, k, v, g, beta, state, True,
                                      cu_seqlens=cu, use_qk_l2norm_in_kernel=False)
        torch.cuda.synchronize()
        if audit:
            assert torch.cuda.max_memory_allocated(q.device) >= peak_before
    assert torch.equal(state, before), 'input cached state must stay unchanged'
    assert calls == (['original'] if audit or 0 in lengths else []), 'actual route mismatch'
    for field, result, reference in zip(('output', 'state'), actual, expected):
        assert result.shape == reference.shape and result.dtype == reference.dtype
        assert torch.isfinite(result).all() and torch.isfinite(reference).all()
        delta = (result.float() - reference.float()).abs()
        rms = (delta.square().mean() / reference.float().square().mean().clamp_min(1e-12)).sqrt()
        assert rms <= .02, (field, float(rms))
        if 0 in lengths:
            assert torch.equal(result, reference), 'padding must retain exact original results'
        elif field == 'output':
            torch.testing.assert_close(result, reference, atol=.002, rtol=.03)
        else:
            assert delta.max() <= .002 + .03 * reference.abs().max()
    if lengths[-1] == 0:
        assert torch.equal(actual[1][-1], before[-1]), 'padded cached state changed'


@pytest.mark.parametrize('snapshot', [False, True])
def test_capture_replays_live_boundaries(monkeypatch, snapshot):
    """Exercise real eligibility and graph replay with a device-only native probe."""
    import torch
    from vllm_hcu.patch.worker.op_opt import _ck_gdn_prefill as ck
    from vllm_hcu.patch.worker.op_opt import _gdn_backend as backend

    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_PREFILL', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_CPU_METADATA', str(int(snapshot)))
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    monkeypatch.setattr(ck, '_install_cpu_metadata', lambda *args: None)
    monkeypatch.setattr(ck, '_load_ck_kernels', lambda: pytest.fail('CK during capture'))

    class Rule:
        def forward_native(self, q, k, v, g, beta, initial_state, output_final_state,
                           cu_seqlens=None, chunk_indices=None, chunk_offsets=None,
                           use_qk_l2norm_in_kernel=True, core_attn_out=None):
            return cu_seqlens[1:] - cu_seqlens[:-1]

    assert ck.install(SimpleNamespace(ChunkGatedDeltaRule=Rule))
    q = torch.empty(1, 8192, 16, 128, dtype=torch.bfloat16, device='cuda')
    v = torch.empty(1, 8192, 32, 128, dtype=q.dtype, device='cuda')
    g = torch.empty(1, 8192, 32, dtype=torch.float32, device='cuda')
    cu = torch.tensor([0, 4096, 8192], dtype=torch.int32, device='cuda')
    if snapshot:
        setattr(cu, ck._HOST_BOUNDS, (0, 4096, 8192))
    assert ck._supported(q, q, v, g, g, None, cu, False, None)
    graph = torch.cuda.CUDAGraph()
    rule = Rule()
    with torch.cuda.graph(graph):
        sizes = rule.forward_native(q, q, v, g, g, None, False, cu,
                                    use_qk_l2norm_in_kernel=False)
    for split in (4096, 2048, 6144):
        cu[1].fill_(split)
        graph.replay()
        assert sizes.tolist() == [split, 8192 - split]
