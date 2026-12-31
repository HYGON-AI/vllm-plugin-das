"""Opt-in, model-free gfx936 CK/native output and final-state qualification.

The operator owns the physical-card lock. This test never selects another card
and reports no throughput; CPU policy tests cover unavailable optional packages.
"""
import functools
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get('VLLM_HCU_RUN_REVIEW_DEVICE_TESTS') != '1',
    reason='explicit physical-card owner authorization required')


def _configure(monkeypatch, snapshot, group_tokens, audit):
    import torch
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as core

    from vllm_hcu.patch.worker.op_opt import _ck_gdn_prefill as ck
    from vllm_hcu.patch.worker.op_opt import _gdn_backend as backend

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    assert props.gcnArchName.split(':')[0] == 'gfx936'
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_PREFILL', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_CPU_METADATA', str(int(snapshot)))
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_GROUPED', str(int(group_tokens is not None)))
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_GROUP_TOKENS', str(group_tokens or 65536))
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_AUDIT', str(int(audit)))
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    return core, ck


def _install_rule(monkeypatch, snapshot, group_tokens=None, audit=False, *, builder=None):
    import torch
    from vllm.third_party.flash_linear_attention.ops import chunk

    core, ck = _configure(monkeypatch, snapshot, group_tokens, audit)
    # Install the real snapshot callback only on the test's private builder.
    if builder is None:
        monkeypatch.setattr(ck, '_install_cpu_metadata', lambda *args: None)
    else:
        from vllm.v1.attention.backends import gdn_attn
        monkeypatch.setattr(gdn_attn, 'GDNAttentionMetadataBuilder', builder)
    calls = []
    resolve = ck._load_ck_kernels

    def load():
        assert not torch.cuda.is_current_stream_capturing(), 'CK lookup during capture'
        kernels = resolve()
        assert kernels is not None, 'positive CK path must be installed'
        prefill, workspace = kernels

        def traced_prefill(q, *args, **kwargs):
            calls.append(('ck', q.shape[0]))
            return prefill(q, *args, **kwargs)

        return traced_prefill, workspace

    monkeypatch.setattr(ck, '_load_ck_kernels', load)

    # Trace inside FLA without replacing Qwen's public entry or its alias.
    cls = core.ChunkGatedDeltaRule
    native = cls.forward_native
    fla = chunk.chunk_gated_delta_rule_fwd

    def traced_fla(*args, **kwargs):
        calls.append('original')
        return fla(*args, **kwargs)

    def reference(*args, **kwargs):
        with monkeypatch.context() as clean:
            clean.setattr(chunk, 'chunk_gated_delta_rule_fwd', fla)
            return native(*args, **kwargs)

    monkeypatch.setattr(chunk, 'chunk_gated_delta_rule_fwd', traced_fla)
    monkeypatch.setattr(cls, 'forward_native', native)
    assert ck.install(core)
    return object.__new__(cls), reference, calls


def _inputs(lengths, snapshot, with_state=True):
    import torch
    import torch.nn.functional as F

    from vllm_hcu.patch.worker.op_opt import _ck_gdn_prefill as ck

    torch.manual_seed(67920261218)
    total = sum(lengths)
    q, k = [F.normalize(torch.randn(1, total, 16, 128, device='cuda'), dim=-1)
            .to(torch.bfloat16).contiguous() for _ in range(2)]
    v = torch.randn(1, total, 32, 128, device='cuda', dtype=torch.bfloat16)
    g = -torch.rand(1, total, 32, device='cuda', dtype=torch.float32) * .2
    beta = torch.sigmoid(torch.randn_like(g))
    state = (torch.randn(len(lengths), 32, 128, 128, device='cuda') * .02
             if with_state else None)
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    cu = torch.tensor(bounds, dtype=torch.int32, device='cuda')
    if snapshot:
        snapshot = tuple(bounds)
        setattr(cu, ck._HOST_BOUNDS, snapshot)
        setattr(cu.untyped_storage(), ck._HOST_BOUNDS, snapshot)
    return q, k, v, g, beta, state, True, cu


@pytest.mark.parametrize('group_tokens', [None, 65536])
@pytest.mark.parametrize('target', ['forward_native', 'fla_pre', 'fla_late'])
def test_preinstalled_forward_keeps_custom_output(monkeypatch, group_tokens, target):
    import torch

    core, ck = _configure(monkeypatch, False, group_tokens, False)
    cls = core.ChunkGatedDeltaRule
    native = cls.forward_native
    inputs = _inputs((4096, 4096), snapshot=False)
    assert ck._supported(*inputs[:6], inputs[-1], False, None)
    with torch.inference_mode():
        expected, state = native(None, *inputs, use_qk_l2norm_in_kernel=False)
    owner, name = ((cls, 'forward_native') if target == 'forward_native'
                   else (core, 'fla_chunk_gated_delta_rule'))
    original = getattr(owner, name)
    calls = []

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        calls.append('wrapper')
        output, state = original(*args, **kwargs)
        return output + 7, state

    monkeypatch.setattr(cls, 'forward_native', native)
    if target == 'fla_late':
        assert ck.install(core)
    monkeypatch.setattr(owner, name, wrapped)
    assert not ck.install(core)
    with torch.inference_mode():
        actual, final = cls.forward_native(None, *inputs, use_qk_l2norm_in_kernel=False)
        assert calls == ['wrapper']
        assert torch.equal(actual, expected + 7)
        assert torch.equal(final, state)
    assert getattr(owner, name) is wrapped


def _check_eager(monkeypatch, rule, native, inputs, *, audit=False, padded=False, metadata=()):
    import torch

    q, _, _, _, _, state, _, _ = inputs
    before = state.clone() if state is not None else None
    with torch.inference_mode():
        expected = native(None, *inputs, *metadata, use_qk_l2norm_in_kernel=False)
        if audit:
            def reject_reset(*args, **kwargs):
                pytest.fail('grouped audit must preserve worker peak statistics')

            monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', reject_reset)
            peak_before = torch.cuda.max_memory_allocated(q.device)
        actual = rule.forward_native(*inputs, *metadata, use_qk_l2norm_in_kernel=False)
        torch.cuda.synchronize()
        if audit:
            assert torch.cuda.max_memory_allocated(q.device) >= peak_before
    if before is not None:
        assert torch.equal(state, before), 'input cached state must stay unchanged'
    for field, result, reference in zip(('output', 'state'), actual, expected):
        assert result.shape == reference.shape and result.dtype == reference.dtype
        assert torch.isfinite(result).all() and torch.isfinite(reference).all()
        delta = (result.float() - reference.float()).abs()
        rms = (delta.square().mean() / reference.float().square().mean().clamp_min(1e-12)).sqrt()
        assert rms <= .02, (field, float(rms))
        if padded:
            assert torch.equal(result, reference), 'padding must retain exact original results'
        elif field == 'output':
            torch.testing.assert_close(result, reference, atol=.002, rtol=.03)
        else:
            assert delta.max() <= .002 + .03 * reference.abs().max()
    if padded:
        assert torch.equal(actual[1][-1], before[-1]), 'padded cached state changed'


@pytest.mark.parametrize('lengths,snapshot,group_tokens,audit,with_state,launches', [
    ((8192,), False, None, False, True, [8192]),
    ((32769,), True, None, False, True, [32768, 1]),
    ((8192, 32769), True, 65536, False, True, [40961]),
    ((4096, 4096), True, 65536, True, True, [8192]),
    ((8192, 0), True, None, False, True, []),
    # The second group mixes a one-token continuation with a fresh sequence.
    ((32769, 8192), True, 32768, False, True, [32768, 8193]),
    ((32769, 8192), True, 32768, False, False, [32768, 8193]),
])
def test_real_ck_prefill_and_padded_fallback(
    monkeypatch, lengths, snapshot, group_tokens, audit, with_state, launches
):
    rule, native, calls = _install_rule(monkeypatch, snapshot, group_tokens, audit)
    inputs = _inputs(lengths, snapshot, with_state)
    padded = lengths[-1] == 0
    _check_eager(monkeypatch, rule, native, inputs, audit=audit, padded=padded)
    expected = ['original'] if audit or padded else []
    assert calls == expected + [('ck', tokens) for tokens in launches]


@pytest.mark.parametrize('snapshot,interleaved,group_tokens', [
    (False, False, None),
    (True, False, None),
    (True, True, None),
    (True, True, 65536),
])
def test_capture_replays_live_boundaries(monkeypatch, snapshot, interleaved, group_tokens):
    """Replay native GDN on different splits, then check eager CK on the same cu."""
    import inspect

    import torch
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

    build = inspect.unwrap(GDNAttentionMetadataBuilder._build_chunk_metadata)

    class Builder:
        gdn_prefill_backend = 'triton'
        _build_chunk_metadata = build

    rule, native, calls = _install_rule(monkeypatch, snapshot, group_tokens, builder=Builder)
    inputs = _inputs((4096, 4096), snapshot=False)
    cu = inputs[-1]
    builder = Builder()
    replay_cu = cu.clone()
    indices, offsets = builder._build_chunk_metadata(cu, cu.cpu(), cu.device)

    with torch.inference_mode():
        # Warm up the real FLA kernels before capture.
        native(None, *inputs, indices, offsets, use_qk_l2norm_in_kernel=False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            # Replay writes cu without executing the Python callback again.
            cu.copy_(replay_cu)
            result = rule.forward_native(*inputs, indices, offsets, use_qk_l2norm_in_kernel=False)
        assert calls == ['original']
        if interleaved:
            cu[1].fill_(2048)
            metadata = builder._build_chunk_metadata(cu, cu.cpu(), cu.device)
            _check_eager(monkeypatch, rule, native, inputs, metadata=metadata)
            launches = [8192] if group_tokens else [2048, 6144]
            assert calls == ['original'] + [('ck', tokens) for tokens in launches]
        calls.clear()
        # Total token count, number of chunks and buffer addresses stay fixed.
        for split in (4096, 2048, 6144):
            replay_cu[1].fill_(split)
            # Prepare FLA's inputs independently, without refreshing cu's snapshot.
            new_indices, new_offsets = build(builder, replay_cu, replay_cu.cpu(), cu.device)
            indices.copy_(new_indices)
            offsets.copy_(new_offsets)
            graph.replay()
            assert torch.equal(cu, replay_cu)
            expected = native(None, *inputs, new_indices, new_offsets,
                              use_qk_l2norm_in_kernel=False)
            for actual, reference in zip(result, expected):
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)

    # No builder refresh for cu. The last replay supersedes both earlier splits.
    _check_eager(monkeypatch, rule, native, inputs, metadata=(indices, offsets))
    launches = [8192] if group_tokens else [6144, 2048]
    assert calls == [('ck', tokens) for tokens in launches]


@pytest.mark.parametrize('reuse', [False, True])
def test_grouped_prefill_metadata_lifetime(monkeypatch, reuse):
    import torch
    from vllm_hcu.patch.worker.op_opt import _ck_gdn_prefill as ck

    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_REUSE_METADATA', str(int(reuse)))
    rule, _, calls = _install_rule(monkeypatch, True, 32768)
    inputs = _inputs((4096, 4096), True)
    cu = inputs[-1]
    with torch.inference_mode():
        first = rule.forward_native(*inputs, use_qk_l2norm_in_kernel=False)
        saved = getattr(cu, '_hcu_ck_packed_cu', None)
        assert (saved is not None) == reuse
        second = rule.forward_native(*inputs, use_qk_l2norm_in_kernel=False)
        assert getattr(cu, '_hcu_ck_packed_cu', None) is saved
        assert calls == [('ck', 8192)] * 2
        for a, b in zip(first, second):
            assert torch.equal(a, b)
        if reuse:
            assert saved[0] is ck._host_bounds(cu)
            assert torch.equal(saved[2], cu.long())
