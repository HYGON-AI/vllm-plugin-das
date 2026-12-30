"""CPU control-flow regressions: real policy/wrapper, no accelerator context."""
import functools
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import _ck_gdn_prefill as ck
from vllm_hcu.patch.worker.op_opt import _gdn_backend as backend
from vllm_hcu.patch.worker.op_opt._common import PatchCompatibilityError


class Descriptor:
    def __init__(self, shape):
        self.shape = shape

    def __getitem__(self, index):
        return Descriptor(self.shape[1:])

    def unsqueeze(self, axis):
        return Descriptor((1,) + self.shape)


class Bounds:
    is_cuda = True

    def __init__(self, values):
        self.values = list(values)
        self.copies = 0

    def untyped_storage(self):
        return self

    def numel(self):
        return len(self.values)

    def cpu(self):
        self.copies += 1
        return self

    def tolist(self):
        return list(self.values)


@torch.compiler.disable
def chunk_gated_delta_rule(initial_state):
    return 'native', initial_state.clone() if initial_state is not None else None


fla_chunk_gated_delta_rule = chunk_gated_delta_rule


class ChunkGatedDeltaRule:
    def forward_native(self, q, k, v, g, beta, initial_state, output_final_state,
                       cu_seqlens=None, chunk_indices=None, chunk_offsets=None,
                       use_qk_l2norm_in_kernel=True, core_attn_out=None):
        self.original(initial_state, tuple(cu_seqlens.tolist()), output_final_state)
        return fla_chunk_gated_delta_rule(initial_state)


def configure(monkeypatch, grouped=False):
    import vllm.logger
    monkeypatch.setitem(sys.modules, 'vllm.third_party.flash_linear_attention.ops.chunk',
                        sys.modules[__name__])
    monkeypatch.setattr(vllm.logger, 'init_logger', lambda name: SimpleNamespace(
        info_once=Mock(), warning_once=Mock(), info=Mock()))
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_PREFILL', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_CPU_METADATA', '0')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_AUDIT', '0')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_GROUPED', str(int(grouped)))
    monkeypatch.setattr(backend, '_prefill_requested', None)


def fixture(monkeypatch, boundaries=(0, 8192), snapshot=False, builder=None, grouped=False):
    configure(monkeypatch, grouped)
    rule = ChunkGatedDeltaRule()
    rule.original = Mock()
    # Restore the declared method after each successful installation.
    monkeypatch.setattr(ChunkGatedDeltaRule, 'forward_native', ChunkGatedDeltaRule.forward_native)
    monkeypatch.setattr(ck, '_supported', lambda *a: True)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    if snapshot:
        monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_CPU_METADATA', '1')
        if builder is None:
            monkeypatch.setattr(ck, '_install_cpu_metadata', Mock())
        monkeypatch.setitem(sys.modules, 'vllm.v1.attention.backends.gdn_attn',
                            SimpleNamespace(GDNAttentionMetadataBuilder=builder or object))
    assert ck.install(sys.modules[__name__])
    assert not ck.install(sys.modules[__name__])
    cu = Bounds(boundaries)
    if snapshot:
        setattr(cu, ck._HOST_BOUNDS, tuple(boundaries))
    state = torch.arange((len(boundaries) - 1) * 2, dtype=torch.float32).reshape(-1, 2)
    args = (Descriptor((1, 8192, 16, 128)), Descriptor((1, 8192, 16, 128)),
            Descriptor((1, 8192, 32, 128)), Descriptor((1, 8192, 32)),
            Descriptor((1, 8192, 32)), state, True, cu)
    return rule, args, rule.original


@pytest.mark.parametrize('kind', ['wraps', 'plain', 'staticmethod'])
def test_preinstalled_forward_preserved_without_metadata(monkeypatch, kind):
    configure(monkeypatch)
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_CPU_METADATA', '1')
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    monkeypatch.setitem(sys.modules, 'vllm.v1.attention.backends.gdn_attn',
                        SimpleNamespace(GDNAttentionMetadataBuilder=object))
    metadata = Mock()
    monkeypatch.setattr(ck, '_install_cpu_metadata', metadata)

    def forward_native(self, q, k, v, g, beta, initial_state, output_final_state,
                       cu_seqlens=None, chunk_indices=None, chunk_offsets=None,
                       use_qk_l2norm_in_kernel=True, core_attn_out=None):
        return q + 7, initial_state

    native = ChunkGatedDeltaRule.forward_native
    if kind == 'wraps':
        functools.update_wrapper(forward_native, native)
    override = staticmethod(native) if kind == 'staticmethod' else forward_native
    monkeypatch.setattr(ChunkGatedDeltaRule, 'forward_native', override)
    assert not ck.install(sys.modules[__name__])
    assert vars(ChunkGatedDeltaRule)['forward_native'] is override
    metadata.assert_not_called()
    if kind != 'staticmethod':
        assert ChunkGatedDeltaRule().forward_native(0, 0, 0, 0, 0, None, False) == (7, None)


def test_declared_forward_signature_drift_still_fails(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr(ChunkGatedDeltaRule.forward_native, '__defaults__', ())
    with pytest.raises(PatchCompatibilityError):
        ck.install(sys.modules[__name__])


@pytest.mark.parametrize('stage', ['pre', 'both', 'late'])
def test_preserve_fla_postprocessing(monkeypatch, stage):
    module = sys.modules[__name__]
    original = fla_chunk_gated_delta_rule

    @functools.wraps(original)
    def wrapped(state):
        output, final = original(state)
        return output, final + 7

    if stage != 'late':
        configure(monkeypatch)
        monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_CPU_METADATA', '1')
        install_metadata = Mock()
        monkeypatch.setattr(ck, '_install_cpu_metadata', install_metadata)
        monkeypatch.setitem(sys.modules, 'vllm.v1.attention.backends.gdn_attn',
                            SimpleNamespace(GDNAttentionMetadataBuilder=object))
        monkeypatch.setattr(ChunkGatedDeltaRule, 'forward_native', ChunkGatedDeltaRule.forward_native)
        monkeypatch.setattr(module, 'fla_chunk_gated_delta_rule', wrapped)
        if stage == 'both':
            monkeypatch.setattr(module, 'chunk_gated_delta_rule', wrapped)
        assert not ck.install(module)
        install_metadata.assert_not_called()
        return

    rule, args, native = fixture(monkeypatch)
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    kernel = Mock(return_value=(Descriptor((8192, 32, 128)), args[5]))
    monkeypatch.setattr(ck, '_load_ck_kernels', Mock(return_value=(kernel, Mock())))
    with monkeypatch.context() as late:
        late.setattr(module, 'fla_chunk_gated_delta_rule', wrapped)
        assert torch.equal(rule.forward_native(*args)[1], args[5] + 7)
        native.assert_called_once()
        kernel.assert_not_called()
    assert rule.forward_native(*args)[1] is args[5]
    kernel.assert_called_once()


def test_reinstall_preserves_later_wrapper_and_extra_kwargs(monkeypatch):
    rule, args, original = fixture(monkeypatch)
    installed = ChunkGatedDeltaRule.forward_native

    @functools.wraps(installed)
    def wrapped(self, *args, gain, **kwargs):
        output, state = installed(self, *args, **kwargs)
        return output, state + gain

    monkeypatch.setattr(ChunkGatedDeltaRule, 'forward_native', wrapped)
    monkeypatch.setattr(backend, '_prefill_requested', backend.TRITON)
    assert not ck.install(sys.modules[__name__])
    assert torch.equal(rule.forward_native(*args, gain=7)[1], args[5] + 7)
    original.assert_called_once()


def test_master_off_install_does_not_import_aiter_or_touch_target(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_PREFILL', '1')
    monkeypatch.setattr(ck, '_load_ck_kernels', Mock(side_effect=AssertionError('optional import')))
    assert not ck.install(object())


@pytest.mark.parametrize('provider', [backend.TRITON, backend.BOLTOPS])
def test_late_explicit_backend_never_calls_ck(monkeypatch, provider):
    rule, args, original = fixture(monkeypatch)
    # The model's CLI policy is recorded after callback installation.
    monkeypatch.setattr(backend, '_prefill_requested', provider)
    load = Mock(side_effect=AssertionError('CK must not be resolved'))
    monkeypatch.setattr(ck, '_load_ck_kernels', load)
    assert rule.forward_native(*args)[0] == 'native'
    original.assert_called_once()
    load.assert_not_called()


def test_master_disabled_after_install_keeps_native(monkeypatch):
    rule, args, original = fixture(monkeypatch)
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
    monkeypatch.setattr(ck, '_load_ck_kernels', Mock(side_effect=AssertionError('optional import')))
    assert rule.forward_native(*args)[0] == 'native'
    original.assert_called_once()


@pytest.mark.parametrize('missing', ['package', 'entry'])
def test_optional_aiter_absence_falls_back_at_execution(monkeypatch, missing):
    rule, args, original = fixture(monkeypatch)
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    real_import = ck.importlib.import_module
    def imported(name):
        if name != 'aiter.ops.ck_gdn':
            return real_import(name)
        if missing == 'package':
            raise ModuleNotFoundError('no optional aiter', name='aiter')
        return SimpleNamespace(ck_gdn_prefill=lambda: None)
    monkeypatch.setattr(ck.importlib, 'import_module', imported)
    load = Mock(wraps=ck._load_ck_kernels)
    monkeypatch.setattr(ck, '_load_ck_kernels', load)
    for _ in range(3):
        assert rule.forward_native(*args)[0] == 'native'
    assert original.call_count == 3
    load.assert_called_once()
    assert args[7].copies == 1


@pytest.mark.parametrize('boundaries', [(0, 8192, 8192), (0, 0, 8192),
                                       (0, 8193), (1, 8192), (0, 9000, 8192)])
@pytest.mark.parametrize('snapshot', [False, True])
def test_padding_or_invalid_bounds_preserve_original_state(monkeypatch, boundaries, snapshot):
    rule, args, original = fixture(monkeypatch, boundaries, snapshot)
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    monkeypatch.setattr(ck, '_load_ck_kernels', Mock(side_effect=AssertionError('CK must not see padding')))
    before = args[5].clone()
    kind, final = rule.forward_native(*args)
    assert kind == 'native' and torch.equal(final, before) and torch.equal(args[5], before)
    original.assert_called_once_with(args[5], boundaries, True)


@pytest.mark.parametrize('snapshot', [False, True])
def test_aiter_selection_and_snapshot_switch(monkeypatch, snapshot):
    rule, args, original = fixture(monkeypatch, snapshot=snapshot)
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    kernel = Mock(return_value=(Descriptor((8192, 32, 128)), args[5]))
    monkeypatch.setattr(ck, '_load_ck_kernels', Mock(return_value=(kernel, Mock())))
    output, state = rule.forward_native(*args)
    assert output.shape == (1, 8192, 32, 128) and state is args[5]
    kernel.assert_called_once()
    original.assert_not_called()
    assert args[7].copies == (0 if snapshot else 1)


def test_bounds_validation_is_explicit_under_optimized_python():
    assert not ck._valid_bounds([], 0, 0)
    assert not ck._valid_bounds([0, 8192, 8192], 3, 8192)
    assert ck._valid_bounds([0, 32768, 32769], 3, 32769)


@pytest.mark.parametrize('master', ['0', '1'])
def test_conv_master_policy_keeps_required_nn_layout(monkeypatch, master):
    from types import ModuleType
    from vllm_hcu.patch.worker.op_opt import patch_gdn_causal_conv1d as conv

    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', master)
    monkeypatch.setenv('VLLM_USE_NN', '1')
    monkeypatch.setenv('VLLM_HCU_GDN_CONV_TILE', '1')
    tuned = Mock(side_effect=lambda original, bound: original(*bound.args, **bound.kwargs))
    monkeypatch.setitem(sys.modules, 'vllm_hcu.ops.gdn_causal_conv_tuning', SimpleNamespace(run=tuned))
    import vllm.logger
    monkeypatch.setattr(vllm.logger, 'init_logger', lambda name: SimpleNamespace(info_once=Mock()))
    module = ModuleType(conv.TARGET_MODULE)
    seen = []
    def causal(x, weight, bias=None, conv_states=None, query_start_loc=None,
               cache_indices=None, has_initial_state=None, activation=None,
               pad_slot_id=None, null_block_id=None, block_idx_first_scheduled_token=None,
               block_idx_last_scheduled_token=None, initial_state_idx=None,
               num_computed_tokens=None, block_size_to_align=None, metadata=None,
               validate_data=None):
        seen.append(weight)
        return x
    def update(x, conv_state, weight, bias=None, activation=None, conv_state_indices=None,
               num_accepted_tokens=None, query_start_loc=None, max_query_len=None,
               null_block_id=None, block_idx_last_scheduled_token=None,
               initial_state_idx=None, validate_data=None, out=None):
        seen.append(weight)
        return x
    module.causal_conv1d_fn, module.causal_conv1d_update = causal, update
    assert conv.apply_to_module(module)
    weight = torch.arange(32).reshape(4, 8)
    x, state = torch.zeros(8, 2), torch.zeros(1, 8, 4)
    module.causal_conv1d_fn(x, weight, conv_states=state)
    assert tuned.call_count == int(master)
    # Disabling the master after installation must also disable tuning.
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
    module.causal_conv1d_fn(x, weight, conv_states=state)
    module.causal_conv1d_update(x.T, state, weight)
    assert tuned.call_count == int(master)
    assert all(torch.equal(actual, weight.T) and actual.is_contiguous() for actual in seen)


@pytest.mark.parametrize('field', ['output', 'state'])
def test_audit_preserves_failure_and_captures_failed_head(monkeypatch, tmp_path, field):
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_AUDIT_CAPTURE', str(tmp_path))
    zero = torch.zeros(1)
    q = zero.expand(1, 8192, 16, 128)
    v = zero.expand(1, 8192, 32, 128)
    g = v[..., 0]
    cu = torch.tensor([0, 4096, 8192])
    if field == 'output':
        actual = v.clone()
        actual[0, 4400, 7, 0] = 1
        reference, result = (v, None), (actual, None)
    else:
        state = zero.expand(2, 32, 128, 128)
        actual = state.clone()
        actual[1, 7, 0, 0] = 1
        reference, result = (v, state), (v, actual)
    with pytest.raises(AssertionError) as error:
        ck._raise_audit_failure(field, actual.shape, 1., .5, q, q, v, g, g, None,
                                cu, reference, result)
    assert error.value.args == ((field, actual.shape, 1., .5),)
    sample = torch.load(tmp_path / 'failed_head_sequence.pt', weights_only=True)
    info = sample['metadata']
    assert (info['field'], info['sequence'], info['head']) == (field, 1, 7)
    if field == 'output':
        assert info['token'] == 4400 and sample['ck_output'][304, 0] == 1
        assert sample['native_state'] is sample['ck_state'] is None
    else:
        assert info['token'] is None and sample['ck_state'][0, 0] == 1
        assert sample['native_state'][0, 0] == 0


@pytest.fixture
def builder_cls():
    # Installation wraps the class method, so each case needs a fresh owner.
    class Builder:
        original = Mock(return_value=(object(), object()))

        def _build_chunk_metadata(self, prefill_query_start_loc, prefill_query_start_loc_cpu, device):
            return self.original(prefill_query_start_loc, prefill_query_start_loc_cpu, device)

    return Builder


def test_preserves_builder_result_and_refreshes_reused_tensor(builder_cls):
    assert ck._install_cpu_metadata(builder_cls, lambda: True)
    assert not ck._install_cpu_metadata(builder_cls, lambda: True)
    build = builder_cls()._build_chunk_metadata
    cpu = torch.tensor([0, 1, 65, 132], dtype=torch.int32)
    cu = torch.empty_like(cpu)
    returned = builder_cls.original.return_value
    assert build(cu, cpu, 'cpu') is returned
    first = ck._host_bounds(cu)
    assert first == (0, 1, 65, 132)
    cpu.copy_(torch.tensor([0, 64, 129, 2048]))
    assert first == (0, 1, 65, 132)
    assert build(cu, cpu, 'cpu') is returned
    assert ck._host_bounds(cu) == (0, 64, 129, 2048)
    assert builder_cls.original.call_count == 2


def test_mixed_decode_prefill_rebased_bounds(builder_cls):
    ck._install_cpu_metadata(builder_cls, lambda: True)
    starts = torch.tensor([0, 1, 2, 3, 640, 832], dtype=torch.int64)
    prefill = starts[3:] - 3
    cu = prefill.clone()
    builder_cls()._build_chunk_metadata(cu, prefill, 'cpu')
    assert ck._host_bounds(cu) == (0, 637, 829)


def test_reused_bounds_follow_runtime_policy_and_ck_availability(monkeypatch, builder_cls):
    rule, args, _ = fixture(monkeypatch, snapshot=True, builder=builder_cls)
    load = Mock(return_value=None)
    monkeypatch.setattr(ck, '_load_ck_kernels', load)
    cu = args[-1]
    cpu = torch.tensor([0, 8192], dtype=torch.int32)
    convert = Mock(wraps=cpu.tolist)
    monkeypatch.setattr(cpu, 'tolist', convert)
    builder = builder_cls()

    def build(master, provider, expected):
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', master)
        monkeypatch.setattr(backend, '_prefill_requested', provider)
        convert.reset_mock()
        builder.original.reset_mock()
        assert builder._build_chunk_metadata(cu, cpu, 'cuda') is builder.original.return_value
        builder.original.assert_called_once_with(cu, cpu, 'cuda')
        if expected is None:
            convert.assert_not_called()
            assert not hasattr(cu, ck._HOST_BOUNDS)
        else:
            convert.assert_called_once_with()
            assert getattr(cu, ck._HOST_BOUNDS) == expected

    build('1', backend.AITER, (0, 8192))
    build('0', backend.AITER, None)
    cpu[1] = 4096
    build('1', backend.TRITON, None)
    build('1', backend.AITER, (0, 4096))
    build('1', backend.BOLTOPS, None)
    cpu[1] = 8192
    build('1', backend.AITER, (0, 8192))
    load.assert_not_called()
    assert rule.forward_native(*args)[0] == 'native'
    load.assert_called_once_with()
    build('1', backend.AITER, None)


@pytest.mark.parametrize('snapshot,master', [(False, '1'), (True, '1'), (True, '0')])
def test_capture_skips_bounds_and_first_ck_lookup(monkeypatch, snapshot, master):
    rule, args, native = fixture(monkeypatch, (0, 4096, 8192), snapshot)
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    load = Mock(return_value=None)
    monkeypatch.setattr(ck, '_load_ck_kernels', load)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', master)
    cu = args[-1]
    for split in (4096, 2048):
        cu.values[1] = split
        assert rule.forward_native(*args)[0] == 'native'
        assert native.call_args.args[1] == (0, split, 8192)
    assert cu.copies == 0
    load.assert_not_called()

    # The final replay left a different split in the same device buffer.
    # Do not reuse the capture-time CPU snapshot when returning to eager.
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    assert rule.forward_native(*args)[0] == 'native'
    load.assert_called_once_with()
    assert not hasattr(cu, ck._HOST_BOUNDS)
    assert cu.copies == 1
    # A confirmed miss must bypass metadata even with a new batch.
    cu.values[1] = 6144
    assert rule.forward_native(*args)[0] == 'native'
    assert native.call_args.args[1] == (0, 6144, 8192)
    assert cu.copies == 1
    load.assert_called_once_with()


@torch.inference_mode()
def test_new_build_invalidates_only_aliases_even_on_error(monkeypatch, builder_cls):
    fixture(monkeypatch, snapshot=True, builder=builder_cls)
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    cu = torch.tensor([0, 4096, 8192], dtype=torch.int32)
    other = cu.clone()
    alias = cu.view_as(cu)
    build = builder_cls()._build_chunk_metadata
    build(cu, cu.clone(), cu.device)
    build(other, other.clone(), other.device)
    assert ck._host_bounds(cu) == (0, 4096, 8192)
    build(alias, alias.clone(), alias.device)
    assert ck._host_bounds(cu) is None
    assert ck._host_bounds(alias) == (0, 4096, 8192)
    builder_cls.original.side_effect = RuntimeError('build failed')
    with pytest.raises(RuntimeError, match='build failed'):
        build(cu, cu.clone(), cu.device)
    assert ck._host_bounds(alias) is None
    assert ck._host_bounds(other) == (0, 4096, 8192)


@pytest.mark.parametrize('grouped', [False, True])
@pytest.mark.parametrize('alias', [False, True])
@torch.inference_mode()
def test_replay_after_eager_rebuild_uses_live_split(monkeypatch, builder_cls, grouped, alias):
    rule, _, native = fixture(monkeypatch, snapshot=True, builder=builder_cls, grouped=grouped)
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    launches = []

    def kernel(q, k, v, g, beta, workspace, *, initial_state, cu_seqlens, **kwargs):
        if cu_seqlens is None:
            launches.append(q.shape[0])
        else:
            launches.extend(cu_seqlens.diff().tolist())
        return v, initial_state

    monkeypatch.setattr(ck, '_load_ck_kernels', lambda: (kernel, Mock()))
    cu = torch.tensor([0, 4096, 8192], dtype=torch.int32)
    view = cu.view_as(cu) if alias else cu
    x = torch.zeros(1, 8192, 1)
    state = torch.zeros(2, 1)

    def run(bounds):
        return rule.forward_native(x, x, x, x, x, state, True, bounds)

    builder = builder_cls()
    builder._build_chunk_metadata(cu, cu.clone(), cu.device)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    assert run(view)[0] == 'native'
    assert not launches

    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    cu[1] = 2048
    builder._build_chunk_metadata(cu, cu.clone(), cu.device)
    run(cu)
    assert launches == [2048, 6144]
    launches.clear()

    # Replay writes through the captured view, without a Python callback.
    view[1] = 6144
    run(cu)
    assert launches == [6144, 2048]
    launches.clear()
    view[1] = 8192
    assert run(cu)[0] == 'native'
    assert not launches and native.call_count == 2


@pytest.mark.parametrize('field', ['output', 'state'])
@pytest.mark.parametrize('invalid', [float('inf'), float('nan')])
@pytest.mark.parametrize('bad_reference', [False, True])
def test_audit_rejects_nonfinite_result_on_either_side(
        monkeypatch, field, invalid, bad_reference):
    capture = Mock()
    monkeypatch.setattr(ck, '_capture_failure', capture)
    actual = torch.zeros(3)
    expected = torch.zeros_like(actual)
    (expected if bad_reference else actual)[1] = invalid
    with pytest.raises(AssertionError, match=field):
        ck._audit_result(field, actual, expected)
    capture.assert_called_once_with(field)


@pytest.mark.parametrize('device,arch,eligible', [
    (0, 'gfx936:sramecc+', True), (0, 'gfx9360', False),
    (0, 'gfx938', False), (0, '', False), (1, 'gfx936', False),
])
def test_only_qualifies_current_gfx936_device(monkeypatch, device, arch, eligible):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q = torch.empty(1, 8192, 16, 128, device='cuda:0', dtype=torch.bfloat16)
        v = torch.empty(1, 8192, 32, 128, device='cuda:0', dtype=torch.bfloat16)
        g = torch.empty(1, 8192, 32, device='cuda:0', dtype=torch.float32)
        cu = torch.empty(3, dtype=torch.int32, device='cuda:0')
        props = SimpleNamespace(gcnArchName=arch) if arch else SimpleNamespace()
        monkeypatch.setattr(torch.cuda, 'current_device', lambda: device)
        monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: props)
        assert ck._supported(q, q, v, g, g, None, cu, False, None) is eligible


def test_packed_cu_snapshot_and_stream(monkeypatch):
    stream = SimpleNamespace(cuda_stream=1)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: stream)
    cu = torch.tensor([0, 4096, 8192], dtype=torch.int32)
    snapshot = tuple(cu.tolist())
    first = ck._packed_cu(cu, snapshot)
    assert first.dtype == torch.int64
    assert ck._packed_cu(cu, snapshot) is first
    assert ck._packed_cu(first, snapshot) is first
    stream.cuda_stream = 2
    second = ck._packed_cu(cu, snapshot)
    assert second is not first
    new_snapshot = tuple(cu.tolist())
    assert ck._packed_cu(cu, new_snapshot) is not second
    cu[1] = 1024
    assert ck._packed_cu(cu, tuple(cu.tolist())).tolist() == [0, 1024, 8192]
    assert first.tolist() == [0, 4096, 8192]


@pytest.mark.parametrize('packed', [False, True])
def test_grouped_prefill_offsets(packed):
    from vllm_hcu.patch.worker.op_opt._ck_gdn_grouped import grouped_prefill
    x = torch.empty(1, 8192, 1)
    cu = torch.tensor([0, 4096, 8192])
    kernel = Mock()
    grouped_prefill(x, x, x, x, x, None, cu.tolist(), kernel, {},
                    packed_cu=cu if packed else None)
    actual = kernel.call_args.kwargs['cu_seqlens']
    assert torch.equal(actual, cu)
    assert (actual is cu) == packed


@torch.inference_mode()
def test_packed_cu_invalidated_by_alias_rebuild(monkeypatch, builder_cls):
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_REUSE_METADATA', '1')
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: SimpleNamespace(cuda_stream=1))
    rule, _, _ = fixture(monkeypatch, snapshot=True, builder=builder_cls, grouped=True)
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    offsets = []

    def kernel(q, k, v, g, beta, workspace, *, initial_state, cu_seqlens, **kwargs):
        offsets.append(cu_seqlens)
        return v, initial_state

    monkeypatch.setattr(ck, '_load_ck_kernels', lambda: (kernel, Mock()))
    builder = builder_cls()
    cu = torch.tensor([0, 4096, 8192], dtype=torch.int32)
    x = torch.zeros(1, 8192, 1)
    state = torch.zeros(2, 1)
    builder._build_chunk_metadata(cu, cu.clone(), cu.device)
    for _ in range(2):
        rule.forward_native(x, x, x, x, x, state, True, cu)
    assert offsets[0] is offsets[1]

    alias = cu.view_as(cu)
    alias[1] = 1024
    builder._build_chunk_metadata(alias, alias.clone(), alias.device)
    assert ck._host_bounds(cu) is None
    rule.forward_native(x, x, x, x, x, state, True, cu)
    assert offsets[-1].tolist() == [0, 1024, 8192]
    assert offsets[0].tolist() == [0, 4096, 8192]
