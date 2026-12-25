"""CPU control-flow regressions: real policy/wrapper, no accelerator context."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import _ck_gdn_prefill as ck
from vllm_hcu.patch.worker.op_opt import _gdn_backend as backend


class Descriptor:
    def __init__(self, shape):
        self.shape = shape

    def __getitem__(self, index):
        return Descriptor(self.shape[1:])

    def unsqueeze(self, axis):
        return Descriptor((1,) + self.shape)


class Bounds:
    def __init__(self, values):
        self.values = list(values)
        self.copies = 0

    def numel(self):
        return len(self.values)

    def cpu(self):
        self.copies += 1
        return self

    def tolist(self):
        return list(self.values)


def fixture(monkeypatch, boundaries=(0, 8192), snapshot=False, builder=None):
    import vllm.logger
    monkeypatch.setattr(vllm.logger, 'init_logger', lambda name: SimpleNamespace(
        info_once=Mock(), warning_once=Mock(), info=Mock()))
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_PREFILL', '1')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_CPU_METADATA', '0')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_AUDIT', '0')
    monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_GROUPED', '0')
    monkeypatch.setattr(backend, '_prefill_requested', None)
    original = Mock()

    class Rule:
        def forward_native(self, q, k, v, g, beta, initial_state, output_final_state,
                           cu_seqlens=None, chunk_indices=None, chunk_offsets=None,
                           use_qk_l2norm_in_kernel=True, core_attn_out=None):
            original(initial_state, tuple(cu_seqlens.values), output_final_state)
            return 'native', initial_state.clone() if initial_state is not None else None

    monkeypatch.setattr(ck, '_supported', lambda *a: True)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    if snapshot:
        monkeypatch.setenv('VLLM_HCU_QWEN_CK_GDN_CPU_METADATA', '1')
        if builder is None:
            monkeypatch.setattr(ck, '_install_cpu_metadata', Mock())
        import sys
        monkeypatch.setitem(sys.modules, 'vllm.v1.attention.backends.gdn_attn',
                            SimpleNamespace(GDNAttentionMetadataBuilder=builder or object))
    assert ck.install(SimpleNamespace(ChunkGatedDeltaRule=Rule))
    cu = Bounds(boundaries)
    if snapshot:
        setattr(cu, ck._HOST_BOUNDS, tuple(boundaries))
    state = torch.arange((len(boundaries) - 1) * 2, dtype=torch.float32).reshape(-1, 2)
    args = (Descriptor((1, 8192, 16, 128)), Descriptor((1, 8192, 16, 128)),
            Descriptor((1, 8192, 32, 128)), Descriptor((1, 8192, 32)),
            Descriptor((1, 8192, 32)), state, True, cu)
    return Rule(), args, original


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
    import sys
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


def test_reused_bounds_follow_runtime_policy_and_ck_availability(monkeypatch):
    returned = object()
    original = Mock(return_value=returned)

    class Builder:
        def _build_chunk_metadata(self, prefill_query_start_loc, prefill_query_start_loc_cpu, device):
            return original(prefill_query_start_loc, prefill_query_start_loc_cpu, device)

    rule, args, _ = fixture(monkeypatch, snapshot=True, builder=Builder)
    load = Mock(return_value=None)
    monkeypatch.setattr(ck, '_load_ck_kernels', load)
    cu = args[-1]
    cpu = torch.tensor([0, 8192], dtype=torch.int32)
    convert = Mock(wraps=cpu.tolist)
    monkeypatch.setattr(cpu, 'tolist', convert)
    builder = Builder()

    def build(master, provider, expected):
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', master)
        monkeypatch.setattr(backend, '_prefill_requested', provider)
        convert.reset_mock()
        original.reset_mock()
        assert builder._build_chunk_metadata(cu, cpu, 'cuda') is returned
        original.assert_called_once_with(cu, cpu, 'cuda')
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


@pytest.mark.parametrize('snapshot', [False, True])
def test_capture_skips_bounds_and_first_ck_lookup(monkeypatch, snapshot):
    rule, args, native = fixture(monkeypatch, (0, 4096, 8192), snapshot)
    monkeypatch.setattr(backend, '_prefill_requested', backend.AITER)
    load = Mock(return_value=None)
    monkeypatch.setattr(ck, '_load_ck_kernels', load)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    cu = args[-1]
    for split in (4096, 2048):
        cu.values[1] = split
        assert rule.forward_native(*args)[0] == 'native'
        assert native.call_args.args[1] == (0, split, 8192)
    assert cu.copies == 0
    load.assert_not_called()

    # Capture must not mark the optional backend unavailable for eager calls.
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    cu.values[1] = 4096
    assert rule.forward_native(*args)[0] == 'native'
    load.assert_called_once_with()
