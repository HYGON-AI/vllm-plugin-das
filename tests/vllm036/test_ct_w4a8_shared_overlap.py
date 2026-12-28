# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for plugin-only shared scheduling with the existing LL ABI."""
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das import environment
from hcu_vllm_das.moe import ct_w4a8_overlap as overlap


@pytest.mark.parametrize('value,expected', [(None, 'aux'), ('off', 'off'),
    ('aux', 'aux'), ('dispatch', 'dispatch'), (' AUX ', 'aux')])
def test_effective_mode_and_compile_factor(monkeypatch, value, expected):
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    if value is None:
        monkeypatch.delenv('HCU_DSV41_LL_SHARED_OVERLAP', raising=False)
    else:
        monkeypatch.setenv('HCU_DSV41_LL_SHARED_OVERLAP', value)
    envs = NS(environment_variables={}, compile_factors=lambda: {})
    environment.register_compile_factors(envs)
    factor = envs.environment_variables['VLLM_HCU_DAS_SHARED_EXPERT_OVERLAP_MODE']
    assert factor() == overlap.shared_mode() == expected


@pytest.mark.parametrize('value', ['0', 'false', 'no', 'off', ' 0 ', 'NO'])
def test_master_off_exits_before_model_access(monkeypatch, value):
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', value)
    monkeypatch.setenv('HCU_DSV41_LL_SHARED_OVERLAP', 'aux')
    assert overlap.shared_mode() == 'off'
    overlap.bind_shared_overlap(object())


def test_invalid_mode_is_explicit(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('HCU_DSV41_LL_SHARED_OVERLAP', 'invalid')
    with pytest.raises(ValueError, match='off, dispatch or aux'):
        overlap.shared_mode()


@pytest.mark.parametrize('name', ['HCU_DSV41_LL_SHARED_OVERLAP', 'VLLM_HCU_DAS_SHARED_EXPERT_OVERLAP_MODE'])
def test_compile_factor_conflict_is_atomic(name):
    getter = lambda: 'other-owner'
    registry = {name: getter}
    with pytest.raises(RuntimeError, match='another owner'):
        environment.register_compile_factors(NS(environment_variables=registry,
                                                compile_factors=lambda: {}))
    assert registry == {name: getter}


@pytest.fixture
def scheduling(monkeypatch):
    from hcu_vllm_das.moe.ct_w4a8_prepare import HcuCTLLPrepareAndFinalize
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
    from vllm.v1.worker import ubatching

    monkeypatch.setenv('HCU_DSV41_LL_SHARED_OVERLAP', 'dispatch')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setattr(ubatching, 'dbo_enabled', lambda: False)
    calls = []
    main, aux = 'main', 'aux'
    sequence = iter(('ready', 'done'))

    class Event:
        def __init__(self):
            self.name = next(sequence)
        def record(self, stream):
            calls.append((self.name, 'record', stream))
        def wait(self, stream):
            calls.append((self.name, 'wait', stream))

    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device=None: main)

    @contextmanager
    def stream_scope(stream):
        calls.append(('enter', stream))
        yield

    monkeypatch.setattr(torch.cuda, 'stream', stream_scope)
    x = torch.ones(2, 5120, dtype=torch.bfloat16)

    def compute(hidden):
        calls.append('shared')
        return hidden * 3

    shared = NS(_hcu_ct_dispatch_branch=overlap.StreamBranch(aux), _layer=compute,
                _output=[None], _output_idx=0,
                _determine_shared_experts_order=lambda hidden: SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)
    prepare = object.__new__(HcuCTLLPrepareAndFinalize)
    kwargs = dict(hidden_states=x, shared_experts=shared, shared_experts_input=x)
    return NS(calls=calls, shared=shared, prepare=prepare, kwargs=kwargs,
              order=SharedExpertsOrder, main=main, aux=aux)


def test_dispatch_forks_before_receive_and_joins_before_publish(scheduling):
    s = scheduling
    def apply(**kwargs):
        forward = overlap.active_forward()
        assert forward.prepare is s.prepare
        assert kwargs['shared_experts'] is None
        s.calls.append('dispatch')
        forward.receive_after_shared_launch(lambda: s.calls.append('recv'))
        s.calls.extend(['routed', 'combine'])
        return 'routed-output'
    result = overlap.apply_ll_overlap(NS(apply=apply, prepare_finalize=s.prepare), s.kwargs)
    assert result == 'routed-output'
    assert s.calls == ['dispatch', ('ready', 'record', 'main'), ('enter', 'aux'),
        ('ready', 'wait', 'aux'), 'shared', ('done', 'record', 'aux'),
        'recv', 'routed', 'combine', ('done', 'wait', 'main')]
    torch.testing.assert_close(s.shared._output[0], s.kwargs['hidden_states'] * 3)
    assert s.kwargs['shared_experts'] is s.shared
    assert overlap.active_forward() is None


@pytest.mark.parametrize('mode', ['off', 'aux'])
def test_off_aux_preserve_native_kernel_arguments(scheduling, monkeypatch, mode):
    s = scheduling
    monkeypatch.setenv('HCU_DSV41_LL_SHARED_OVERLAP', mode)
    def apply(**kwargs):
        assert overlap.active_forward() is None
        assert kwargs['shared_experts'] is s.shared
        return 'native'
    assert overlap.apply_ll_overlap(NS(apply=apply), s.kwargs) == 'native'
    assert s.calls == []


@pytest.mark.parametrize('guard', ['no_branch', 'dbo', 'native_order', 'other_prepare'])
def test_dispatch_admission_preserves_native_path(scheduling, monkeypatch, guard):
    from vllm.v1.worker import ubatching
    s = scheduling
    if guard == 'no_branch':
        del s.shared._hcu_ct_dispatch_branch
    elif guard == 'dbo':
        monkeypatch.setattr(ubatching, 'dbo_enabled', lambda: True)
    elif guard == 'native_order':
        s.shared._determine_shared_experts_order = lambda _: s.order.NO_OVERLAP
    else:
        s.prepare = object()
    def apply(**kwargs):
        assert overlap.active_forward() is None
        assert kwargs['shared_experts'] is s.shared
        return 'native'
    assert overlap.apply_ll_overlap(NS(apply=apply, prepare_finalize=s.prepare), s.kwargs) == 'native'
    assert s.calls == []


@pytest.mark.parametrize('failure', ['shared', 'recv', 'routed'])
def test_error_drains_receive_joins_and_resets_context(scheduling, failure):
    s = scheduling
    def fail():
        raise RuntimeError(failure)
    if failure == 'shared':
        s.shared._layer = lambda hidden: fail()
    def apply(**kwargs):
        def recv():
            s.calls.append('recv')
            if failure == 'recv':
                fail()
        overlap.active_forward().receive_after_shared_launch(recv)
        if failure == 'routed':
            fail()
    with pytest.raises(RuntimeError, match=failure):
        overlap.apply_ll_overlap(NS(apply=apply, prepare_finalize=s.prepare), s.kwargs)
    assert s.calls.count('recv') == 1
    assert s.calls[-1] == ('done', 'wait', 'main')
    assert s.shared._output == [None]
    assert overlap.active_forward() is None


@pytest.mark.parametrize('failure', [
    'record', 'wait', 'wait+sync', 'routed+wait', 'shared+record+recv+sync', 'ready',
])
def test_dispatch_event_failure_drains_only_launched_work(scheduling, monkeypatch, failure):
    s = scheduling
    branch = s.shared._hcu_ct_dispatch_branch
    errors = failure.split('+')

    def step(name):
        s.calls.append(name)
        if name in errors:
            raise RuntimeError(name)

    class Stream(str):
        def synchronize(self):
            step('sync')

    def compute(x):
        step('shared')
        return x * 3

    def apply(**kwargs):
        overlap.active_forward().receive_after_shared_launch(lambda: step('recv'))
        step('routed')

    kernel = NS(apply=apply, prepare_finalize=s.prepare)
    monkeypatch.setattr(branch, 'stream', Stream('aux'))
    monkeypatch.setattr(s.shared, '_layer', compute)
    with monkeypatch.context() as mp:
        mp.setattr(branch.ready, 'wait', lambda _: step('ready'))
        mp.setattr(branch.done, 'record', lambda _: step('record'))
        mp.setattr(branch.done, 'wait', lambda _: step('wait'))
        with pytest.raises(RuntimeError) as caught:
            overlap.apply_ll_overlap(kernel, s.kwargs)
    assert caught.value.args == (errors[0],)
    assert s.calls.count('recv') == 1
    assert s.calls.count('sync') == int('ready' not in errors)
    if 'record' in errors:
        assert 'wait' not in s.calls
    if 'ready' not in errors:
        assert s.calls.index('recv') < s.calls.index('sync')
    for other in errors[1:]:
        assert any(other in note for note in caught.value.__notes__)
    assert s.shared._output == [None] and overlap.active_forward() is None

    # The same branch can launch and join the next forward.
    errors.clear()
    s.calls.clear()
    overlap.apply_ll_overlap(kernel, s.kwargs)
    assert s.calls.count('recv') == 1 and s.calls[-1] == ('done', 'wait', 'main')
    assert 'sync' not in s.calls
    assert torch.equal(s.shared._output[0], s.kwargs['hidden_states'] * 3)


def test_nested_scope_refuses_reentry_without_losing_outer(scheduling):
    s = scheduling
    outer = overlap.LLForward(s.prepare, s.main, None)
    inner = overlap.LLForward(s.prepare, s.main, None)
    with outer.scope():
        with pytest.raises(RuntimeError, match='non-reentrant'):
            with inner.scope():
                pytest.fail('nested scheduling must be refused')
        assert overlap.active_forward() is outer
    assert overlap.active_forward() is None


@pytest.mark.parametrize('native_order', ['NO_OVERLAP', 'MK_INTERNAL_OVERLAPPED', 'MULTI_STREAM_OVERLAPPED'])
@pytest.mark.parametrize('mode', ['off', 'aux', 'dispatch'])
def test_aux_changes_only_native_internal_order(scheduling, monkeypatch, native_order, mode):
    s = scheduling
    original = getattr(s.order, native_order)
    s.shared._determine_shared_experts_order = lambda _: original
    overlap._bind_aux_order(s.shared, s.order)
    monkeypatch.setenv('HCU_DSV41_LL_SHARED_OVERLAP', mode)
    actual = s.shared._determine_shared_experts_order(s.kwargs['hidden_states'])
    expected = (s.order.MULTI_STREAM_OVERLAPPED
                if mode == 'aux' and original == s.order.MK_INTERNAL_OVERLAPPED else original)
    assert actual is expected


def test_real_prepare_uses_legacy_receive_hook_without_new_deepep_api(scheduling, monkeypatch):
    from hcu_vllm_das.moe import ct_w4a8_prepare as prepare
    s = scheduling
    monkeypatch.setattr(prepare, 'dbo_current_ubatch_id', lambda: 0)
    class LegacyBuffer:
        # This intentionally has no pinned-layout, IPC-fast-path or SBO API.
        def low_latency_dispatch(self, a, ids, weights, capacity, experts, *,
                quant_type, quant_group_size, fp8_round_scale, async_finish, return_recv_hook):
            assert quant_type == 1 and quant_group_size == 0
            assert not fp8_round_scale and not async_finish and return_recv_hook
            s.calls.append('dispatch')
            q = torch.zeros((2, 4, 5120), dtype=torch.int8)
            scales = torch.ones((2, 4, 1), dtype=torch.float32)
            counts = torch.zeros(2, dtype=torch.int32)
            return (q, scales), counts, object(), None, lambda: s.calls.append('recv')
    owner = prepare.HcuCTLLPrepareAndFinalize(LegacyBuffer(), 2, 2)
    ids = torch.zeros((2, 1), dtype=torch.int64)
    weights = torch.ones((2, 1), dtype=torch.float32)
    quant = NS(quant_dtype=torch.int8, per_act_token_quant=True, block_shape=None)
    forward = overlap.LLForward(owner, s.main, (s.shared._hcu_ct_dispatch_branch, lambda: s.calls.append('shared')))
    with forward.scope():
        hook, receive = owner.prepare_async(s.kwargs['hidden_states'], weights, ids, 4, None, False, quant)
        assert s.calls == ['dispatch']
        hook()
        q, scale, meta, out_ids, out_weights = receive()
        assert q.shape == (2, 4, 5120) and scale.shape == (2, 4, 1)
        assert out_ids is out_weights is None
        assert meta.expert_num_tokens.dtype == torch.int32
    assert s.calls.index('shared') < s.calls.index('recv')
    assert s.calls[-1] == ('done', 'wait', 'main')


def test_actual_aot_hash_distinguishes_effective_overlap_modes(monkeypatch):
    import vllm.envs as envs
    from vllm.compilation.caching import aot_compile_hash_factors
    registry = dict(envs.environment_variables)
    monkeypatch.setattr(envs, 'environment_variables', registry)
    environment.register_compile_factors(envs)
    cfg = NS(compile_factors=lambda: {'model': 'shared-overlap-model-config'})
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    hashes = {}
    for mode in ('off', 'aux', 'dispatch'):
        monkeypatch.setenv('HCU_DSV41_LL_SHARED_OVERLAP', mode)
        hashes[mode] = aot_compile_hash_factors(cfg)
    assert hashes['off'] != hashes['aux']
    assert hashes['aux'] != hashes['dispatch']
    monkeypatch.delenv('HCU_DSV41_LL_SHARED_OVERLAP')
    monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS')
    assert aot_compile_hash_factors(cfg) == hashes['aux']
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
    monkeypatch.setenv('HCU_DSV41_LL_SHARED_OVERLAP', 'off')
    disabled = aot_compile_hash_factors(cfg)
    for mode in ('aux', 'dispatch'):
        monkeypatch.setenv('HCU_DSV41_LL_SHARED_OVERLAP', mode)
        assert aot_compile_hash_factors(cfg) == disabled


@pytest.mark.parametrize('guard', [None, 'ht', 'draft', 'dbo', 'no_stream', 'tp', 'reduce', 'sequence_parallel', 'no_runner', 'no_launch', 'no_wait'])
def test_model_binding_is_owned_guarded_and_idempotent(scheduling, monkeypatch, guard):
    from vllm.model_executor.layers.fused_moe.runner import moe_runner
    from vllm.models.deepseek_v4.amd import model as native_model
    from hcu_vllm_das.quantization import ct_w4a8_method
    s = scheduling
    monkeypatch.delenv('HCU_DSV41_LL_SHARED_OVERLAP')
    monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS')
    class Method:
        _backend = 'deepep_low_latency'
        moe = NS(num_experts=384)
    class Layer:
        def __init__(self):
            self.gate_up_proj = NS(tp_size=1)
            self.down_proj = NS(tp_size=1, reduce_results=False)
    class Runner:
        def _forward_impl(self):
            pass
    monkeypatch.setattr(moe_runner, 'MoERunner', Runner)
    monkeypatch.setattr(native_model, 'DeepseekV4MLP', Layer)
    monkeypatch.setattr(ct_w4a8_method, 'HcuCTW4A8MoEMethod', Method)
    monkeypatch.setattr(overlap, 'StreamBranch', lambda stream: NS(stream=stream))
    method, layer, runner = Method(), Layer(), Runner()
    shared = NS(enable_dbo=False, _stream='aux', _layer=layer,
                _determine_shared_experts_order=lambda _: s.order.MK_INTERNAL_OVERLAPPED,
                maybe_forward_async=lambda _: False, wait=lambda: None)
    runner.routed_experts = NS(quant_method=method)
    runner.shared_experts = shared
    if guard == 'ht':
        method._backend = 'deepep_high_throughput'
    elif guard == 'draft':
        method.moe = NS(num_experts=128)
    elif guard == 'dbo':
        shared.enable_dbo = True
    elif guard == 'no_stream':
        shared._stream = None
    elif guard == 'no_runner':
        runner._forward_impl = None
    elif guard == 'no_launch':
        shared.maybe_forward_async = None
    elif guard == 'no_wait':
        shared.wait = None
    elif guard == 'tp':
        layer.gate_up_proj.tp_size = 2
    elif guard == 'reduce':
        layer.down_proj.reduce_results = True
    elif guard == 'sequence_parallel':
        layer.shard_sequence_parallel = True
    model = NS(modules=lambda: iter([runner]))
    overlap.bind_shared_overlap(model)
    if guard:
        assert not hasattr(shared, '_hcu_ct_dispatch_branch')
        assert shared._determine_shared_experts_order(s.kwargs['hidden_states']) is s.order.MK_INTERNAL_OVERLAPPED
    else:
        branch = shared._hcu_ct_dispatch_branch
        determine = shared._determine_shared_experts_order
        assert determine(s.kwargs['hidden_states']) is s.order.MULTI_STREAM_OVERLAPPED
        overlap.bind_shared_overlap(model)
        assert shared._hcu_ct_dispatch_branch is branch
        assert shared._determine_shared_experts_order is determine


def test_default_aux_respects_core_token_threshold(scheduling, monkeypatch):
    import vllm.envs as envs

    s = scheduling
    monkeypatch.delenv('HCU_DSV41_LL_SHARED_OVERLAP')
    monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS')
    monkeypatch.setattr(envs, 'VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD', 2)
    s.shared._determine_shared_experts_order = lambda _: s.order.MK_INTERNAL_OVERLAPPED
    overlap._bind_aux_order(s.shared, s.order)
    determine = s.shared._determine_shared_experts_order
    assert determine(None) is s.order.MK_INTERNAL_OVERLAPPED
    assert determine(torch.empty(2, 1)) is s.order.MULTI_STREAM_OVERLAPPED
    assert determine(torch.empty(3, 1)) is s.order.MK_INTERNAL_OVERLAPPED
    monkeypatch.setenv('HCU_DSV41_LL_SHARED_OVERLAP', 'off')
    assert determine(torch.empty(2, 1)) is s.order.MK_INTERNAL_OVERLAPPED


@pytest.mark.parametrize('mode, master, expected', [
    ('off', None, 'off'), ('dispatch', None, 'dispatch'), (' AUX ', None, 'aux'),
    (None, None, 'aux'), ('dispatch', '0', 'off'),
])
def test_ray_dp_preserves_driver_mode(monkeypatch, mode, master, expected):
    import vllm.envs as envs
    from vllm.ray import ray_env

    key = 'HCU_DSV41_LL_SHARED_OVERLAP'
    registry = dict(envs.environment_variables)
    monkeypatch.setattr(envs, 'environment_variables', registry)
    monkeypatch.setattr(ray_env, 'RAY_NON_CARRY_OVER_ENV_VARS', set())
    monkeypatch.setattr(envs, 'VLLM_RAY_EXTRA_ENV_VARS_TO_COPY', '')
    monkeypatch.setattr(envs, 'VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY', '')
    environment.register_compile_factors(envs)
    driver = {}
    if mode is not None:
        driver[key] = mode
    if master is not None:
        driver['VLLM_HCU_USE_CUSTOM_OPS'] = master
    monkeypatch.setattr(environment.os, 'environ', driver)
    assert overlap.shared_mode() == expected
    selected = ray_env.get_env_vars_to_copy(destination='DPMoEEngineCoreActor')
    assert key not in ray_env.get_env_vars_to_copy(exclude_vars={key})
    actor = {name: driver[name] for name in selected if name in driver}
    monkeypatch.setattr(environment.os, 'environ', actor)
    assert overlap.shared_mode() == expected


@pytest.mark.parametrize('fail_at', [
    'shared', 'record', 'gate', 'router', 'expert', 'combine', 'occupied', 'no_launch',
    'cleanup_error', 'sync_error',
])
def test_aux_runner_can_retry_after_failure(monkeypatch, fail_at):
    from contextlib import nullcontext
    from vllm.model_executor.layers.fused_moe.runner import moe_runner, shared_experts
    from vllm.models.deepseek_v4.amd import model as native_model
    from hcu_vllm_das.quantization import ct_w4a8_method

    monkeypatch.delenv('HCU_DSV41_LL_SHARED_OVERLAP', raising=False)
    monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: nullcontext())
    monkeypatch.setattr(shared_experts, 'current_stream', lambda: 'main')
    monkeypatch.setattr(overlap, 'StreamBranch', lambda _: object())
    calls = []

    class Layer:
        gate_up_proj = NS(tp_size=1)
        down_proj = NS(tp_size=1, reduce_results=False)

        def __call__(self, x):
            calls.append('shared')
            out = 3 * x
            if fail_at in ('shared', 'sync_error'):
                raise ValueError('shared')
            return out

    class Method:
        _backend = 'deepep_low_latency'
        moe = NS(num_experts=384)
        is_monolithic = False
        topk_indices_dtype = torch.int64

    monkeypatch.setattr(native_model, 'DeepseekV4MLP', Layer)
    monkeypatch.setattr(ct_w4a8_method, 'HcuCTW4A8MoEMethod', Method)
    shared = shared_experts.SharedExperts.__new__(shared_experts.SharedExperts)
    torch.nn.Module.__init__(shared)
    shared._layer = Layer()
    shared.enable_dbo = False
    def synchronize():
        calls.append('sync')
        if fail_at == 'sync_error':
            raise RuntimeError('sync failed')

    shared._stream = NS(synchronize=synchronize)
    shared._output = [None, None]
    shared._input_ready_event = [NS(record=lambda _: None, wait=lambda _: None)]

    def record(_):
        if fail_at == 'record':
            raise ValueError('record')

    def wait(_):
        calls.append('wait')
        if fail_at == 'cleanup_error':
            raise RuntimeError('cleanup failed')

    shared._output_ready_event = [NS(record=record, wait=wait)]
    order = shared_experts.SharedExpertsOrder
    shared._determine_shared_experts_order = lambda _: (
        order.NO_OVERLAP if fail_at == 'no_launch' else order.MK_INTERNAL_OVERLAPPED)

    def step(name, result):
        if fail_at == name or (fail_at in ('no_launch', 'cleanup_error') and name == 'gate'):
            raise ValueError(name)
        return result

    runner = moe_runner.MoERunner.__new__(moe_runner.MoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_experts = NS(
        quant_method=Method(), _ensure_moe_quant_config_init=lambda: None,
        forward_modular=lambda **kw: step('expert', kw['x']),
    )
    runner._shared_experts = shared
    runner.gate = lambda x: step('gate', (x, None))
    runner._fse_fuse_gate = False
    runner.router = NS(select_experts=lambda **kw: step('router', (None, None)))
    runner._sequence_parallel_context = nullcontext
    runner._maybe_dispatch = lambda x, scores: (x, scores, None)
    runner._maybe_combine = lambda a, b: step('combine', (a, b))
    overlap.bind_shared_overlap(runner)
    x = torch.ones(2, 4)
    if fail_at == 'occupied':
        shared._output[0] = x
        with pytest.raises(AssertionError):
            runner._forward_impl(x, x, x)
        assert shared._output[0] is x and not calls
        shared._output[0] = None
    else:
        error = {'no_launch': 'gate', 'cleanup_error': 'gate', 'sync_error': 'shared'}.get(fail_at, fail_at)
        with pytest.raises(ValueError, match=error) as caught:
            runner._forward_impl(x, x, x)
        if fail_at == 'cleanup_error':
            assert 'cleanup failed' in caught.value.__notes__[0]
        if fail_at == 'sync_error':
            assert 'sync failed' in caught.value.__notes__[0]
        assert shared._output[0] is None
        if fail_at in ('shared', 'record', 'sync_error'):
            assert calls == ['shared', 'sync']
        elif fail_at == 'cleanup_error':
            assert calls == ['shared', 'wait', 'sync']
        else:
            assert calls == ([] if fail_at == 'no_launch' else ['shared', 'wait'])
    calls.clear()
    fail_at = None
    result, routed = runner._forward_impl(x, x, x)
    assert torch.equal(result, x * 3) and routed is x
    assert calls == ['shared', 'wait'] and shared._output[0] is None
