# SPDX-License-Identifier: Apache-2.0
"""CPU publication contracts with a synthetic registry; no kernel claims."""
from concurrent.futures import ThreadPoolExecutor
import os
from threading import RLock
from types import SimpleNamespace

import pytest

from hcu_adapter.extensions import ExtensionCommitError, ExtensionContext
from hcu_vllm_das import slimquant_activation as activation

METHODS = (activation.METHOD, activation.W8_METHOD, 'slimquant_marlin')


@pytest.fixture
def registry(monkeypatch):
    state = dict(owners={}, calls=[], commit_failure=None)
    configs = {
        activation.METHOD: type('W4A8Config', (), {}),
        activation.W8_METHOD: type('W8A8Config', (), {}),
        'slimquant_marlin': type('MarlinConfig', (), {}),
    }

    def get(name):
        assert name in configs
        if name not in state['owners']:
            raise ValueError('unknown method')
        return state['owners'][name]

    def register(name):
        assert name in configs
        def publish(cls):
            state['calls'].append(name)
            state['owners'][name] = cls
            if state['commit_failure'] == name:
                raise RuntimeError('failure after registry write')
            return cls
        return publish

    public = SimpleNamespace(get_quantization_config=get,
                             register_quantization_config=register)

    def load(name):
        if name == 'hcu_vllm_das.quantization.deepseek_v3_fp8_policy':
            return SimpleNamespace(prepare=lambda: None, publish=lambda: None,
                                   check_health=lambda: None)
        if name == 'vllm.models.qwen4_exp.common.ngram_embedding':
            pytest.fail("format registration must not probe PLE")
        if name == 'hcu_vllm_das.slimquant':
            return SimpleNamespace(
                SlimQuantConfig=configs[activation.METHOD],
                SlimQuantW8A8Config=configs[activation.W8_METHOD],
                SlimQuantMarlinConfig=configs['slimquant_marlin'],
            )
        assert name == 'vllm.model_executor.layers.quantization'
        return public

    monkeypatch.setattr(activation, '_published', None)
    monkeypatch.setattr(activation, '_failure', False)
    monkeypatch.setattr(activation, '_activating', False)
    monkeypatch.setattr(activation, '_lock', RLock())
    monkeypatch.setattr(activation, 'import_module', load)
    return state, configs


def context(required=True):
    return ExtensionContext('0.1.0', '0.33.0', requested_capabilities=
                            {activation.CAPABILITY} if required else ())


@pytest.mark.parametrize('method', METHODS)
def test_foreign_owner_is_never_replaced(registry, method):
    state, _ = registry
    owner = object()
    state['owners'][method] = owner
    with pytest.raises(RuntimeError, match='another owner'):
        activation.activate(context())
    assert state['calls'] == []
    assert state['owners'] == {method: owner}


def test_concurrent_publication_is_idempotent(registry):
    state, configs = registry
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(activation.activate, [context()] * 8))
    activation.check_health()
    assert state['owners'] == configs and state['calls'] == list(configs)
    assert activation.extension_spec().check_health is activation.check_health


@pytest.mark.parametrize('method', METHODS)
def test_write_then_failure_permanently_refuses_reactivation(registry, method):
    state, configs = registry
    state['commit_failure'] = method
    with pytest.raises(ExtensionCommitError):
        activation.activate(context())
    state['commit_failure'] = None
    with pytest.raises(ExtensionCommitError):
        activation.activate(context())
    published = list(configs)[:list(configs).index(method) + 1]
    assert state['calls'] == published and not activation._activating
    assert state['owners'] == {name: configs[name] for name in published}


@pytest.mark.parametrize('method', METHODS)
def test_owner_drift_is_reported_without_republication(registry, method):
    state, configs = registry
    activation.activate(context())
    state['owners'][method] = object()
    with pytest.raises(ExtensionCommitError, match='owner changed'):
        activation.check_health()
    with pytest.raises(ExtensionCommitError):
        activation.activate(context())
    assert state['calls'] == list(configs)


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='requires actual CPU fork')
@pytest.mark.parametrize('in_flight', [False, True])
def test_fork_preserves_idle_publication_and_refuses_in_flight_child(registry, in_flight):
    import signal
    state, configs = registry
    activation.activate(context())
    activation._activating = in_flight
    pid = os.fork()
    if pid == 0:
        signal.alarm(3)
        try:
            activation.activate(context())
            activation.check_health()
        except ExtensionCommitError:
            os._exit(0 if in_flight else 2)
        except BaseException:
            os._exit(3)
        os._exit(4 if in_flight else 0)
    _, status = os.waitpid(pid, 0)
    activation._activating = False
    assert os.waitstatus_to_exitcode(status) == 0
    activation.check_health()
    assert state['owners'] == configs and state['calls'] == list(configs)


def test_adapter_discovery_registers_format_without_explicit_request_or_ple(registry):
    state, configs = registry
    spec = activation.extension_spec()
    spec.activate(context(False))
    assert state['owners'] == configs and state['calls'] == list(configs)
    assert spec.capabilities == {
        activation.CAPABILITY, 'hcu-slimquant-w8a8', 'hcu-slimquant-marlin',
    }
    spec.check_health()


@pytest.mark.parametrize(('extensions', 'capabilities'), [
    ({'minimax31_slimquant'}, set()),
    (set(), {'minimax31-slimquant'}),
    ({'kimi31_slimquant_exp'}, set()),
    (set(), {'kimi31-slimquant-preload-experimental'}),
])
def test_automatic_registration_leaves_explicit_specialists_in_charge(
    registry, extensions, capabilities,
):
    state, _ = registry
    selection = ExtensionContext(
        '0.5.22', '0.33.0',
        requested_extensions=extensions, requested_capabilities=capabilities,
    )
    with pytest.raises(RuntimeError, match='specialized SlimQuant'):
        activation.extension_spec().activate(selection)
    assert state['calls'] == [] and state['owners'] == {}
