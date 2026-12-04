# SPDX-License-Identifier: Apache-2.0
"""CPU publication contracts with a synthetic registry; no kernel claims."""
from concurrent.futures import ThreadPoolExecutor
import os
from threading import RLock
from types import SimpleNamespace

import pytest

from hcu_adapter.extensions import ExtensionCommitError, ExtensionContext
from hcu_vllm_das import slimquant_activation as activation


@pytest.fixture
def registry(monkeypatch):
    state = dict(owner=None, w8_owner=None, calls=0, commit_failure=False)
    config = type('FormatConfig', (), {})
    w8_config = type('W8FormatConfig', (), {})

    def get(name):
        assert name in (activation.METHOD, activation.W8_METHOD)
        owner = state['owner' if name == activation.METHOD else 'w8_owner']
        if owner is None:
            raise ValueError('unknown method')
        return owner

    def register(name):
        assert name in (activation.METHOD, activation.W8_METHOD)
        def publish(cls):
            state['calls'] += 1
            state['owner' if name == activation.METHOD else 'w8_owner'] = cls
            if state['commit_failure']:
                raise RuntimeError('failure after registry write')
            return cls
        return publish

    public = SimpleNamespace(get_quantization_config=get,
                             register_quantization_config=register)

    def load(name):
        if name == 'vllm.models.qwen4_exp.common.ngram_embedding':
            pytest.fail("format registration must not probe PLE")
        if name == 'hcu_vllm_das.slimquant':
            return SimpleNamespace(SlimQuantConfig=config, SlimQuantW8A8Config=w8_config)
        assert name == 'vllm.model_executor.layers.quantization'
        return public

    monkeypatch.setattr(activation, '_published', None)
    monkeypatch.setattr(activation, '_failure', False)
    monkeypatch.setattr(activation, '_activating', False)
    monkeypatch.setattr(activation, '_lock', RLock())
    monkeypatch.setattr(activation, 'import_module', load)
    return state, config


def context(required=True):
    return ExtensionContext('0.1.0', '0.33.0', requested_capabilities=
                            {activation.CAPABILITY} if required else ())


def test_foreign_owner_is_never_replaced(registry):
    state, _ = registry
    state['owner'] = object()
    with pytest.raises(RuntimeError, match='another owner'):
        activation.activate(context())
    assert state['calls'] == 0


def test_concurrent_publication_is_idempotent(registry):
    state, config = registry
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(activation.activate, [context()] * 8))
    activation.check_health()
    assert state['owner'] is config and state['calls'] == 2
    assert activation.extension_spec().check_health is activation.check_health


def test_write_then_failure_permanently_refuses_reactivation(registry):
    state, _ = registry
    state['commit_failure'] = True
    with pytest.raises(ExtensionCommitError):
        activation.activate(context())
    state['commit_failure'] = False
    with pytest.raises(ExtensionCommitError):
        activation.activate(context())
    assert state['calls'] == 1 and not activation._activating


def test_owner_drift_is_reported_without_republication(registry):
    state, _ = registry
    activation.activate(context())
    state['owner'] = object()
    with pytest.raises(ExtensionCommitError, match='owner changed'):
        activation.check_health()
    with pytest.raises(ExtensionCommitError):
        activation.activate(context())
    assert state['calls'] == 2


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='requires actual CPU fork')
@pytest.mark.parametrize('in_flight', [False, True])
def test_fork_preserves_idle_publication_and_refuses_in_flight_child(registry, in_flight):
    import signal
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


def test_adapter_discovery_registers_format_without_explicit_request_or_ple(registry):
    state, config = registry
    spec = activation.extension_spec()
    spec.activate(context(False))
    assert state['owner'] is config and state['calls'] == 2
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
    assert state['calls'] == 0 and state['owner'] is None


def test_w8_foreign_owner_prevents_any_publication(registry):
    state, _ = registry
    state['w8_owner'] = object()
    with pytest.raises(RuntimeError, match='another owner'):
        activation.activate(context())
    assert state['calls'] == 0 and state['owner'] is None


def test_w8_owner_drift_is_reported(registry):
    state, _ = registry
    activation.activate(context())
    state['w8_owner'] = object()
    with pytest.raises(ExtensionCommitError, match='owner changed'):
        activation.check_health()
    assert state['calls'] == 2
