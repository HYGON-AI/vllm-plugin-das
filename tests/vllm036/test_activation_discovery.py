# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Discovery checks only the binder; provider contracts are activation-time."""

from hcu_vllm_das.adapter_api import adapter_module as _adapter_module
import subprocess
import sys

import pytest


@pytest.mark.parametrize('owner', ['dsv41_activation', 'ct_w4a8_activation'])
@pytest.mark.parametrize('missing_binder', [False, True])
def test_discovery_is_framework_free_and_names_missing_binder(owner, missing_binder):
    adapter_owner = ('ct_w4a8_registration' if owner == 'ct_w4a8_activation'
                     else 'dsv41_activation')
    code = f'''
import sys
sys.path[:0] = {list(sys.path)!r}
import importlib
import importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'vllm', 'torch', 'aiter', 'lightop', 'vllm_hcu'}}:
            raise AssertionError('discovery imported ' + fullname)
sys.meta_path.insert(0, Block())
from hcu_vllm_das._seams import AdapterContractError
from hcu_vllm_das.adapter_api import adapter_module, adapter_module_name
qualified_owner = adapter_module_name({adapter_owner!r})
if {missing_binder!r}:
    module = adapter_module({adapter_owner!r})
    del module.set_provider_binder
try:
    facade = importlib.import_module('hcu_vllm_das.{owner}')
except AdapterContractError as error:
    assert {missing_binder!r}, str(error)
    assert qualified_owner + '.set_provider_binder' in str(error)
else:
    assert not {missing_binder!r}, 'missing binder was accepted'
    assert facade.extension_spec().check_health is not None
assert not set(sys.modules).intersection({{'torch', 'vllm', 'aiter', 'lightop', 'vllm_hcu'}})
'''
    result = subprocess.run([sys.executable, '-S', '-B', '-c', code],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_full_provider_contract_is_still_checked_at_activation(monkeypatch):
    from hcu_vllm_das import _seams
    # Providers can now be imported inside the framework, but missing seams
    # must still refuse with their name before any provider is bound.
    dsv41_channel_fp8 = _adapter_module('dsv41_channel_fp8')
    monkeypatch.setattr(_seams, '_bound', set())
    monkeypatch.delattr(dsv41_channel_fp8, 'set_moe_provider')
    for bind in (_seams.bind_dsv41, _seams.bind_ct_w4a8):
        with pytest.raises(_seams.AdapterContractError, match='set_moe_provider'):
            bind()
    assert not _seams._bound


@pytest.mark.parametrize('owner', ['hy4_frontend', 'hy4_quant_activation', 'hy4_static_activation'])
def test_hy4_discovery_does_not_import_framework_or_vendor(owner):
    code = f'''
import sys, importlib, importlib.abc
sys.path[:0] = {list(sys.path)!r}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'vllm', 'torch', 'aiter', 'lightop', 'deepgemm', 'tokenizers'}}:
            raise AssertionError('discovery imported ' + fullname)
sys.meta_path.insert(0, Block())
module = importlib.import_module('hcu_vllm_das.{owner}')
assert callable(module.extension_spec().activate)
'''
    result = subprocess.run([sys.executable, '-S', '-B', '-c', code],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('requested', [
    {'requested_capabilities': {'hy4-hisparse'}},
    {'requested_extensions': {'das_hcu_hy4_hisparse'}},
])
@pytest.mark.parametrize("version", ["0.33.0", "0.36.0"])
def test_installed_hy4_hisparse_activation(monkeypatch, requested, version):
    from importlib.metadata import distribution

    from hcu_adapter.extensions import ExtensionContext, activate_extensions
    from hcu_adapter.kernels import hisparse
    from hcu_vllm_das import hy4_hisparse
    from hcu_vllm_das.models.hy_v4_flash import (
        dfly_compat, hisparse_config_compat, hisparse_planner_compat,
    )

    points = distribution('hcu-vllm-das-plugin').entry_points.select(
        group='hcu_adapter.extensions', name='das_hcu_hy4_hisparse')
    monkeypatch.setattr(hy4_hisparse, '_active', False)
    monkeypatch.setattr(hy4_hisparse, '_native', False)
    calls = []
    monkeypatch.setattr(hisparse, 'ensure_hisparse_ops', lambda: calls.append('ops'))
    monkeypatch.setattr(dfly_compat, 'install_compat', lambda: calls.append('dfly'))
    monkeypatch.setattr(hisparse_planner_compat, 'install_compat', lambda: calls.append('planner'))
    monkeypatch.setattr(hisparse_config_compat, 'install_compat', lambda: calls.append('config'))
    from hcu_vllm_das import hy4_native
    monkeypatch.setattr(hy4_native, 'activate', lambda: calls.append('native'))
    monkeypatch.setattr(hy4_native, 'check_health', lambda: calls.append('health'))
    context = ExtensionContext('0.5.22', version, **requested)
    activate_extensions(context, entry_points=points)
    if version == '0.36.0':
        assert calls[:2] == ['ops', 'native']
        assert set(calls[2:]) <= {'health'}
        hy4_hisparse.check_health()
        assert calls[-1] == 'health'
    else:
        assert calls == ['ops', 'dfly', 'planner', 'config']


def test_shared_planner_does_not_imply_explicit_hisparse_activation(monkeypatch):
    from hcu_adapter.extensions import ExtensionContext
    from hcu_adapter.kernels import hisparse
    from hcu_vllm_das import hy4_hisparse
    from hcu_vllm_das.models.hy_v4_flash import (
        dfly_compat, hisparse_config_compat, hisparse_planner_compat,
    )

    def fail_config():
        raise RuntimeError('config failed')

    monkeypatch.setattr(hy4_hisparse, '_active', False)
    monkeypatch.setattr(hy4_hisparse, '_native', False)
    monkeypatch.setattr(hisparse_planner_compat, '_state', object())
    monkeypatch.setattr(hisparse, 'ensure_hisparse_ops', lambda: None)
    monkeypatch.setattr(dfly_compat, 'install_compat', lambda: None)
    monkeypatch.setattr(hisparse_planner_compat, 'install_compat', lambda: None)
    monkeypatch.setattr(hisparse_config_compat, 'install_compat', fail_config)
    checks = []
    monkeypatch.setattr(dfly_compat, 'check_health', lambda: checks.append('dfly'))
    monkeypatch.setattr(hisparse_planner_compat, 'check_health', lambda: checks.append('planner'))
    monkeypatch.setattr(hisparse_config_compat, 'check_health', lambda: checks.append('config'))
    hy4_hisparse.activate(ExtensionContext('0.5.22', '0.33.0'))
    hy4_hisparse.check_health()
    assert checks == ['planner', 'config']
    checks.clear()
    with pytest.raises(RuntimeError, match='config failed'):
        hy4_hisparse.activate(ExtensionContext('0.5.22', '0.33.0',
                                              requested_capabilities={'hy4-hisparse'}))
    hy4_hisparse.check_health()
    assert checks == ['planner', 'config']


@pytest.mark.parametrize('registration_enabled', [True, False])
def test_hy4_capability_waits_for_ct_registration(monkeypatch, registration_enabled):
    """Use the real dispatcher and declared priorities; isolate registry I/O."""
    from dataclasses import replace
    from types import SimpleNamespace

    from hcu_adapter.extensions import (
        ExtensionContext, RequiredExtensionError, activate_extensions,
    )
    from hcu_vllm_das import hy4_quant_activation as hy4

    ct = _adapter_module('ct_w4a8_registration')
    calls = []

    def register(context):
        if not registration_enabled:
            raise RuntimeError('CT registration disabled')
        calls.append('registered')

    def health():
        if calls != ['registered']:
            raise RuntimeError('CT W4A8 registration is not active')

    monkeypatch.setattr(hy4, 'check_health', health)
    specs = {
        'ct': replace(ct.extension_spec(), activate=register),
        'hy4': hy4.extension_spec(),
    }
    # Reverse input order: sorting, rather than discovery order, must enforce
    # the dependency. Existing CT publication/kill tests cover its transaction.
    points = [SimpleNamespace(name=n, load=lambda n=n: lambda: specs[n])
              for n in ('hy4', 'ct')]
    context = ExtensionContext('0.5.22', '0.36.0',
        requested_capabilities=frozenset({'hy4-ct-w4a8'}))
    if registration_enabled:
        reports = activate_extensions(context, entry_points=points)
        assert all(report.status.value == 'active' for report in reports)
    else:
        with pytest.raises(RequiredExtensionError, match='hy4-ct-w4a8'):
            activate_extensions(context, entry_points=points)


@pytest.mark.parametrize('mixed,fp8', [(True, False), (False, True), (True, True), (False, False)])
def test_ct_binding_keeps_optional_v4_configs_and_shared_pool(monkeypatch, mixed, fp8):
    from importlib import util
    from types import SimpleNamespace
    from hcu_vllm_das import _seams

    providers, pool, base = {}, [], []
    registration = SimpleNamespace(
        set_config_provider=base.append,
        set_additional_config_provider=lambda name, factory: providers.setdefault(name, factory),
    )
    monkeypatch.setattr(_seams, '_bound', set())
    monkeypatch.setattr(_seams, '_bindings', lambda: {'ct_w4a8_registration': registration})
    monkeypatch.setattr(_seams, 'require_adapter_seams', lambda: None)
    monkeypatch.setattr(_seams, '_bind_dsv41_megamoe_forward_pool', lambda: pool.append('shared'))
    availability = {'hcu_vllm_das.quantization.dsv4_slimquant': mixed,
                    'hcu_vllm_das.quantization.dsv4_channel_fp8': fp8}
    monkeypatch.setattr(util, 'find_spec', lambda name: object() if availability[name] else None)
    _seams.bind_ct_w4a8()
    _seams.bind_ct_w4a8()
    assert base == [_seams._ct_w4a8_config_provider]
    assert pool == ['shared']
    expected = {'hcu_channel_w4a8', 'hcu_hy4_ct_w4a8', 'hcu_hy4_channel_fp8', 'hcu_glm5next_pd_channel_fp8'}
    assert providers['hcu_glm5next_pd_channel_fp8'] is _seams._glm5next_pd_provider
    if mixed:
        expected.add('hcu_dsv4_slimquant_w4a8')
    if fp8:
        expected.add('hcu_dsv4_channel_fp8')
    assert set(providers) == expected
    assert all(callable(factory) for factory in providers.values())


@pytest.mark.parametrize('quant', ['ct_w4a8', 'channel_fp8'])
@pytest.mark.parametrize('master,child,enabled', [
    (None, None, False), ('1', None, False), (None, '1', True), ('1', '1', True),
    ('1', '0', False), ('0', '1', False), ('off', 'invalid', False),
])
def test_megamoe_pool_rollback_preserves_explicit_providers(monkeypatch, quant, master, child, enabled):
    from unittest.mock import Mock
    from hcu_adapter.bridges import vllm_model_load
    from hcu_vllm_das import _seams

    for key, value in (('VLLM_HCU_USE_CUSTOM_OPS', master),
                       ('VLLM_HCU_DSV41_MEGAMOE_FORWARD_POOL', child)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    modules = {name: Mock() for name in _seams._SEAM_MODULES}
    modules['ct_w4a8_registration'].set_additional_config_provider = None
    monkeypatch.setattr(_seams, '_bound', set())
    monkeypatch.setattr(_seams, '_seam_modules', lambda: modules)
    register = Mock()
    monkeypatch.setattr(vllm_model_load, 'register_post_model_load', register)

    if quant == 'ct_w4a8':
        _seams.bind_ct_w4a8()
        modules['ct_w4a8_registration'].set_config_provider.assert_called_once_with(
            _seams._ct_w4a8_config_provider)
    else:
        _seams.bind_dsv41()
        modules['dsv41_channel_fp8'].set_moe_provider.assert_called_once_with(_seams._moe_provider)
    if enabled:
        from hcu_vllm_das.moe.dsv41_forward_pool import configure_forward_pool

        register.assert_called_once_with('dsv41-megamoe.forward-pool', configure_forward_pool)
    else:
        register.assert_not_called()
