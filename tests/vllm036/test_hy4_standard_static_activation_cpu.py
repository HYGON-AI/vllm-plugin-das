"""Joint static/DFly publication requires the explicit standard VL PCP owners."""
from types import SimpleNamespace as NS

import pytest

from hcu_adapter.extensions import ExtensionContext, ExtensionSpec, activate_extensions
from hcu_vllm_das import hy4_dfly_activation as owner


@pytest.fixture
def installation(monkeypatch):
    from hcu_vllm_das import hy4_native
    from hcu_vllm_das.models.hy_v4_flash import dfly_compat

    monkeypatch.setattr(owner, '_active', False)
    monkeypatch.setattr(owner, '_native', False)
    calls = []
    monkeypatch.setattr(hy4_native, 'activate', lambda: calls.append('native'))
    monkeypatch.setattr(hy4_native, 'check_health', lambda: None)
    monkeypatch.setattr(dfly_compat, 'install_compat', lambda: calls.append('install'))
    monkeypatch.setattr(dfly_compat, 'check_health', lambda: None)
    return calls


@pytest.mark.parametrize('entry_points', [False, True])
def test_public_loader_admits_explicit_standard_static_pcp_dfly(entry_points, installation):
    caps = {'hy4-dfly', 'hy4-static-eplb', 'hy4-vl', 'hy4-pcp-dfly'}
    names = {'das_hcu_hy4_dfly', 'das_hcu_hy4_static', 'das_hcu_hy4_vl', 'das_hcu_hy4_pcp_dfly'}
    context = ExtensionContext('0.5.22', '0.36.0',
        requested_capabilities=frozenset() if entry_points else frozenset(caps),
        requested_extensions=frozenset(names) if entry_points else frozenset())
    points = [NS(name='das_hcu_hy4_dfly', load=lambda: owner.extension_spec)]
    for name, cap in [('das_hcu_hy4_static', 'hy4-static-eplb'),
                      ('das_hcu_hy4_vl', 'hy4-vl'),
                      ('das_hcu_hy4_pcp_dfly', 'hy4-pcp-dfly')]:
        # Only publication prerequisites are doubled; the real public loader
        # and DFly selection/health code run. Their owners have separate tests.
        spec = ExtensionSpec(name=name, api_version=1, priority=100,
            capabilities=frozenset({cap}), activate=lambda context: None)
        points.append(NS(name=name, load=lambda spec=spec: lambda: spec))
    activate_extensions(context, entry_points=points)
    assert installation == ['native']
    assert owner._native is True
    assert owner._active is True


@pytest.mark.parametrize('missing', ['hy4-vl', 'hy4-pcp-dfly'])
def test_joint_static_dfly_does_not_admit_unpaired_legacy_owner(missing, installation):
    caps = {'hy4-dfly', 'hy4-static-eplb', 'hy4-vl', 'hy4-pcp-dfly'} - {missing}
    with pytest.raises(ValueError, match='static|VL|PCP'):
        owner.activate(ExtensionContext('0.5.22', '0.36.0',
            requested_capabilities=frozenset(caps)))
    assert not installation
