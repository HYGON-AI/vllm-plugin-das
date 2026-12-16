# SPDX-License-Identifier: Apache-2.0
"""Check installed HiSparse and DFly ownership in fresh Adapter processes."""
import os
import subprocess
import sys

import pytest


@pytest.mark.hcu
@pytest.mark.parametrize('partner,capability', [
    ('das_hcu_hy4_dfly', 'hy4-dfly'),
    ('das_hcu_hyv4_flash_model', 'hyv4-flash-model'),
])
@pytest.mark.parametrize('by_name', [False, True])
def test_hisparse_after_dfly_publication(partner, capability, by_name):
    env = os.environ.copy()
    env.pop('HCU_VLLM_HY4_HISPARSE', None)
    env['HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS'] = (
        'das_hcu_hy4_hisparse,' + partner if by_name else '')
    env['HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES'] = (
        '' if by_name else 'hy4-hisparse,' + capability)
    subprocess.run([sys.executable, __file__, partner], env=env, check=True, timeout=120)


if __name__ == '__main__':
    from importlib.metadata import distribution

    from hcu_adapter.extensions import ExtensionContext, activate_extensions
    from hcu_vllm_das.models.hy_v4_flash import dfly_compat, hisparse_planner_compat

    def required(key):
        value = os.environ[key]
        return value.split(',') if value else []

    names = {'das_hcu_hy4_hisparse', sys.argv[1]}
    points = [point for point in distribution('hcu-vllm-das-plugin').entry_points
              if point.group == 'hcu_adapter.extensions' and point.name in names]
    context = ExtensionContext(
        '0.5.22', '0.33.0',
        requested_extensions=required('HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS'),
        requested_capabilities=required('HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES'))
    for _ in range(2):
        checks = []
        activate_extensions(context, entry_points=points,
                            health_check_sink=lambda report, check: checks.append(check))
        assert len(checks) == len(names)
        for check in checks:
            check()
        assert dfly_compat.install_compat() is False
        assert hisparse_planner_compat.install_compat() is False
