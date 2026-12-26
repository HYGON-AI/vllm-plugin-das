# SPDX-License-Identifier: Apache-2.0
"""Check installed HiSparse and DFly ownership in fresh Adapter processes."""
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize('partner,capability,trigger', [
    ('das_hcu_hy4_dfly', 'hy4-dfly', 'explicit'),
    ('das_hcu_hyv4_flash_model', 'hyv4-flash-model', 'explicit'),
    ('das_hcu_hyv4_flash_model', None, 'from_dict'),
    ('das_hcu_hyv4_flash_model', None, 'restore'),
    ('das_hcu_hyv4_flash_model', None, 'drift'),
])
@pytest.mark.parametrize('by_name', [False, True])
def test_hisparse_after_dfly_publication(partner, capability, trigger, by_name):
    env = os.environ.copy()
    env.pop('HCU_VLLM_HY4_HISPARSE', None)
    extensions = ['das_hcu_hy4_hisparse']
    capabilities = ['hy4-hisparse']
    if trigger == 'explicit':
        extensions.append(partner)
        capabilities.append(capability)
    env['HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS'] = ','.join(extensions) if by_name else ''
    env['HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES'] = '' if by_name else ','.join(capabilities)
    subprocess.run([sys.executable, __file__, partner, trigger], env=env, check=True, timeout=120)


if __name__ == '__main__':
    from importlib.metadata import distribution

    from hcu_adapter.extensions import ExtensionContext, activate_extensions
    from hcu_vllm_das.models.hy_v4_flash import dfly_compat, hisparse_planner_compat

    def required(key):
        value = os.environ[key]
        return value.split(',') if value else []

    def record_check(report, check):
        checks[report.entry_point_name] = check

    names = {'das_hcu_hy4_hisparse', sys.argv[1]}
    points = [point for point in distribution('hcu-vllm-das-plugin').entry_points
              if point.group == 'hcu_adapter.extensions' and point.name in names]
    context = ExtensionContext(
        '0.5.22', '0.36.0',
        requested_extensions=required('HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS'),
        requested_capabilities=required('HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES'))
    trigger = sys.argv[2]
    for attempt in range(2):
        checks = {}
        activate_extensions(context, entry_points=points, health_check_sink=record_check)
        assert checks.keys() == names
        if attempt == 0 and trigger != 'explicit':
            from hcu_vllm_das import hyv4_flash_model_activation as flash

            assert flash._publication is None
            if trigger == 'drift':
                from importlib import import_module

                check = checks['das_hcu_hy4_hisparse']
                check()
                spec_decode = import_module('vllm.v1.worker.gpu.spec_decode')
                spec_decode.init_speculator = spec_decode.init_speculator.__wrapped__
                with pytest.raises(RuntimeError, match='owner changed: init_speculator'):
                    check()
                assert flash._publication is None
                break
            from hcu_vllm_das.models.hy_v4_flash.configs import HYV4FlashConfig

            if trigger == 'from_dict':
                HYV4FlashConfig.from_dict({})
            else:
                import pickle
                pickle.loads(pickle.dumps(HYV4FlashConfig()))
            assert flash._publication is not None
        for check in checks.values():
            check()
        assert dfly_compat.install_compat() is False
        assert hisparse_planner_compat.install_compat() is False
