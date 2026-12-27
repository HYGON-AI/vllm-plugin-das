"""Stdlib-only contracts for files containing CPU and HCU cases together."""
import importlib.util
import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    'v036_mixed_tier_runner', ROOT / 'tools/run_v036_ci.py')
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


class MixedTierContracts(unittest.TestCase):
    def test_hcu_named_modules_declare_hardware_marker(self):
        for path in sorted((ROOT / 'tests/vllm036').glob('*_hcu.py')):
            tree = ast.parse(path.read_text())
            values = [node.value for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'pytestmark'
                              for target in node.targets)]
            with self.subTest(module=path.name):
                self.assertTrue(any(
                    isinstance(node, ast.Attribute) and ast.unparse(node) == 'pytest.mark.hcu'
                    for value in values for node in ast.walk(value)))

    def test_both_tiers_discover_a_mixed_test_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tests = root / 'tests/vllm036'
            tests.mkdir(parents=True)
            (tests / 'test_mixed.py').write_text(
                'def test_cpu(): pass\n\n@pytest.mark.hcu\ndef test_device(): pass\n')
            (tests / 'test_native_hcu.py').write_text('pytestmark = pytest.mark.hcu\n')
            (tests / 'test_cpu_only.py').write_text('import sys\nsys.path.insert(0, "/source")\n')
            with patch.object(RUNNER, 'ROOT', root):
                for tier in ('portable', 'device'):
                    self.assertIn('tests/vllm036/test_mixed.py', RUNNER.test_files(tier))
                self.assertNotIn('tests/vllm036/test_cpu_only.py', RUNNER.test_files('device'))

    def run_tier(self, tier):
        def execute(command, **kwargs):
            path = Path(command[command.index('--junitxml') + 1])
            path.with_suffix('.json').write_text('[["tests.vllm036.test_mixed", "test_case"]]')
            path.write_text('<testsuite><testcase classname="tests.vllm036.test_mixed" '
                            'name="test_case"/></testsuite>')
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(sys, 'argv', ['run_v036_ci.py', '--tier', tier,
                                        '--junit', str(Path(directory) / 'report.xml')]), \
             patch.object(RUNNER, '_visible_arches', return_value=[RUNNER.DEVICE_ARCH.get(tier)]) as visible, \
             patch.object(RUNNER, 'test_files', return_value=['tests/vllm036/test_mixed.py']), \
             patch.object(RUNNER, '_check_portable_inputs'), \
             patch.object(RUNNER, '_installed_vllm', return_value=('0.36.0', '/installed')), \
             patch.object(RUNNER, '_vllm_release', return_value=(0, 36, 0)), \
             patch.object(RUNNER, '_install_plugin'), \
             patch.object(RUNNER, '_run_public_selector_cases'), \
             patch.object(RUNNER.subprocess, 'run', side_effect=execute) as run:
            self.assertEqual(RUNNER.main(), 0)
            self.assertEqual(visible.call_count, int(tier in RUNNER.DEVICE_ARCH))
            return next(call for call in run.call_args_list if 'pytest' in call.args[0])

    def test_portable_filters_device_markers_in_mixed_files(self):
        call = self.run_tier('portable')
        command = call.args[0]
        self.assertIn('-m', command[4:])
        self.assertEqual(command[command.index('-m', 4) + 1], 'not hcu')

    def test_cpu_tiers_hide_devices_without_disabling_upstream_triton_imports(self):
        # Core treats an empty mask as a deferred driver environment. '-1'
        # instead disables Triton and erases JIT metadata needed by audits.
        with patch.dict(os.environ, {'VLLM_TARGET_ROOT': '/source'}):
            for tier in ('source', 'portable'):
                environment = self.run_tier(tier).kwargs['env']
                with self.subTest(tier=tier):
                    self.assertEqual(environment['HCU_ADAPTER_HOST'], 'none')
                    for name in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES',
                                 'CUDA_VISIBLE_DEVICES'):
                        self.assertEqual(environment[name], '')

    def test_device_filters_hcu_and_enables_slimquant_opt_in(self):
        call = self.run_tier('device')
        command = call.args[0]
        self.assertIn('-m', command[4:])
        self.assertEqual(command[command.index('-m', 4) + 1], 'hcu and not gfx938')
        self.assertEqual(call.kwargs['env'].get('HCU_SLIMQUANT_LIVE'), '1')

    def test_gfx938_mixed_contracts_stay_collected(self):
        command = self.run_tier('device-gfx938').args[0]
        self.assertEqual(command[command.index('-m', 4) + 1], 'hcu and not kv_e5m2')
        for tier in ('portable', 'device-gfx938'):
            files = RUNNER.test_files(tier)
            for name in ('minimax31_online_markov', 'dsv4_decode', 'dsv4_prefill',
                         'hy4_dfly_synthetic_config'):
                self.assertEqual(files.count(f'tests/vllm036/test_{name}.py'), 1)

    def test_flash_writer_only_excludes_e5m2_cases_on_gfx938(self):
        path = ROOT / 'tests/vllm036/test_flash_attention_hcu.py'
        methods = [node for node in ast.parse(path.read_text(encoding='utf-8')).body
                   if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')]
        marked = {node.name for node in methods
                  if any(ast.unparse(d) == 'pytest.mark.kv_e5m2' for d in node.decorator_list)}
        self.assertTrue(marked)
        self.assertEqual(marked, {node.name for node in methods if 'e5m2' in node.name})

    def test_architecture_markers_do_not_orphan_mixed_cases(self):
        gfx938 = set(RUNNER.test_files('device-gfx938'))
        for path in (ROOT / 'tests/vllm036').glob('test_*.py'):
            source = path.read_text(encoding='utf-8')
            if 'pytest.mark.gfx938' not in source:
                continue
            self.assertIn(path.relative_to(ROOT).as_posix(), gfx938)
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    marks = {ast.unparse(d) for d in node.decorator_list}
                    if 'pytest.mark.gfx938' in marks:
                        self.assertIn('pytest.mark.hcu', marks, node.name)

    def test_installed_tiers_require_record_origin_guard(self):
        for tier in ('portable', 'device'):
            self.assertEqual(self.run_tier(tier).kwargs['env'].get(
                'HCU_V036_VERIFY_INSTALLED'), '1')

    def test_source_discards_inherited_installed_guard(self):
        with patch.dict(os.environ, {'HCU_V036_VERIFY_INSTALLED': '1',
                                     'VLLM_TARGET_ROOT': '/source'}):
            self.assertEqual(self.run_tier('source').kwargs['env'].get(
                'HCU_V036_VERIFY_INSTALLED'), '0')


class ConcurrentTiers(unittest.TestCase):
    def test_single_install_isolated_masks_both_results_required(self):
        from threading import Barrier

        for failed in ('device', 'portable', None):
            with self.subTest(failed=failed):
                together = Barrier(2, timeout=10)
                calls = {}

                def run(files, markers, env, report, tier):
                    calls[tier] = (list(files), markers, env, report.name)
                    together.wait()
                    return int(tier == failed)

                with patch.object(sys, 'argv', [
                        'run_v036_ci.py', '--tier', 'device', '--junit', 'gpu.xml',
                        '--parallel-portable-junit', 'cpu.xml']), patch.dict(
                            os.environ, {'HIP_VISIBLE_DEVICES': '3'}, clear=True), patch.object(
                            RUNNER, 'selected_files', side_effect=lambda tier, _: [tier]), patch.object(
                            RUNNER, '_check_portable_inputs'), patch.object(
                            RUNNER, '_visible_arches', return_value=['gfx936']), patch.object(
                            RUNNER, '_installed_vllm', return_value=('0.36.0', '/installed')), patch.object(
                            RUNNER, '_install_plugin') as install, patch.object(
                            RUNNER, '_run_public_selector_cases') as selectors, patch.object(
                            RUNNER, 'run_pytest', side_effect=run):
                    self.assertEqual(RUNNER.main(), int(bool(failed)))
                install.assert_called_once()
                selectors.assert_called_once()
                self.assertEqual(calls['portable'][3], 'cpu.xml')
                self.assertEqual(calls['device'][3], 'gpu.xml')
                cpu, gpu = calls['portable'][2], calls['device'][2]
                self.assertEqual(cpu['VLLM_TARGET_ROOT'], '/installed')
                self.assertEqual(cpu['HIP_VISIBLE_DEVICES'], '')
                self.assertEqual(gpu['HIP_VISIBLE_DEVICES'], '3')
                self.assertNotIn('HCU_VLLM036_AITER_INT8_LIVE', cpu)
                self.assertEqual(gpu['HCU_VLLM036_AITER_INT8_LIVE'], '1')
                self.assertEqual(calls['portable'][1], ['-m', 'not hcu'])
                self.assertEqual(calls['device'][1], ['-m', 'hcu and not gfx938'])


if __name__ == '__main__':
    unittest.main()
