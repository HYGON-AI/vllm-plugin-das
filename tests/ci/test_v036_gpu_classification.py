"""Hardware-only contracts must use pytest hardware selection, not filenames."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('_v036_gpu_classification', ROOT / 'tools/run_v036_ci.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class HardwareClassificationTests(unittest.TestCase):
    def test_deepseek_channel_fp8_runs_only_on_gfx938(self):
        name = 'tests/vllm036/gfx938/test_deepseek_v3_channel_fp8_hcu.py'
        self.assertIn(name, runner.test_files('device-gfx938'))
        self.assertNotIn(name, runner.test_files('device'))
        self.assertNotIn(name, runner.test_files('portable'))
        self.assertNotIn('tests/vllm036/test_deepseek_v3_channel_fp8_hcu.py',
                         runner.test_files('device'))

    def test_deepseek_v4_native_tests_stay_in_their_architecture_tier(self):
        for architecture, tier in (('gfx936', 'device'), ('gfx938', 'device-gfx938')):
            name = ('test_deepseek_v4_int8_bw1000_hcu.py' if architecture == 'gfx936'
                    else 'test_deepseek_v4_int8_hcu.py')
            path = f'tests/vllm036/{architecture}/{name}'
            with self.subTest(architecture=architecture):
                self.assertIn(path, runner.test_files(tier))
                for other in ('portable', *runner.DEVICE_TIERS):
                    if other != tier:
                        self.assertNotIn(path, runner.test_files(other))

    def test_hy4_dfly_gpu_modules_reach_gfx938(self):
        files = runner.test_files('device-gfx938')
        other = runner.test_files('device') + runner.test_files('portable')
        for name in ('fused_routing_padding', 'native_activation_hint',
                     'persistent_native_activation'):
            path = f'tests/vllm036/test_hy4_{name}_gpu.py'
            with self.subTest(path=path):
                self.assertEqual(files.count(path), 1)
                self.assertNotIn(path, other)

    def test_external_assets_require_explicit_inputs(self):
        for name, key in runner.EXTERNAL_INPUTS.items():
            tier = 'portable' if key == 'HY4_PD_PROXY_PATH' else 'device-gfx938'
            with self.subTest(name=name):
                self.assertNotIn(name, runner.selected_files(tier, {}))
                self.assertIn(name, runner.selected_files(tier, {key: '1'}))
                self.assertNotIn(name, runner.test_files('device'))
                if tier == 'device-gfx938':
                    self.assertNotIn(name, runner.test_files('portable'))

    def test_workspace_and_masked_experts_are_native_contracts(self):
        for name in ('test_hy4_prefill_workspace_gpu.py', 'test_minimax31_ll_gpu.py'):
            with self.subTest(name=name):
                path = ROOT / 'tests/vllm036' / name
                self.assertTrue(runner._has_hcu_contracts(path))
                self.assertIn(path.relative_to(ROOT).as_posix(), runner.test_files('device'))

    def test_boltops_isolated_before_collection_and_junit_is_complete(self):
        import tempfile
        from unittest.mock import patch
        from types import SimpleNamespace

        calls = []

        def execute(args, **kwargs):
            calls.append(args)
            report = Path(args[args.index('--junitxml') + 1])
            report.write_text('<testsuites><testsuite><testcase/></testsuite></testsuites>')
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as directory, patch.object(
                runner.subprocess, 'run', side_effect=execute):
            output = Path(directory) / 'device.xml'
            files = ['other.py', runner.FRESH_IMPORT_TEST]
            self.assertEqual(runner.run_pytest(files, ['-m', 'hcu'], {}, output, 'device'), 0)
            self.assertEqual(len(calls), 2)
            self.assertIn(files[1], calls[0])
            self.assertNotIn(files[0], calls[0])
            self.assertIn(files[0], calls[1])
            self.assertNotIn(files[1], calls[1])
            self.assertEqual(len(list(runner.ET.parse(output).iter('testcase'))), 2)

    def test_strict_result_gate_still_rejects_skips(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            xml = Path(directory) / 'result.xml'
            xml.write_text('<testsuite><testcase><skipped/></testcase></testsuite>')
            with self.assertRaises(ValueError):
                runner.validate_result(xml)


if __name__ == '__main__':
    unittest.main()
