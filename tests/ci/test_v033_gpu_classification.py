"""Hardware-only contracts must use pytest hardware selection, not filenames."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('_v033_gpu_classification', ROOT / 'tools/run_v033_ci.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class HardwareClassificationTests(unittest.TestCase):
    def test_workspace_and_masked_experts_are_native_contracts(self):
        for name in ('test_hy4_prefill_workspace_gpu.py', 'test_minimax31_ll_gpu.py'):
            with self.subTest(name=name):
                path = ROOT / 'tests/vllm033' / name
                self.assertTrue(runner._has_hcu_contracts(path))
                self.assertIn(path.relative_to(ROOT).as_posix(), runner.test_files('device'))

    def test_strict_result_gate_still_rejects_skips(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            xml = Path(directory) / 'result.xml'
            xml.write_text('<testsuite><testcase><skipped/></testcase></testsuite>')
            with self.assertRaises(ValueError):
                runner.validate_result(xml)


if __name__ == '__main__':
    unittest.main()
