"""Portable preflight must work in a source archive without a Git executable."""
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('v036_inputs', ROOT / 'tools/run_v036_ci.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class PortableInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.evidence = Path('docs/validation/qwq32b-v033')
        shutil.copytree(ROOT / self.evidence, self.root / self.evidence)
        for module in (*runner.SOURCE_TESTS, runner.PUBLIC_SELECTOR_TEST,
                       *runner.PORTABLE_AUXILIARY, runner.DFLY_QUERY_TEST,
                       'tests/vllm036/test_rms_norm_hcu.py'):
            path = self.root / module
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / module, path)
        src = Path('adapter_extension/src')
        self.alias = src / 'triton_tmp_dir/minimax31_prefill_triton.py'
        owner = src / 'hcu_vllm_das/parallel' / self.alias.name
        for target in (owner, self.alias):
            (self.root / target).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / owner, self.root / target)
        root = patch.object(runner, 'ROOT', self.root)
        root.start()
        self.addCleanup(root.stop)

    def test_incomplete_auxiliary_tree_is_rejected_before_pytest(self):
        for name in runner.PORTABLE_AUXILIARY:
            path = self.root / name
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                path.unlink()
                runner._check_portable_inputs()
            shutil.copyfile(ROOT / name, path)

    def test_partial_benchmark_archive_fails_before_wheel_install(self):
        # test_minimax31_benchmark_cpu imports this script during collection.
        path = self.root / 'benchmarks/minimax31/compare.py'
        path.unlink(missing_ok=True)
        argv = ['ci', '--tier', 'portable', '--junit', str(self.root / 'cpu.xml')]
        with (patch.object(sys, 'argv', argv),
              patch.object(runner, 'selected_files', return_value=['tests/vllm036/test_minimax31_benchmark_cpu.py']),
              patch.object(runner, '_install_plugin', side_effect=AssertionError),
              self.assertRaisesRegex(ValueError, 'benchmarks/minimax31/compare.py')):
            runner.main()

    def test_external_dfly_file_is_required_before_device_probe(self):
        path = self.root / runner.DFLY_QUERY_TEST
        for tier in ('device', 'device-gfx938', 'qualify-gfx936', 'qualify-gfx938'):
            for data in (None, 'def test_cpu(): pass'):
                path.unlink(missing_ok=True)
                if data:
                    path.write_text(data)
                args = ['ci', '--tier', tier, '--junit', str(self.root / 'device.xml')]
                with (self.subTest(tier=tier, data=data),
                      patch.object(sys, 'argv', args),
                      patch.object(runner, '_visible_arches', side_effect=AssertionError),
                      patch.object(runner, '_install_plugin', side_effect=AssertionError),
                      self.assertRaisesRegex(ValueError, 'test_flash_dfly_expanded_query')):
                    runner.main()

    def test_archive_and_worktree_need_no_git_and_reject_bad_copies(self):
        with patch.object(runner.subprocess, 'run', side_effect=AssertionError):
            runner._check_portable_inputs()
            (self.root / '.git').mkdir()
            runner._check_portable_inputs()
        folder = self.root / self.evidence
        for host in ('811', 'nmz10'):
            for name in ('startup.log', 'shutdown-tail.log'):
                path = folder / host / name
                data = path.read_bytes()
                path.unlink()
                with self.subTest(host=host, name=name), self.assertRaisesRegex(ValueError, name):
                    runner._check_portable_inputs()
                path.write_bytes(data)
        (self.root / self.alias).write_text('../hcu_vllm_das/parallel/' + self.alias.name)
        with self.assertRaisesRegex(ValueError, self.alias.name):
            runner._check_portable_inputs()
        shutil.copyfile(folder / '811/startup.log', folder / 'nmz10/startup.log')
        with self.assertRaisesRegex(ValueError, 'nmz10.*git archive'):
            runner._check_portable_inputs()

    def test_checksums_must_cover_each_fixture_once(self):
        manifest = self.root / self.evidence / 'SHA256SUMS'
        lines = manifest.read_text().splitlines(keepends=True)
        for entries in (lines[1:], lines + lines[:1], lines + ['invalid  ../other\n']):
            manifest.write_text(''.join(entries))
            with self.subTest(count=len(entries)), self.assertRaisesRegex(ValueError, 'SHA256SUMS'):
                runner._check_portable_inputs()

    def test_stale_reports_rejected_before_install_but_list_is_read_only(self):
        (self.root / self.evidence / '811/startup.log').write_bytes(b'')
        report = self.root / 'results.xml'
        cpu = self.root / 'portable.xml'
        argv = ['ci', '--junit', str(report), '--tier']
        report.write_text('stale')
        with patch.object(sys, 'argv', [*argv, 'portable', '--list']), patch('builtins.print'):
            self.assertEqual(runner.main(), 0)
        self.assertEqual(report.read_text(), 'stale')
        for flags in (['portable', '--portable-workers', '4'],
                      ['device', '--parallel-portable-junit', str(cpu)]):
            report.write_text('stale')
            if flags[0] == 'device':
                cpu.write_text('stale')
            with (patch.object(sys, 'argv', [*argv, *flags]),
                  patch.object(runner, '_visible_arches', return_value=['gfx936']),
                  patch.object(runner, '_installed_vllm') as probe,
                  patch.object(runner, '_install_plugin') as install,
                  self.assertRaisesRegex(ValueError, 'startup.log.*git archive')):
                runner.main()
            probe.assert_not_called()
            install.assert_not_called()
            self.assertFalse(report.exists() or cpu.exists())
