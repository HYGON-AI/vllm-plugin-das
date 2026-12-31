"""CPU contracts for the installed single-HCU worker pool."""
from contextlib import redirect_stderr
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('v036_workers', ROOT / 'tools/run_v036_ci.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
HEAVY = 'tests/vllm036/test_aiter_int8_ct_graph_hcu.py'


def write_report(path, files, fault=None):
    if fault == 'wrong-module':
        files = ['other.py']
    cases = [[Path(f).with_suffix('').as_posix().replace('/', '.'), f'test_f[{i}]']
             for f in files for i in (0, 1)]
    if fault != 'no-inventory':
        path.with_suffix('.json').write_text(json.dumps(cases))
    if fault == 'missing':
        return
    if fault == 'partial':
        cases.pop()
    elif fault == 'duplicate':
        cases[-1] = cases[0]
    elif fault == 'empty':
        cases.clear()
    suite = runner.ET.Element('testsuite')
    for module, name in cases:
        case = runner.ET.SubElement(suite, 'testcase', classname=module, name=name)
        if fault in ('failure', 'skipped', 'error'):
            runner.ET.SubElement(case, fault)
    runner.ET.ElementTree(suite).write(path)
    if fault == 'malformed':
        path.write_text('<')


class DeviceWorkers(unittest.TestCase):
    def test_device_progress_uses_file_boundaries_without_parameter_ids(self):
        for tier in ('device', 'device-gfx938', 'device-gfx938-1'):
            session = SimpleNamespace(config=SimpleNamespace(getini=lambda key: tier))
            with patch.object(runner, 'monotonic', side_effect=[2, 9, 12]), patch('builtins.print') as log:
                for path in (HEAVY, HEAVY, 'other.py'):
                    runner.pytest_runtest_protocol(SimpleNamespace(
                        session=session, nodeid=f'{path}::test_case[private]'))
                runner.pytest_sessionfinish(session)
            self.assertEqual([call.args[0].strip() for call in log.call_args_list], [
                f'{tier} start {HEAVY}', f'{tier} done {HEAVY} 7.0s',
                f'{tier} start other.py', f'{tier} done other.py 3.0s',
            ])
            self.assertTrue(all(call.kwargs['flush'] for call in log.call_args_list))

    def test_real_marker_candidates_are_partitioned_exactly_once(self):
        for tier in ('device', 'device-gfx938'):
            files = runner.test_files(tier)
            for workers in range(2, 9):
                groups = runner.device_groups(files, workers)
                self.assertEqual(len(groups), workers)
                self.assertEqual(groups[0], [HEAVY])
                self.assertTrue(all(groups))
                self.assertCountEqual([f for group in groups for f in group], files)
        with self.assertRaises(ValueError):
            runner.device_groups(['a.py', 'a.py'], 2)

    def test_outer_allocation_is_never_expanded(self):
        visible = ['gfx938'] * 3
        self.assertEqual(runner.device_ids({}, visible, 2), ['0', '1'])
        self.assertEqual(runner.device_ids({'CUDA_VISIBLE_DEVICES': '4,5,6'}, visible, 2), ['4', '5'])
        for mask in ('', '-1', '1,2', '1,3,5', '2,1,0', '0,0,0', 'GPU-ab', '0,1,2,3'):
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, 'contiguous'):
                runner.device_ids({'HIP_VISIBLE_DEVICES': mask}, visible, 2)
        for env in ({'ROCR_VISIBLE_DEVICES': '0,1,2'}, {'GPU_DEVICE_ORDINAL': '1'},
                    {'CUDA_VISIBLE_DEVICES': '0,1,2', 'HIP_VISIBLE_DEVICES': '2,3,4'}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                runner.device_ids(env, visible, 2)
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            runner.device_ids({}, visible, 4)

    def test_option_scoped_to_real_single_hcu_device_runs(self):
        for args in (['source'], ['portable'], ['gfx938-dp8'], ['qualify-gfx936'],
                     ['device', '--list'], ['device-gfx938', '--list']):
            with patch.object(sys, 'argv', ['ci', '--tier', *args, '--device-workers', '2']), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                runner.main()
            self.assertEqual(exc.exception.code, 2)

    def test_single_worker_keeps_the_existing_allocation(self):
        for flags in ([], ['--device-workers', '1']):
            with tempfile.TemporaryDirectory() as tmp:
                argv = ['ci', '--tier', 'device', '--junit', str(Path(tmp) / 'out.xml'), *flags]
                with patch.object(sys, 'argv', argv), patch.dict(os.environ, {
                    'HIP_VISIBLE_DEVICES': '2,5'}, clear=True), patch.object(
                        runner, '_visible_arches', return_value=['gfx936'] * 2), patch.object(
                        runner, 'selected_files', return_value=['a.py']), patch.object(
                        runner, '_installed_vllm', return_value=('0.36.0', 'site')), patch.object(
                        runner, '_vllm_release', return_value=(0, 36, 0)), patch.object(
                        runner, '_install_plugin'), patch.object(runner, 'run_pytest', return_value=0) as run:
                    self.assertEqual(runner.main(), 0)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[2]['HIP_VISIBLE_DEVICES'], '2,5')
                self.assertEqual(run.call_args.args[-1], 'device')

    def test_inherited_filters_cannot_shrink_device_or_parallel_portable(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ['ci', '--tier', 'device', '--device-workers', '2',
                    '--junit', str(Path(tmp) / 'device.xml'),
                    '--parallel-portable-junit', str(Path(tmp) / 'cpu.xml')]
            inherited = {'PYTEST_ADDOPTS': '--deselect=tests/example.py',
                         'PYTEST_PLUGINS': 'example_filter'}
            with (patch.object(sys, 'argv', argv),
                  patch.dict(os.environ, inherited, clear=True),
                  patch.object(runner, 'selected_files', return_value=['a.py', 'b.py']),
                  patch.object(runner, '_check_portable_inputs'),
                  patch.object(runner, '_visible_arches', return_value=['gfx936'] * 2),
                  patch.object(runner, '_installed_vllm', return_value=('0.36.0', 'site')),
                  patch.object(runner, '_install_plugin'),
                  patch.object(runner, '_run_public_selector_cases'),
                  patch.object(runner, 'run_device_tests', return_value=0) as device,
                  patch.object(runner, 'run_portable_tests', return_value=0) as cpu):
                self.assertEqual(runner.main(), 0)
                for env in (device.call_args.args[2], cpu.call_args.args[1]):
                    self.assertFalse(inherited.keys() & env.keys())
                self.assertEqual(dict(os.environ), inherited)

    def test_worker_rechecks_the_single_device_before_collection(self):
        session = SimpleNamespace(config=SimpleNamespace(getini=lambda key: 'device-gfx938-3'))
        with patch.object(runner, '_visible_arches', return_value=['gfx938']):
            runner.pytest_sessionstart(session)
        for arches in ([], ['gfx936'], ['gfx938', 'gfx938']):
            with patch.object(runner, '_visible_arches', return_value=arches), self.assertRaises(ValueError):
                runner.pytest_sessionstart(session)

    def test_serial_preflight_preserves_multi_card_allocation_of_one_arch(self):
        for tier in ('device', 'device-gfx938', 'qualify-gfx936', 'qualify-gfx92a'):
            session = SimpleNamespace(config=SimpleNamespace(getini=lambda key: tier))
            with patch.object(runner, '_visible_arches', return_value=[runner.DEVICE_ARCH[tier]] * 2):
                runner.pytest_sessionstart(session)
            with patch.object(runner, '_visible_arches', return_value=['gfx936', 'gfx938']), \
                    self.assertRaises(ValueError):
                runner.pytest_sessionstart(session)

    def test_nested_junit_paths_are_created_only_for_runs(self):
        files = ['a.py', 'b.py']

        def execute(cmd, **kwargs):
            write_report(Path(cmd[cmd.index('--junitxml') + 1]), [f for f in files if f in cmd])
            return SimpleNamespace(returncode=0)

        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict(os.environ, {}, clear=True),
              patch.object(runner, 'selected_files', return_value=files),
              patch.object(runner, '_check_portable_inputs'),
              patch.object(runner, '_visible_arches', return_value=['gfx936'] * 2),
              patch.object(runner, '_installed_vllm', return_value=('0.36.0', 'site')),
              patch.object(runner, '_vllm_release', return_value=(0, 36, 0)),
              patch.object(runner, '_install_plugin'),
              patch.object(runner, '_run_public_selector_cases'),
              patch.object(runner.subprocess, 'run', side_effect=execute)):
            for workers in (1, 2):
                root = Path(tmp) / str(workers)
                device = root / 'device' / 'report.xml'
                cpu = root / 'portable' / 'report.xml'
                argv = ['ci', '--tier', 'device', '--junit', str(device)]
                with patch.object(sys, 'argv', [*argv, '--list']), patch('builtins.print'):
                    self.assertEqual(runner.main(), 0)
                self.assertFalse(root.exists())
                with patch.object(sys, 'argv', [*argv, '--device-workers', str(workers),
                                                '--parallel-portable-junit', str(cpu)]):
                    self.assertEqual(runner.main(), 0)
                for path in (device, cpu):
                    self.assertEqual(len(list(runner.validate_result(path).iter('testcase'))), 4)

    def test_serial_device_reconciles_fresh_collection_before_accepting_junit(self):
        def execute(cmd, **kwargs):
            self.assertIn('tools.run_v036_ci', cmd)
            self.assertIn('junit_suite_name=' + tier, cmd)
            path = Path(cmd[cmd.index('--junitxml') + 1])
            write_report(path, ['a.py'], fault)
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as tmp, patch.object(runner.subprocess, 'run', side_effect=execute):
            output = Path(tmp) / 'result.xml'
            inventory = output.with_suffix('.json')
            inventory.write_text(json.dumps([['a', 'test_f[0]'], ['a', 'test_f[1]']]))
            for tier in ('device', 'device-gfx938'):
                for fault in ('partial', 'duplicate', 'wrong-module', 'no-inventory', 'missing'):
                    with self.subTest(tier=tier, fault=fault), self.assertRaises((ValueError, OSError)):
                        output.write_text('<testsuite><testcase name="stale"/></testsuite>')
                        runner.run_pytest(['a.py'], ['-m', 'hcu'], {}, output, tier)
                    self.assertFalse(output.exists() and 'stale' in output.read_text())
                fault = None
                self.assertEqual(runner.run_pytest(['a.py'], ['-m', 'hcu'], {}, output, tier), 0)
                self.assertEqual(len(list(runner.validate_result(output).iter('testcase'))), 2)

    def test_both_tiers_install_once_with_disjoint_caches_and_fresh_boltops(self):
        for tier in ('device', 'device-gfx938'):
            calls = []
            together = Barrier(2, timeout=10)
            files = [HEAVY, 'tests/vllm036/test_a.py']
            if tier == 'device':
                files.append(runner.FRESH_IMPORT_TEST)

            def execute(cmd, *, cwd, env):
                install.assert_called_once()
                group = [f for f in files if f in cmd]
                shard = env['HIP_VISIBLE_DEVICES']
                calls.append((shard, group, env, next(v for v in cmd if v.startswith('cache_dir='))))
                self.assertEqual(shard, env['CUDA_VISIBLE_DEVICES'])
                self.assertNotIn('PYTEST_ADDOPTS', env)
                self.assertIn('tools.run_v036_ci', cmd)
                self.assertIn('hcu and not gfx938' if tier == 'device' else 'hcu and not kv_e5m2', cmd)
                if sum(n == shard for n, *_ in calls) == 1:
                    together.wait()
                write_report(Path(cmd[cmd.index('--junitxml') + 1]), group)
                return SimpleNamespace(returncode=0)

            with self.subTest(tier=tier), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'result.xml'
                cmd = ['ci', '--tier', tier, '--junit', str(output), '--device-workers', '2']
                with patch.object(sys, 'argv', cmd), patch.dict(
                        os.environ, {'HIP_VISIBLE_DEVICES': '4,5', 'PYTEST_ADDOPTS': '-k subset'}, clear=True
                ), patch.object(runner, '_visible_arches', return_value=[runner.DEVICE_ARCH[tier]] * 2), \
                        patch.object(runner, 'selected_files', return_value=files), \
                        patch.object(runner, '_installed_vllm', return_value=('0.36.0', 'site')), \
                        patch.object(runner, '_vllm_release', return_value=(0, 36, 0)), \
                        patch.object(runner, '_install_plugin') as install, \
                        patch.object(runner.subprocess, 'run', side_effect=execute):
                    self.assertEqual(runner.main(), 0)
                    self.assertEqual(os.environ['HIP_VISIBLE_DEVICES'], '4,5')
                self.assertEqual(len(list(runner.validate_result(output).iter('testcase'))), 2 * len(files))
                self.assertEqual([group for n, group, *_ in calls if n == '4'], [[HEAVY]])
                self.assertEqual([group for n, group, *_ in calls if n == '5'],
                                 [[f] for f in reversed(files[1:])])
                self.assertEqual(len({cache for *_, cache in calls}), 2)
                for key in ('TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'VLLM_CACHE_ROOT'):
                    self.assertEqual(len({env[key] for _, _, env, _ in calls}), 2)

    def test_complete_module_missing_from_both_inventory_and_junit(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / 'worker.xml'
            files = ['a.py', 'tests/vllm036/test_v41_int8_projections_hcu.py']
            write_report(report, files[:1])
            root = runner.validate_result(report)
            with self.assertRaisesRegex(ValueError, 'missing'):
                runner._check_device_cases(report, root, files)
            report.with_suffix('.excluded.json').write_text(json.dumps(['shared.py']))
            runner._check_device_cases(report, root, ['a.py', 'shared.py'])

    def test_only_foreign_hardware_items_may_be_deselected(self):
        for tier, marker in [('device', 'gfx938'), ('device-gfx938', 'kv_e5m2'),
                             ('device-0', 'gfx938'), ('device-gfx938-0', 'kv_e5m2')]:
            config = SimpleNamespace(getini=lambda key: tier)
            markers = {'hcu': True}
            item = SimpleNamespace(nodeid='shared.py::test_a', config=config,
                                   get_closest_marker=markers.get)
            with self.assertRaisesRegex(ValueError, 'unexpected deselection'):
                runner.pytest_deselected([item])
            markers[marker] = True
            runner.pytest_deselected([item])
            self.assertEqual(config._v036_other_arch, {'shared.py'})

    def test_failed_shard_never_reuses_an_old_green_report(self):
        def execute(cmd, *, cwd, env):
            path = Path(cmd[cmd.index('--junitxml') + 1])
            bad = 'a.py' in cmd
            write_report(path, ['a.py' if bad else 'b.py'], fault if bad else None)
            return SimpleNamespace(returncode=3 if bad and fault == 'nonzero' else 0)

        for fault in ('missing', 'malformed', 'empty', 'partial', 'duplicate', 'no-inventory', 'wrong-module',
                      'nonzero', 'skipped', 'error', 'failure'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(runner.subprocess, 'run', side_effect=execute):
                path = Path(tmp) / 'device.xml'
                path.write_text('<testsuite><testcase name="stale"/></testsuite>')
                with self.assertRaises(ValueError):
                    runner.run_device_tests(['a.py', 'b.py'], [], {}, path, 'device', ['0', '1'])
                root = runner.ET.parse(path)
                self.assertNotIn('stale', path.read_text())
                self.assertEqual(len(root.findall('.//testcase[@classname="b"]')), 2)
                self.assertIsNotNone(root.find('.//error'))
