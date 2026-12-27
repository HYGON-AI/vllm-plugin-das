"""Hardware-only contracts must use pytest hardware selection, not filenames."""
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('_v036_gpu_classification', ROOT / 'tools/run_v036_ci.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class HardwareClassificationTests(unittest.TestCase):
    def test_filtered_green_subset_cannot_qualify(self):
        nodes = runner.test_files('qualify-gfx938')
        root = runner.ET.Element('testsuite')
        for selector in nodes:
            module, name = selector.split('::')
            if 'rms_norm' in module:
                params = ['']
            elif 'aiter' in module:
                params = ['[1]', '[16]', '[128]']
            else:
                params = ['[dtype0-LBHNC]', '[dtype0-LBNHC]']
            for suffix in params:
                runner.ET.SubElement(root, 'testcase', name=name + suffix)
        runner.validate_qualification(root, nodes)
        for case in list(root):
            root.remove(case)
            with self.assertRaisesRegex(ValueError, 'missing'):
                runner.validate_qualification(root, nodes)
            root.append(case)

    def test_qualification_uses_real_device_contracts(self):
        import ast
        for arch in ('gfx928', 'gfx92a', 'gfx936', 'gfx938', 'gfx946'):
            tier = 'qualify-' + arch
            self.assertIn(tier, runner.DEVICE_TIERS)
            nodes = runner.selected_files(tier, {})
            names = []
            for selector in nodes:
                module, name = selector.split('::')
                path = ROOT / module
                self.assertTrue(runner._has_hcu_contracts(path))
                self.assertIn(name, [n.name for n in ast.parse(path.read_text()).body
                                     if isinstance(n, ast.FunctionDef)])
                names.append(name)
            expected = ['test_core_rms_norm_changed_input_graph',
                        'test_hcu_writer_and_vendor_varlen_replay_with_changed_graph_inputs']
            expected.append('test_nonunit_attention_changed_graph_inputs'
                            if arch in ('gfx928', 'gfx936')
                            else 'test_native_e4m3_writer_reader_graph')
            if arch != 'gfx928':
                expected.append('test_aiter_int8_matches_triton_and_replays_graph')
            self.assertCountEqual(names, expected)
            with patch.object(runner.sys, 'argv', ['ci', '--tier', tier, '--list']), \
                    patch.dict(runner.sys.modules, {'torch': None}), patch('builtins.print'):
                self.assertEqual(runner.main(), 0)

    def test_wrong_device_rejected_before_install_and_stale_reports_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            reports = [Path(directory) / f'{name}.xml' for name in ('device', 'portable')]
            for tier, actual in [('device', ['gfx938']), ('device-gfx938', []),
                                 ('qualify-gfx92a', ['gfx92a', 'gfx936']),
                                 ('qualify-gfx946', ['gfx9460'])]:
                argv = ['ci', '--tier', tier, '--junit', str(reports[0])]
                if tier == 'device':
                    argv += ['--parallel-portable-junit', str(reports[1])]
                for report in reports[:2 if tier == 'device' else 1]:
                    report.write_text('<testsuite><testcase/></testsuite>')
                with patch.object(runner.sys, 'argv', argv), patch.object(
                        runner, 'selected_files', return_value=['node']), patch.object(
                        runner, '_visible_arches', return_value=actual), patch.object(
                        runner, '_install_plugin') as install, self.assertRaisesRegex(ValueError, tier):
                    runner.main()
                install.assert_not_called()
                self.assertFalse(any(p.exists() for p in reports))

    def test_visible_arches_strip_only_feature_suffixes(self):
        cuda = SimpleNamespace(device_count=lambda: 2, get_device_properties=lambda i:
                               SimpleNamespace(gcnArchName=('gfx92a:xnack-', 'gfx936')[i]))
        with patch.dict(runner.sys.modules, {'torch': SimpleNamespace(cuda=cuda)}):
            self.assertEqual(runner._visible_arches(), ['gfx92a', 'gfx936'])

    def test_megamoe_requires_eight_identical_hcus(self):
        tier = 'w4a8-megamoe-ep8'
        self.assertEqual(runner.test_files(tier),
                         ['tests/vllm036/multigpu/test_w4a8_megamoe_ep8.py'])
        for arch in ('gfx936', 'gfx938'):
            runner.check_multi_hcu(tier, [arch] * 8)
        for devices in ([], ['gfx936'] * 7, ['gfx938'] * 9, ['gfx928'] * 8,
                        ['gfx936', 'gfx938'] * 4):
            with self.assertRaises(ValueError):
                runner.check_multi_hcu(tier, devices)
        for name in ('gfx938-cp2', 'gfx938-dp8'):
            count, _ = runner.MULTI_HCU_TESTS[name]
            with self.assertRaises(ValueError):
                runner.check_multi_hcu(name, ['gfx936'] * count)

    def test_multi_hcu_setup_failure_discards_previous_result_but_list_preserves_it(self):
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            junit = Path(directory) / 'old.xml'
            junit.write_text('<testsuite><testcase/></testsuite>')
            argv = ['runner', '--tier', 'w4a8-megamoe-ep8', '--junit', str(junit)]
            with patch.object(runner.sys, 'argv', [*argv, '--list']), patch('builtins.print'):
                self.assertEqual(runner.main(), 0)
            self.assertTrue(junit.exists())
            with patch.object(runner.sys, 'argv', argv), patch.object(
                    runner, '_installed_vllm', side_effect=ValueError('bad installation')):
                with self.assertRaisesRegex(ValueError, 'bad installation'):
                    runner.main()
            self.assertFalse(junit.exists())

    def test_cp2_requires_both_stream_directions_and_all_mixed_inputs(self):
        tier = 'gfx938-cp2'
        module = 'tests.vllm036.multigpu.test_hy4_cp_gather_multigpu'
        names = ['test_cp_gather_uses_cache_device_stream[0-1]',
                 'test_cp_gather_uses_cache_device_stream[1-0]',
                 'test_cp_gather_rejects_mixed_devices[dst]',
                 'test_cp_gather_rejects_mixed_devices[block_table]',
                 'test_cp_gather_rejects_mixed_devices[workspace_starts]']

        def execute(files, markers, environment, junit, tier):
            suite = runner.ET.Element('testsuite', name='pytest', tests=str(len(selected)),
                                      failures='0', errors='0', skipped='0')
            for name in reversed(selected):
                runner.ET.SubElement(suite, 'testcase', classname=module, name=name)
            runner.ET.ElementTree(suite).write(junit)
            return 0

        with tempfile.TemporaryDirectory() as directory, patch.object(
                runner, '_visible_arches', return_value=['gfx938'] * 2), patch.object(
                runner, 'run_pytest', side_effect=execute):
            junit = Path(directory) / 'cp2.xml'
            selected = names
            self.assertEqual(runner.run_multi_hcu(tier, {}, junit), 0)
            for selected in (names[1:], names[:-1], names[1:] + names[1:2], names + ['other']):
                with self.subTest(selected=selected), self.assertRaises(ValueError):
                    runner.run_multi_hcu(tier, {}, junit)

    def test_junit_requires_each_rank_and_exact_kernel_case(self):
        for tier, filename, case in (
                ('w4a8-megamoe-ep8', 'test_w4a8_megamoe_ep8', 'test_w4a8_megamoe_ep8'),
                ('gfx938-dp8', 'test_dsv4_decode_dp8', 'test_flash_decode_dp8_transport')):
            with self.subTest(tier=tier):
                self._check_rank_reports(tier, filename, case)

    def _check_rank_reports(self, tier, filename, case):
        module = 'tests.vllm036.multigpu.' + filename
        cuda = SimpleNamespace(device_count=lambda: 8, get_device_properties=lambda i:
                               SimpleNamespace(gcnArchName='gfx938:sramecc+'))

        def execute(argv, **kwargs):
            self.assertIn('--nproc-per-node=8', argv)
            self.assertIn('junit_suite_name', argv[argv.index('-ec') + 1])
            self.assertIn('tests/vllm036/multigpu/' + filename + '.py', argv)
            if fault == 'launcher':
                return SimpleNamespace(returncode=9)
            for rank in range(8):
                issue = fault if rank == 6 else None
                if issue == 'missing':
                    continue
                index = 5 if issue == 'wrong-rank' else rank
                suite = runner.ET.Element('testsuite', name=f'{tier}-rank-{index}',
                                          tests='1', failures='0', errors='0', skipped='0')
                item = runner.ET.SubElement(suite, 'testcase', classname=module, name=case)
                if issue in ('skipped', 'failure', 'error'):
                    runner.ET.SubElement(item, issue)
                if issue in ('name', 'classname'):
                    item.set(issue, 'unrelated')
                if issue == 'duplicate':
                    runner.ET.SubElement(suite, 'testcase', classname=module, name=case)
                if issue == 'bad-count':
                    suite.set('tests', '2')
                root = runner.ET.Element('testsuites')
                root.append(suite)
                runner.ET.ElementTree(root).write(Path(argv[-1]) / f'rank-{rank}.xml')
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as directory, patch.dict(
                runner.sys.modules, {'torch': SimpleNamespace(cuda=cuda)}), patch.object(
                runner.subprocess, 'run', side_effect=execute):
            junit = Path(directory) / f'{tier}.xml'
            for fault in (None, 'launcher', 'missing', 'wrong-rank', 'skipped', 'failure',
                          'error', 'name', 'classname', 'duplicate', 'bad-count'):
                with self.subTest(fault=fault):
                    junit.write_text('<testsuite><testcase/></testsuite>')
                    if fault is None:
                        self.assertEqual(runner.run_multi_hcu(tier, {}, junit), 0)
                        suites = runner.ET.parse(junit).findall('testsuite')
                        self.assertEqual([s.get('name') for s in suites],
                                         [f'{tier}-rank-{rank}' for rank in range(8)])
                        continue
                    if fault == 'launcher':
                        self.assertEqual(runner.run_multi_hcu(tier, {}, junit), 9)
                    else:
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            runner.run_multi_hcu(tier, {}, junit)
                    self.assertFalse(junit.exists())

    def test_v41_staging_runs_on_both_devices_without_a_checkpoint(self):
        staging = 'tests/vllm036/test_dsv41_megamoe_staging_hcu.py'
        for tier in ('device', 'device-gfx938'):
            with self.subTest(tier=tier):
                self.assertEqual(runner.selected_files(tier, {}).count(staging), 1)
        for tier in ('source', 'portable', *runner.MULTI_HCU_TESTS):
            self.assertNotIn(staging, runner.test_files(tier))

    def test_architecture_test_files_reach_only_their_device_tier(self):
        # An unmarked file under gfx*/ misses both the hardware marker filter
        # and portable's non-recursive discovery. Include external-input files
        # before selected_files filters them according to the environment.
        tiers = {tier: runner.test_files(tier)
                 for tier in ('source', 'portable', *runner.DEVICE_TIERS)}
        for arch, target in (('gfx936', 'device'), ('gfx938', 'device-gfx938')):
            for path in sorted((ROOT / 'tests/vllm036' / arch).glob('test_*.py')):
                name = path.relative_to(ROOT).as_posix()
                with self.subTest(path=name):
                    self.assertEqual(tiers[target].count(name), 1)
                    for tier, files in tiers.items():
                        if tier != target:
                            self.assertNotIn(name, files)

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
        expected = {
            'HY4_PD_PROXY_PATH': {'source', 'portable'},
            'DSV41_W4A8_CHECKPOINT': {'device', 'device-gfx938'},
            'RUN_HCU_HY4_IHC_GPU': {'device-gfx938'},
        }
        self.assertEqual(set(runner.EXTERNAL_INPUTS.values()), set(expected))
        configured = dict.fromkeys(expected, '1')
        tiers = ('source', 'portable', *runner.DEVICE_TIERS)
        default = {tier: runner.selected_files(tier, {}) for tier in tiers}
        enabled = {tier: runner.selected_files(tier, configured) for tier in tiers}
        for name, key in runner.EXTERNAL_INPUTS.items():
            for tier in tiers:
                with self.subTest(name=name, tier=tier):
                    self.assertNotIn(name, default[tier])
                    self.assertEqual(enabled[tier].count(name), int(tier in expected[key]))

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
