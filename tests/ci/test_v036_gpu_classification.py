"""Hardware-only contracts must use pytest hardware selection, not filenames."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('_v036_gpu_classification', ROOT / 'tools/run_v036_ci.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
CAPABILITIES = 'hcu_adapter.bridges.vllm_capabilities'


class HardwareClassificationTests(unittest.TestCase):
    def _qualification_items(self, selector):
        """Expand the real pytest decorators without importing torch on source CI."""
        module, name = selector.split('::')
        tree = ast.parse((ROOT / module).read_text(encoding='utf-8'))
        test = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        rows = [{}]
        for mark in test.decorator_list:
            if not isinstance(mark, ast.Call) or ast.unparse(mark.func) != 'pytest.mark.parametrize':
                continue
            keys = [k.strip() for k in ast.literal_eval(mark.args[0]).split(',')]
            params = mark.args[1]
            if isinstance(params, ast.IfExp):
                self.assertEqual(keys, ['speculative_tokens'])
                self.assertEqual(ast.unparse(params.test), 'V036')
                self.assertEqual(ast.literal_eval(params.orelse), [5])
                params = params.body
            values = [ast.unparse(n) if isinstance(n, ast.Attribute) else ast.literal_eval(n)
                      for n in params.elts]
            rows = [{**row, **dict(zip(keys, (v,) if len(keys) == 1 else v, strict=True))}
                    for row in rows for v in values]
        return [SimpleNamespace(nodeid=f'{selector}[opaque-{i}]',
                                callspec=SimpleNamespace(params=row))
                if row else SimpleNamespace(nodeid=selector) for i, row in enumerate(rows)]

    def test_qualification_requires_exact_grid_including_opaque_parameter_ids(self):
        for arch, count in [('gfx928', 25), ('gfx92a', 112), ('gfx936', 52),
                            ('gfx938', 136), ('gfx946', 112)]:
            nodes = runner.test_files('qualify-' + arch)
            items = [item for selector in nodes for item in self._qualification_items(selector)]
            with self.subTest(arch=arch):
                self.assertEqual(len(items), count)
                runner.validate_qualification(items, nodes)
                # Retain both layout names, but drop one dtype or change a real argument.
                short = [x for x in items if not hasattr(x, 'callspec')
                         or x.callspec.params.get('dtype') != 'torch.float16']
                changed = SimpleNamespace(nodeid=items[1].nodeid, callspec=SimpleNamespace(
                    params=dict(items[1].callspec.params, dtype='torch.float32')))
                for bad in (short, items[:-1], items + [items[0]], [items[0], changed, *items[2:]],
                            [SimpleNamespace(nodeid='other.py::' + items[0].nodeid.split('::')[1]),
                             *items[1:]]):
                    with self.assertRaisesRegex(ValueError, 'qualification'):
                        runner.validate_qualification(bad, nodes)

    def test_qualification_collection_and_junit_must_cover_the_same_cases(self):
        tier = 'qualify-gfx936'
        nodes = runner.test_files(tier)
        items = [item for selector in nodes for item in self._qualification_items(selector)]

        def mangle(nodeid):
            module, name = nodeid.split('::')
            return [module.removesuffix('.py').replace('/', '.'), name]

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                runner.sys.modules, {'_pytest.junitxml': SimpleNamespace(mangle_test_address=mangle)}):
            path = Path(tmp) / 'result.xml'
            config = SimpleNamespace(getini=lambda _: tier, option=SimpleNamespace(xmlpath=path))
            with self.assertRaisesRegex(ValueError, 'qualification'):
                runner.pytest_collection_finish(SimpleNamespace(config=config, items=items[:-1]))
            runner.pytest_collection_finish(SimpleNamespace(config=config, items=items))
            root = runner.ET.Element('testsuite')
            for item in items:
                module, name = mangle(item.nodeid)
                runner.ET.SubElement(root, 'testcase', classname=module, name=name)
            runner._check_device_cases(path, root, nodes)
            root.remove(root[-1])
            with self.assertRaisesRegex(ValueError, 'missing'):
                runner._check_device_cases(path, root, nodes)

    def test_qualification_uses_real_device_contracts(self):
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
            if arch in ('gfx936', 'gfx938'):
                expected.append('test_expanded_512_target_queries')
            self.assertCountEqual(names, expected)
            with patch.object(runner.sys, 'argv', ['ci', '--tier', tier, '--list']), \
                    patch.dict(runner.sys.modules, {'torch': None}), patch('builtins.print'):
                self.assertEqual(runner.main(), 0)

    def test_dfly_query_components_in_both_device_tiers(self):
        path = 'tests/models/hy_v4/test_flash_dfly_expanded_query.py'
        for tier in ('device', 'device-gfx938', 'source', 'portable'):
            with self.subTest(tier=tier):
                self.assertEqual(runner.test_files(tier).count(path),
                                 1 if tier in ('device', 'device-gfx938') else 0)
        selector = path + '::test_expanded_512_target_queries'
        items = self._qualification_items(selector)
        for width in (5, 7):
            partial = [x for x in items if x.callspec.params['speculative_tokens'] == width]
            self.assertEqual(len(partial), 12)
            with self.assertRaisesRegex(ValueError, 'qualification'):
                runner.validate_qualification(partial, [selector])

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

    def test_ct_int8_requires_eight_identical_hcus(self):
        tier = 'ct-int8-ep8'
        self.assertEqual(runner.test_files(tier), ['tests/vllm036/multigpu/test_ct_int8_ep8.py'])
        for arch in runner.QUALIFICATION.values():
            runner.check_multi_hcu(tier, [arch] * 8)
        for devices in ([], ['gfx936'] * 7, ['gfx938'] * 9, ['unknown'] * 8,
                        ['gfx936', 'gfx938'] * 4):
            with self.assertRaises(ValueError):
                runner.check_multi_hcu(tier, devices)

    def test_ct_ep8_tiers_require_eight_identical_qualified_hcus(self):
        # Deliberately change the Adapter's set to catch a copied architecture list.
        caps = SimpleNamespace(AITER_MOE_ARCHES=frozenset(('gfx938', 'test-arch')))
        for tier, allowed in (('ct-fp8-ep8', ('gfx938',)), ('ct-w4a8-ep8', caps.AITER_MOE_ARCHES)):
            with self.subTest(tier=tier), patch.dict(runner.sys.modules, {CAPABILITIES: caps}):
                path = f"tests/vllm036/multigpu/test_{tier.replace('-', '_')}.py"
                self.assertEqual(runner.selected_files(tier, {}), [path])
                self.assertTrue(runner._has_hcu_contracts(ROOT / path))
                for other in ('source', 'portable', 'device', 'device-gfx938', *runner.QUALIFICATION):
                    self.assertNotIn(path, runner.test_files(other))
                for arch in allowed:
                    runner.check_multi_hcu(tier, [arch] * 8)
                for devices in ([], ['gfx938'] * 7, ['gfx938'] * 9, ['gfx936', 'gfx938'] * 4,
                                *([arch] * 8 for arch in runner.QUALIFICATION.values() if arch not in allowed)):
                    with self.assertRaises(ValueError):
                        runner.check_multi_hcu(tier, devices)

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

    def test_ct_w4a8_ep8_releases_group_on_rank_failure(self):
        from unittest.mock import Mock

        # Import the shared manual/CI entry on source jobs without pytest or torch.
        path = ROOT / 'tests/vllm036/test_aiter_ct_w4a8_tp_hcu.py'
        spec = importlib.util.spec_from_file_location('_ct_w4a8', path)
        component = importlib.util.module_from_spec(spec)
        torch = Mock()
        torch.cuda.device_count.return_value = 8
        dist = torch.distributed
        dist.get_world_size.return_value = 8
        dist.get_rank.return_value = 6
        env = dict(RANK='6', LOCAL_RANK='6', WORLD_SIZE='8', LOCAL_WORLD_SIZE='8')
        with patch.dict(runner.sys.modules, {'torch': torch, 'torch.distributed': dist,
                                             'pytest': Mock()}), patch.dict(runner.os.environ, env):
            spec.loader.exec_module(component)
            with patch.object(component, '_component', side_effect=RuntimeError('local error')) as run:
                with self.assertRaisesRegex(RuntimeError, 'local error'):
                    component._distributed_ep8()
            run.assert_called_once_with(component.EP8._replace(rank=6), distributed=True)
            dist.destroy_process_group.assert_called_once_with()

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
                ('ct-fp8-ep8', 'test_ct_fp8_ep8', 'test_ct_fp8_ep8'),
                ('ct-int8-ep8', 'test_ct_int8_ep8', 'test_ct_int8_ep8'),
                ('ct-w4a8-ep8', 'test_ct_w4a8_ep8', 'test_ct_w4a8_ep8'),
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
            worker = argv[argv.index('-ec') + 1]
            self.assertIn('junit_suite_name', worker)
            self.assertIn('-o xfail_strict=true', worker)
            self.assertIn('tests/vllm036/multigpu/' + filename + '.py', argv)
            for rank in range(8):
                if fault == 'launcher' and rank == 3:
                    return SimpleNamespace(returncode=9)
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
                if issue == 'orphan':
                    runner.ET.SubElement(root, 'testcase', classname=module, name=case)
                report = Path(argv[-1]) / f'rank-{rank}.xml'
                written[report.name] = b'<partial' if issue == 'malformed' else runner.ET.tostring(root)
                report.write_bytes(written[report.name])
            return SimpleNamespace(returncode=0)

        modules = {'torch': SimpleNamespace(cuda=cuda),
                   CAPABILITIES: SimpleNamespace(AITER_MOE_ARCHES=frozenset(('gfx938',)))}
        with tempfile.TemporaryDirectory() as directory, patch.dict(
                runner.sys.modules, modules), patch.object(
                runner.subprocess, 'run', side_effect=execute), patch('builtins.print') as log:
            junit = Path(directory) / f'{tier}.xml'
            old = Path(directory) / f'{junit.name}.failed-old'
            old.mkdir()
            (old / 'rank-6.xml').write_bytes(b'old')
            for fault in ('launcher', 'missing', 'wrong-rank', 'skipped', 'failure',
                          'error', 'name', 'classname', 'duplicate', 'bad-count',
                          'orphan', 'malformed', None):
                with self.subTest(fault=fault):
                    written = {}
                    previous = set(Path(directory).iterdir())
                    log.reset_mock()
                    junit.write_text('<testsuite><testcase/></testsuite>')
                    if fault is None:
                        self.assertEqual(runner.run_multi_hcu(tier, {}, junit), 0)
                        suites = runner.ET.parse(junit).findall('testsuite')
                        self.assertEqual([s.get('name') for s in suites],
                                         [f'{tier}-rank-{rank}' for rank in range(8)])
                        self.assertEqual(set(Path(directory).iterdir()), previous | {junit})
                        continue
                    if fault == 'launcher':
                        self.assertEqual(runner.run_multi_hcu(tier, {}, junit), 9)
                    else:
                        with self.assertRaises((ValueError, FileNotFoundError, runner.ET.ParseError)):
                            runner.run_multi_hcu(tier, {}, junit)
                    self.assertFalse(junit.exists())
                    saved, = set(Path(directory).iterdir()) - previous
                    self.assertTrue(saved.name.startswith(f'{junit.name}.failed-'))
                    self.assertIn(str(saved), log.call_args.args[0])
                    self.assertEqual({p.name: p.read_bytes() for p in saved.iterdir()}, written)
            self.assertEqual((old / 'rank-6.xml').read_bytes(), b'old')

    def test_v41_staging_runs_on_both_devices_without_a_checkpoint(self):
        staging = 'tests/vllm036/test_dsv41_megamoe_staging_hcu.py'
        for tier in ('device', 'device-gfx938'):
            with self.subTest(tier=tier):
                self.assertEqual(runner.selected_files(tier, {}).count(staging), 1)
        for tier in ('source', 'portable', *runner.MULTI_HCU_TESTS):
            self.assertNotIn(staging, runner.test_files(tier))

    def test_core_hisparse_mtp3_runs_on_both_devices_without_e5m2_cases(self):
        replay = 'tests/vllm036/test_core_hisparse_hcu.py'
        e5m2 = 'tests/vllm036/test_qwen4_hisparse_hcu.py'
        for tier in ('device', 'device-gfx938', 'portable', 'source'):
            with self.subTest(tier=tier):
                files = runner.test_files(tier)
                self.assertEqual(files.count(replay), int(tier in ('device', 'device-gfx938')))
                self.assertEqual(files.count(e5m2), int(tier == 'device'))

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

    def test_activation_preflight_keeps_full_installed_suite(self):
        fixture = 'tests/vllm036/test_extension.py'
        source = runner.selected_files('source', {'HCU_ADAPTER_SOURCE_ROOT': 'target-adapter'})
        self.assertIn(fixture + '::test_activation_accepts_the_vllm_036_release_line', source)
        self.assertIn(fixture, runner.test_files('portable'))
        self.assertFalse(any(node.startswith(fixture) for node in runner.selected_files('source', {})))

    def test_external_assets_require_explicit_inputs(self):
        expected = {
            'HY4_PD_PROXY_PATH': {'source', 'portable'},
            'DSV41_W4A8_CHECKPOINT': {'device', 'device-gfx938'},
            'RUN_HCU_HY4_IHC_GPU': {'device-gfx938'},
            'RUN_HCU_HUMMING_GPU': {'device', 'device-gfx938'},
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
            module, = [f.removesuffix('.py').replace('/', '.') for f in files if f in args]
            report.with_suffix('.json').write_text(json.dumps([[module, 'test_a']]))
            report.write_text(f'<testsuite><testcase classname="{module}" name="test_a"/></testsuite>')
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
