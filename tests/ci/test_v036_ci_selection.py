"""Release-scoped CI contracts; stdlib only, no GPU/framework imports."""
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '.github/scripts/hcu_ci'))
from select_v036_tests import select_jobs
from select_hcu_tests import _load_config, _git_changed_paths, DEFAULT_CONFIG, select_jobs as legacy_select

EXPECTED = {'v036-source-contract', 'v036-device-gfx936', 'v036-device-gfx938'}


class SelectionTests(unittest.TestCase):
    def test_registration_checks_explicit_functions_without_importing_tests(self):
        from verify_v036_registration import verify
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = 'tests/vllm036/test_device.py'
            test = root / name
            test.parent.mkdir(parents=True)
            test.write_text('raise RuntimeError("do not import device tests")\n'
                            'def test_graph(): pass\n'
                            'async def test_async(): pass\n', encoding='utf-8')
            tiers = {'device': [name], 'qualify-gfx936': [
                name + '::test_graph', name + '::test_async']}
            verify(root, tiers)
            test.write_text('def test_renamed(): pass\n'
                            'class TestNested:\n    def test_graph(self): pass\n'
                            'async def test_async(): pass\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'qualify-gfx936.*::test_graph'):
                verify(root, tiers)

    def test_registration_rejects_unmapped_missing_and_duplicate_tests(self):
        from verify_v036_registration import verify
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = 'tests/vllm036/nested/test_new.py'
            (root / name).parent.mkdir(parents=True)
            (root / name).touch()
            verify(root, {'device': [name], 'device-gfx938': [name]})
            for tiers in ({}, {'portable': []}, {'device': [name, name]},
                          {'source': [name, 'missing.py']},
                          {'qualify-gfx936': [name + '::test_one']}):
                with self.subTest(tiers=tiers), self.assertRaises(ValueError):
                    verify(root, tiers)

    def ids(self, paths, **kwargs):
        result = select_jobs(paths, **kwargs)
        self.assertEqual({j['id'] for j in result['jobs']}, EXPECTED)
        return result

    def test_cpu_selection_jobs_install_version_parser_first(self):
        # The mixed-tier subprocess tests exercise the real PEP 440 parser.
        for workflow in ('hcu-pr-source-v036.yml', 'hcu-pr-ci-v036.yml'):
            with self.subTest(workflow=workflow):
                source = (ROOT / '.github/workflows' / workflow).read_text()
                setup = source[:source.index('python -B -m unittest discover -s tests/ci')]
                job = setup.rsplit('runs-on:', 1)[-1]
                self.assertRegex(job, r'python -m pip install [^\n]*\bpackaging\b')

    def test_packaged_triton_forwarder_resolves_to_source(self):
        src = ROOT / 'adapter_extension/src'
        alias = src / 'triton_tmp_dir/minimax31_prefill_triton.py'
        owner = src / 'hcu_vllm_das/parallel/minimax31_prefill_triton.py'
        self.assertTrue(alias.is_file(), f'Missing or dangling link: {alias}')
        self.assertEqual(alias.read_bytes(), owner.read_bytes(),
                         'Restore Git symlinks or extract git archive on Linux')

    def test_original_zero_selection_counterexamples(self):
        for path in ['adapter_extension/src/hcu_vllm_das/attention/e5m2_scales.py',
                     'adapter_extension/src/hcu_vllm_das/environment.py']:
            with self.subTest(path=path):
                old, _, fallback = legacy_select(_load_config(DEFAULT_CONFIG), [path])
                self.assertEqual(old, [])
                self.assertFalse(fallback)
                new = self.ids([path])
                self.assertFalse(new['fallback'])

    def test_every_delivered_python_file_selects_both_tiers(self):
        paths = list((ROOT / 'adapter_extension/src').rglob('*.py'))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path):
                self.ids([path.relative_to(ROOT).as_posix()])

    def test_all_unknown_executable_paths_fallback(self):
        for path in ['new/provider.py', 'new/native.cc', 'future/BUILD',
                     'docs/probe.py', 'requirements-new.txt', 'new/policy.json']:
            with self.subTest(path=path):
                result = self.ids([path])
                # requirements files are explicitly mapped; the rest are unknown.
                if not path.startswith('requirements'):
                    self.assertTrue(result['fallback'])
                    self.assertEqual(result['unmapped_paths'], [path])

    def test_docs_empty_and_full(self):
        self.assertEqual(select_jobs([])['jobs'], [])
        self.assertTrue(select_jobs(['docs/guide.md'])['docs_only'])
        self.assertEqual(select_jobs(['README.md'])['jobs'], [])
        self.ids(['README.md'], full=True)
        self.ids([], accuracy=True)

    def test_ci_changes_expand_and_mixed_docs_do_not_hide_code(self):
        self.ids(['.github/scripts/hcu_ci/select_hcu_tests.py'])
        self.ids(['README.md', 'unknown.py'])
        self.ids(['tests/vllm036/test_rms_compile_cache.py'])

    def test_cli_routes_release_and_exports_real_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = Path(directory) / 'paths'; output = Path(directory) / 'outputs'
            paths.write_text('adapter_extension/src/hcu_vllm_das/environment.py\n')
            result = subprocess.run([sys.executable, '-B', str(ROOT / '.github/scripts/hcu_ci/select_hcu_tests.py'),
                '--release', 'v0.36.0', '--paths-from', str(paths), '--github-output', str(output)],
                capture_output=True, text=True, check=True)
            self.assertEqual({j['id'] for j in json.loads(result.stdout)['jobs']}, EXPECTED)
            self.assertIn('has_jobs=true', output.read_text())

    def test_cli_uses_explicit_release_config_and_rejects_invalid_config(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'config.json'
            paths = Path(directory) / 'paths'
            paths.write_text('custom-note.txt\n')
            original = json.loads((ROOT / '.github/configs/hcu-test-map-v036.json').read_text())
            original['docs_only_patterns'] = ['custom-note.txt']
            config.write_text(json.dumps(original))
            command = [sys.executable, '-B', str(ROOT / '.github/scripts/hcu_ci/select_hcu_tests.py'),
                       '--release', 'v0.36.0', '--config', str(config), '--paths-from', str(paths)]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertTrue(json.loads(result.stdout)['docs_only'])
            self.assertEqual(json.loads(result.stdout)['jobs'], [])
            config.write_text('{}')
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('invalid v0.36 release job/fallback contract', result.stderr)
            self.assertEqual(result.stdout, '')

    def test_release_diff_includes_deleted_paths_without_changing_legacy(self):
        with patch('select_hcu_tests.subprocess.run') as run:
            run.return_value = subprocess.CompletedProcess([], 0, 'removed.py\n', '')
            _git_changed_paths('base', 'head', include_deleted=True)
            self.assertIn('--diff-filter=ACDMRTUXB', run.call_args.args[0])
            self.assertIn('--no-renames', run.call_args.args[0])
            _git_changed_paths('base', 'head')
            self.assertIn('--diff-filter=ACMRTUXB', run.call_args.args[0])
            self.assertNotIn('--no-renames', run.call_args.args[0])

    def test_both_device_tiers_run_public_int8_loading_and_graph_contracts(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import test_files
        expected = {'tests/vllm036/test_aiter_int8_public_hcu.py',
                    'tests/vllm036/test_aiter_ct_w4a8_tp_hcu.py',
                    'tests/vllm036/test_ct_int8_ll_hcu.py',
                    'tests/vllm036/test_aiter_int8_ct_graph_hcu.py'}
        for tier in ('device', 'device-gfx938'):
            with self.subTest(tier=tier):
                self.assertTrue(expected.issubset(test_files(tier)))

    def test_situ_graph_runs_once_on_both_hcu_tiers(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import test_files
        suite = 'tests/vllm036/test_slimquant_situ_hcu.py'
        for tier in ('device', 'device-gfx938'):
            self.assertEqual(test_files(tier).count(suite), 1)
        for tier in ('source', 'portable'):
            self.assertNotIn(suite, test_files(tier))

    def test_attention_runs_on_both_devices_and_units_stay_portable(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import test_files
        devices = ('tests/vllm036/test_flash_attention_hcu.py',
                   'tests/vllm036/test_flash_batch_invariance_hcu.py',
                   'tests/vllm036/test_paged_attention_hcu.py',
                   'tests/vllm036/test_dense_varlen_hcu.py')
        unit = 'tests/vllm036/test_paged_attention.py'
        for tier in ('device', 'device-gfx938'):
            files = test_files(tier)
            for device in devices:
                self.assertEqual(files.count(device), 1)
            self.assertNotIn(unit, test_files(tier))
        self.assertIn(unit, test_files('portable'))
        for device in devices:
            self.assertNotIn(device, test_files('portable'))

    def test_qwen_cpu_and_device_contracts_reach_their_standard_tiers(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import test_files
        for name in ('gdn_prefill', 'gdn_decode', 'gdn_conv1d',
                     'gemma_rms_norm', 'rms_norm_gated'):
            cpu, device = (f'tests/vllm036/test_{name}{suffix}.py'
                           for suffix in ('', '_hcu'))
            self.assertIn(cpu, test_files('portable'))
            self.assertNotIn(device, test_files('portable'))
            for tier in ('device', 'device-gfx938'):
                self.assertEqual(test_files(tier).count(device), 1)
                self.assertNotIn(cpu, test_files(tier))
        for tier in ('device', 'device-gfx938'):
            self.assertEqual(test_files(tier).count('tests/vllm036/test_gdn_lifecycle_hcu.py'), 1)
        for name in ('test_qwen_gdn_model_routing.py', 'test_rms_norm_gated_opcheck.py'):
            path = f'tests/vllm036/{name}'
            self.assertIn(path, test_files('portable'))
            for tier in ('device', 'device-gfx938'):
                self.assertNotIn(path, test_files(tier))

    def test_e4m3_model_geometry_suite_runs_on_gfx938(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import test_files
        self.assertIn('tests/vllm036/test_e4m3_attention_hcu.py', test_files('device-gfx938'))
        self.assertNotIn('tests/vllm036/test_e4m3_attention_hcu.py', test_files('device'))
        self.assertNotIn('tests/vllm036/test_e5m2_scales_hcu.py', test_files('device-gfx938'))
        self.assertNotIn('tests/vllm036/test_e4m3_attention_hcu.py', test_files('portable'))

    def test_qwen4_qsa_numerics_and_replay_run_on_both_devices(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import test_files
        suite = 'tests/vllm036/test_qwen4_qsa_hcu.py'
        for tier in ('device', 'device-gfx938'):
            with self.subTest(tier=tier):
                self.assertEqual(test_files(tier).count(suite), 1)
        for tier in ('portable', 'source'):
            with self.subTest(tier=tier):
                self.assertNotIn(suite, test_files(tier))

    def test_router_numeric_graph_contract_runs_only_on_gfx938(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import _has_hcu_contracts, test_files
        policy = 'tests/vllm036/test_router_fusion_policy.py'
        numeric = 'tests/vllm036/gfx938/test_router_fusion_hcu.py'
        self.assertIn(policy, test_files('portable'))
        for tier in ('device', 'device-gfx938'):
            self.assertNotIn(policy, test_files(tier))
        self.assertTrue(_has_hcu_contracts(ROOT / numeric))
        self.assertEqual(test_files('device-gfx938').count(numeric), 1)
        for tier in ('portable', 'device', 'source'):
            self.assertNotIn(numeric, test_files(tier))

    def test_distill_qwen_numerics_and_replay_run_on_both_devices(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import test_files
        suite = 'tests/vllm036/test_distill_qwen_dense_hcu.py'
        for tier in ('device', 'device-gfx938'):
            with self.subTest(tier=tier):
                self.assertEqual(test_files(tier).count(suite), 1)
        self.assertIn('tests/vllm036/test_distill_qwen_dense.py', test_files('portable'))
        self.assertNotIn(suite, test_files('portable'))
        self.assertNotIn(suite, test_files('source'))

    def test_hy41_target_audit_and_installed_decoder_share_both_device_tiers(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import test_files
        suite = 'tests/vllm036/test_hy41_flash.py'
        for tier in ('portable', 'device', 'device-gfx938'):
            with self.subTest(tier=tier):
                self.assertEqual(test_files(tier).count(suite), 1)
        self.assertNotIn(suite, test_files('source'))

    def test_result_gate_rejects_skip_xfail_empty_failure_and_error(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import validate_result, test_files
        self.assertTrue(test_files('source'))
        deepgemm = 'tests/vllm036/gfx938/test_dsv41_deepgemm_hcu.py'
        self.assertIn(deepgemm, test_files('device-gfx938'))
        self.assertNotIn(deepgemm, test_files('device'))
        self.assertNotIn(deepgemm, test_files('portable'))
        self.assertEqual(set(test_files('device')), {
            p.relative_to(ROOT).as_posix() for p in (ROOT / 'tests/vllm036').glob('*_hcu.py')
            if p.name != 'test_e4m3_attention_hcu.py'
        } | {
            p.relative_to(ROOT).as_posix() for p in (ROOT / 'tests/vllm036/gfx936').glob('*_hcu.py')
        } | {'tests/vllm036/test_slimquant.py',
             'tests/models/hy_v4/test_flash_dfly_expanded_query.py',
             'tests/vllm036/test_minimax31_shared_w8a8_gpu.py',
             'tests/vllm036/test_pcp_short_extend.py',
             'tests/vllm036/test_glm5next_kpool.py',
             'tests/vllm036/test_offline_eplb_roundtrip.py',
             'tests/vllm036/test_bw1000_diffkv.py',
             'tests/vllm036/test_minimax31_prefill_gpu.py',
             'tests/vllm036/test_minimax31_online_markov.py',
             'tests/vllm036/test_dsv4_decode.py',
             'tests/vllm036/test_dsv4_prefill.py',
             'tests/vllm036/test_dsv4_slimquant.py',
             'tests/vllm036/test_hy4_dfly_synthetic_config.py',
             'tests/vllm036/test_hy41_flash.py',
             'tests/vllm036/test_hy4_standalone_gate_flags.py',
             'tests/vllm036/test_hy4_replica_distribution_gpu.py',
             'tests/vllm036/test_hy4_prefill_workspace_gpu.py',
             'tests/vllm036/test_minimax31_ll_gpu.py',
             'tests/vllm036/test_nn_sharded_export.py',
             'tests/vllm036/test_dsv41_dspark_context_kv.py'})
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / 'junit.xml'
            for text in ['<testsuites/>', '<testsuite><testcase><skipped/></testcase></testsuite>',
                         '<testsuite><testcase><failure/></testcase></testsuite>',
                         '<testsuite><testcase><error/></testcase></testsuite>']:
                report.write_text(text)
                with self.assertRaises(ValueError):
                    validate_result(report)
            report.write_text('<testsuite><testcase name="real"/></testsuite>')
            validate_result(report)

    def test_nn_checkpoint_staging_runs_on_both_devices_and_portable(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import test_files
        suite = 'tests/vllm036/test_nn_sharded_export.py'
        for tier in ('device', 'device-gfx938', 'portable'):
            with self.subTest(tier=tier):
                self.assertEqual(test_files(tier).count(suite), 1)
        self.assertNotIn(suite, test_files('source'))

    def test_active_indexpool_contract_runs_only_in_device_tier(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import test_files
        suites = list((ROOT / 'tests/vllm036').glob('test_hyv4_flash_active_indexpool*.py'))
        self.assertEqual(len(suites), 1)
        suite = suites[0].relative_to(ROOT).as_posix()
        self.assertNotIn(suite, test_files('portable'))
        self.assertIn(suite, test_files('device'))

    def test_workflow_is_release_scoped_and_keeps_cpu_device_separate(self):
        source = (ROOT / '.github/workflows/hcu-pr-ci-v036.yml').read_text()
        self.assertIn('--release "$RELEASE_REF"', source)
        self.assertIn('RELEASE_REF: ${{ needs.resolve-target.outputs.release }}', source)
        self.assertIn('ref: ${{ needs.resolve-target.outputs.upstream_sha }}', source)
        self.assertIn('vars[needs.resolve-target.outputs.image_variable]', source)
        self.assertNotIn('HCU_CI_IMAGE_V036', source)
        self.assertNotIn('HCU_CI_IMAGE_V0281', source)
        self.assertIn('\n  pull_request_target:\n', source)
        self.assertNotIn('\n  pull_request:\n', source)
        for job in EXPECTED:
            self.assertIn(job + ':', source)

    def test_release_target_is_literal_and_cannot_execute_package_code(self):
        from vllm_target import read_target
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'version.py'
            source = ("raise AssertionError('must not import')\n"
                      "TARGET_VLLM_RELEASE = (1, 2, 3)\n"
                      "VLLM_UPSTREAM_COMMIT = '" + 'b' * 40 + "'\n")
            path.write_text(source)
            self.assertEqual(read_target(path), ('1.2.3', 'b' * 40))
            for broken in (source.replace('1, 2, 3', 'True, 2, 3'),
                           source.replace('b' * 40, 'main'),
                           source.replace('(1, 2, 3)', 'load_version()'),
                           source + "TARGET_VLLM_RELEASE = (0, 1, 2)\n"):
                path.write_text(broken)
                with self.assertRaises(ValueError):
                    read_target(path)

    def test_source_runner_does_not_discover_a_legacy_platform_plugin(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        import run_v036_ci
        with patch.dict('os.environ', {'VLLM_PLUGINS': 'legacy_platform',
                                      'PYTHONPATH': '/old/vllm', 'PYTHONNOUSERSITE': '0',
                                      'VLLM_TARGET_ROOT': str(ROOT)}), \
             patch.object(sys, 'argv', ['run_v036_ci.py', '--tier', 'source']), \
             patch.object(run_v036_ci, 'validate_result'), \
             patch.object(run_v036_ci.subprocess, 'run') as run:
            run.return_value = subprocess.CompletedProcess([], 0)
            self.assertEqual(run_v036_ci.main(), 0)
            self.assertEqual(run.call_count, 1)
            for call in run.call_args_list:
                self.assertEqual(call.kwargs['env']['VLLM_PLUGINS'], 'hcu_adapter')
                self.assertEqual(call.kwargs['env']['HCU_ADAPTER_HOST'], 'none')
                self.assertNotIn('PYTHONPATH', call.kwargs['env'])
                self.assertEqual(call.kwargs['env']['PYTHONNOUSERSITE'], '1')

    def test_docs_under_mapped_directory_are_docs_only(self):
        result = select_jobs(['adapter_extension/README.md'])
        self.assertTrue(result['docs_only'])
        self.assertEqual(result['jobs'], [])

    def test_public_selector_is_run_as_explicit_portable_cases(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        from run_v036_ci import PUBLIC_SELECTOR_CASES, PUBLIC_SELECTOR_TEST, test_files
        self.assertEqual(len(PUBLIC_SELECTOR_CASES), 11)
        self.assertNotIn(PUBLIC_SELECTOR_TEST, test_files('portable'))


if __name__ == '__main__':
    unittest.main()
