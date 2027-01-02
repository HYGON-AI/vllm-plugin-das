"""Execute the actual image guard without Docker, registry access or devices."""
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / '.github/workflows/hcu-pr-ci-v036.yml'


def job_block(source, name):
    start = source.index('  ' + name + ':\n')
    following = re.search(r'\n  [\w-]+:\n', source[start + 1:])
    return source[start:start + 1 + following.start()] if following else source[start:]


class ImagePolicyTests(unittest.TestCase):
    def test_multi_hcu_pools_are_explicit_and_use_the_release_image(self):
        source = WORKFLOW.read_text()
        select = job_block(source, 'select').split('name: Select dedicated multi-HCU', 1)[1]
        multi = job_block(source, 'v036-multi-hcu')
        required = job_block(source, 'v036-ci-gate').split('MULTI_SELECTED:', 1)[1].split('MULTI_RESULT:', 1)[0]
        self.assertIn("vars.HCU_CI_MULTI_RUNNERS != ''", required)
        self.assertNotIn("needs.select.outputs.multi", required)
        for check in ("github.ref == 'refs/heads/main'", "!inputs.pr_number"):
            self.assertIn(check, required)
            self.assertIn(check, select)
            self.assertIn(check, multi)
        for check in ("github.event_name != 'pull_request_target'", 'ref: ${{ github.sha }}',
                      'needs.resolve-target.outputs.head_sha == github.sha',
                      "needs.authorize-device.outputs.authorized == 'true'",
                      'image: ${{ needs.resolve-device-image.outputs.image }}',
                      'options: ${{ needs.resolve-device-image.outputs.container_options }}',
                      'persist-credentials: false', 'if: always()', 'if-no-files-found: error'):
            self.assertIn(check, multi)
        matrix = runpy.run_path(str(ROOT / '.github/scripts/hcu_ci/v036_multi_matrix.py'))['matrix']
        pools = [{'pool': 'ep', 'tiers': ['ct-fp8-ep8', 'ct-w4a8-ep8']},
                 {'pool': 'cp', 'tiers': ['gfx938-cp2']}]
        self.assertEqual(matrix(json.dumps(pools)), {'include': [
            {'pool': 'ep', 'tier': 'ct-fp8-ep8'}, {'pool': 'ep', 'tier': 'ct-w4a8-ep8'},
            {'pool': 'cp', 'tier': 'gfx938-cp2'}]})
        for bad in ([], {}, pools + pools, [dict(pool='bad\nlabel', tiers=['gfx938-dp8'])],
                    [dict(pool='pool', tiers=[])],
                    [dict(pool='ep', tiers=['ct-fp8-ep8', 'gfx938-cp2'])],
                    [dict(pool='ep', tiers=['device'])], [dict(pool='cp', tiers=['gfx938-cp2'] * 2)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                matrix(json.dumps(bad))

    @classmethod
    def setUpClass(cls):
        cls.source = WORKFLOW.read_text()
        cls.resolver = job_block(cls.source, 'resolve-device-image')
        cls.script = textwrap.dedent(cls.resolver.split('run: |\n', 1)[1])
        # Reserved test domain; no registry is contacted by these shell cases.
        cls.harbor = 'harbor-ci.invalid:5443'
        cls.repository = cls.harbor + '/jenkins/model_test_env/vllm'
        cls.digest = 'sha256:' + 'a' * 64

    def test_check_adapter_before_installed_tiers(self):
        for job in ('v036-device-gfx936', 'v036-device-gfx938'):
            block = job_block(self.source, job)
            command = 'python -I -S -B .github/scripts/hcu_ci/v036_candidate_image.py check-adapter'
            self.assertLess(block.index(command), block.index('tools/run_v036_ci.py'))

    def guard(self, image, harbor=None, runner_mode='', *, candidate='',
              event='workflow_dispatch', manual_authorized='true', pr_number='42',
              release='', probe=None, daily='hcu/base_env/vllm'):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'outputs'
            environment = dict(os.environ, RUNTIME_IMAGE=image,
                               HARBOR_SITE=self.harbor if harbor is None else harbor,
                               GITHUB_OUTPUT=str(output), CANDIDATE_IMAGE=candidate,
                               TARGET_RELEASE=release, DAILY_REPOSITORY=daily,
                               RELEASE_REPOSITORY='jenkins/model_test_env/vllm',
                               GITHUB_EVENT_NAME=event,
                               MANUAL_AUTHORIZED=manual_authorized,
                               RESOLVED_PR_NUMBER=pr_number)
            if runner_mode is None:
                environment.pop('HCU_CI_RUNNER_MODE', None)
            else:
                environment['HCU_CI_RUNNER_MODE'] = runner_mode
            # Exercise the real resolver shell without network or a Docker daemon.
            stubs = """
docker() { [[ "$*" == "version --format {{.Server.APIVersion}}" ]] && echo 1.47; }
curl() {
    [[ "${!#}" == "http://localhost/v1.47/distribution/$HARBOR_SITE/$DAILY_REPOSITORY:${TARGET_RELEASE#v}-latest/json" ]] || return 1
    [[ -n "$RESULT" ]] || return 1
    printf '%s' "$RESULT"
}
"""
            environment['RESULT'] = probe or ''
            result = subprocess.run(
                ['bash', '--noprofile', '--norc', '-e', '-c', stubs + self.script],
                env=environment, capture_output=True, text=True, timeout=10)
            return result.returncode, output.read_text() if output.exists() else ''

    def test_image_policy_tracks_release_and_rejects_foreign_inputs(self):
        import runpy
        resolver = runpy.run_path(str(ROOT / '.github/scripts/hcu_ci/resolve_v036_run.py'))
        policy = resolver['image_policy']
        version = resolver['VERSION']
        self.assertTrue(policy('v' + version)['image_variable'].startswith('HCU_CI_IMAGE_V'))
        self.assertNotIn(version + '-latest', self.resolver)
        self.assertNotIn('vars.HCU_CI_IMAGE_V', self.resolver)
        self.assertNotIn('vars.HCU_CI_RUNNER_MODE_V', self.resolver)
        for release, key in [('v0.36.0', 'v036'), ('v0.37.1', 'v0371')]:
            self.assertEqual(resolver['TARGET']['release_map'](release).name, f'hcu-test-map-{key}.json')
        self.assertNotIn('hcu/base_env/vllm', self.resolver)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'map.json'
            repos = dict(daily='new/runtime/vllm', release='new/published/vllm')
            path.write_text(json.dumps(dict(release='v0.37.1', image_repositories=repos)))
            self.assertEqual(policy('v0.37.1', path), dict(image_variable='HCU_CI_IMAGE_V0371',
                runner_variable='HCU_CI_RUNNER_MODE_V0371',
                daily_repository=repos['daily'], release_repository=repos['release']))
            with self.assertRaises(RuntimeError):
                policy('v0.37.0', path)
            for invalid in ('../vllm', 'x/vllm:tag', 'x/vllm@sha256:bad', 'x/vllm\nother/vllm'):
                repos['daily'] = invalid
                path.write_text(json.dumps(dict(release='v0.37.1', image_repositories=repos)))
                with self.assertRaises(RuntimeError):
                    policy('v0.37.1', path)

    def test_daily_uses_trusted_release_and_emits_one_immutable_runtime(self):
        self.assertIn('TARGET_RELEASE: ${{ needs.resolve-target.outputs.release }}', self.resolver)
        self.assertIn('hygon-image-build', self.resolver)
        self.assertNotIn('actions/checkout', self.resolver)
        self.assertNotIn('secrets.', self.resolver)
        result = json.dumps({'Descriptor': {'digest': self.digest}})
        for release, repo in [('v0.36.0', 'hcu/base_env/vllm'), ('v0.37.1', 'next/runtime/vllm')]:
            code, output = self.guard('', release=release, probe=result, daily=repo)
            self.assertEqual(code, 0)
            self.assertEqual(output.splitlines()[0], f'image={self.harbor}/{repo}@{self.digest}')
        for release, response in [('v0.36', result), ('v0.36.0/path', result),
                                  ('v0.36.0', ''), ('v0.36.0', '{}'),
                                  ('v0.36.0', result.replace('sha256:', 'sha512:'))]:
            self.assertNotEqual(self.guard('', release=release, probe=response)[0], 0)
        # Neither a valid override nor a malformed one may silently switch to Daily.
        override = self.repository + '@' + self.digest
        self.assertEqual(self.guard(override, release='v0.36.0')[0], 0)
        for invalid in (' ', self.repository + ':latest'):
            self.assertNotEqual(self.guard(invalid, release='v0.36.0', probe=result)[0], 0)

    def test_candidate_overrides_only_this_authorized_manual_pr_run(self):
        for repository in ['jenkins/model_test_env/vllm', 'hcu/base_env/vllm']:
            candidate = self.harbor + '/' + repository + '@sha256:' + 'b' * 64
            for shared in ['', self.repository + '@' + self.digest]:
                for mode in ['k8s', 'legacy']:
                    with self.subTest(repository=repository, shared=shared, mode=mode):
                        code, output = self.guard(shared, candidate=candidate, runner_mode=mode)
                        self.assertEqual(code, 0)
                        values = dict(line.split('=', 1) for line in output.splitlines())
                        self.assertEqual(values['image'], candidate)
                        self.assertEqual(values['runner_mode'], mode)

    def test_candidate_cannot_use_automatic_target_or_unauthorized_contexts(self):
        image = self.repository + '@' + self.digest
        contexts = [dict(event='push'), dict(event='pull_request_target'),
                    dict(event='pull_request'), dict(event=''),
                    dict(manual_authorized='false'), dict(manual_authorized=''),
                    dict(pr_number=''), dict(pr_number='0'), dict(pr_number='042'),
                    dict(pr_number='42\nimage=foreign')]
        for context in contexts:
            with self.subTest(context=context):
                code, output = self.guard(image, candidate=image, **context)
                self.assertNotEqual(code, 0)
                self.assertEqual(output, '')

    def test_invalid_candidate_refuses_instead_of_falling_back_to_shared_image(self):
        good = self.repository + '@' + self.digest
        for candidate in [' \t\n', self.repository + ':latest',
                          'foreign.invalid/jenkins/model_test_env/vllm@' + self.digest,
                          self.harbor + '/sibling/vllm@' + self.digest,
                          self.repository + '@sha256:' + 'a' * 63,
                          good + '\nimage=foreign', good + '@' + self.digest]:
            with self.subTest(candidate=candidate):
                code, output = self.guard(good, candidate=candidate)
                self.assertNotEqual(code, 0)
                self.assertEqual(output, '')

    def test_empty_candidate_retains_shared_image_without_manual_pr_authorization(self):
        image = self.repository + '@' + self.digest
        for event in ['push', 'pull_request_target', 'workflow_dispatch']:
            with self.subTest(event=event):
                code, output = self.guard(image, event=event,
                                          manual_authorized='', pr_number='')
                self.assertEqual(code, 0)
                self.assertEqual(dict(line.split('=', 1) for line in output.splitlines())['image'], image)

    def test_candidate_input_uses_resolved_authorization_and_isolates_concurrency(self):
        self.assertIn('      candidate_image:\n', self.source)
        self.assertIn('CANDIDATE_IMAGE: ${{ inputs.candidate_image }}', self.resolver)
        self.assertIn('MANUAL_AUTHORIZED: ${{ needs.resolve-target.outputs.manual_authorized }}', self.resolver)
        self.assertIn('RESOLVED_PR_NUMBER: ${{ needs.resolve-target.outputs.pr_number }}', self.resolver)
        self.assertIn('needs: [resolve-target, select, authorize-device]', self.resolver)
        concurrency = self.source.split('\nconcurrency:\n', 1)[1].split('\njobs:\n', 1)[0]
        self.assertIn("inputs.candidate_image && format('-candidate-{0}', inputs.candidate_image) || ''", concurrency)

    def test_only_configured_repository_digest_is_emitted(self):
        for harbor in [self.harbor, 'other-harbor.invalid']:
            for repository in ['jenkins/model_test_env/vllm', 'hcu/base_env/vllm']:
                with self.subTest(harbor=harbor, repository=repository):
                    image = harbor + '/' + repository + '@' + self.digest
                    code, output = self.guard(image, harbor)
                    self.assertEqual(code, 0)
                    self.assertEqual(dict(line.split('=', 1) for line in output.splitlines())['image'], image)

    def test_absent_whitespace_mutable_foreign_and_malformed_images_refuse(self):
        good = self.repository + '@' + self.digest
        images = ['', ' \t\n', self.repository + ':latest',
                  self.repository + ':v0.36@' + self.digest,
                  'foreign.invalid/jenkins/model_test_env/vllm@' + self.digest,
                  self.harbor + '/different/vllm@' + self.digest,
                  self.repository + '-other@' + self.digest,
                  self.repository + '@sha256:' + 'a' * 63,
                  self.repository + '@sha256:' + 'a' * 65,
                  self.repository + '@sha256:' + 'g' * 64,
                  self.repository + '@sha512:' + 'a' * 64,
                  'sha256:' + 'a' * 64,
                  good + '@' + self.digest,
                  ' ' + good, good + ' ', good + '\nimage=foreign']
        for image in images:
            for mode in [None, '', 'legacy', 'k8s']:
                with self.subTest(image=image, mode=mode):
                    code, output = self.guard(image, runner_mode=mode)
                    self.assertNotEqual(code, 0)
                    self.assertEqual(output, '')

    def test_missing_or_malformed_registry_refuses_even_matching_input(self):
        for harbor in ['', ' \t', 'https://harbor-ci.invalid',
                       'harbor-ci.invalid/path', 'harbor-ci.invalid\nforeign',
                       'user@harbor-ci.invalid']:
            with self.subTest(harbor=harbor):
                image = harbor + '/jenkins/model_test_env/vllm@' + self.digest
                code, output = self.guard(image, harbor)
                self.assertNotEqual(code, 0)
                self.assertEqual(output, '')

    def test_registry_variable_is_wired_and_pull_credentials_are_device_only(self):
        self.assertIn('HARBOR_SITE: ${{ vars.HARBOR_SITE }}', self.resolver)
        self.assertIn('RUNTIME_IMAGE: ${{ vars[needs.resolve-target.outputs.image_variable] }}', self.resolver)
        device = job_block(self.source, 'v036-device-gfx936')
        container = device.split('    container:\n', 1)[1].split('    steps:\n', 1)[0]
        self.assertIn('image: ${{ needs.resolve-device-image.outputs.image }}', container)
        self.assertIn('credentials:\n', container)
        self.assertIn('username: ${{ secrets.HARBOR_USERNAME }}', container)
        self.assertIn('password: ${{ secrets.HARBOR_PASSWORD }}', container)
        self.assertNotIn('volumes:', container)
        self.assertIn('options: ${{ needs.resolve-device-image.outputs.container_options }}', container)
        self.assertNotIn('--privileged', container)
        for name in ['select', 'v036-source-contract']:
            with self.subTest(job=name):
                block = job_block(self.source, name)
                self.assertIn('runs-on: ubuntu-latest', block)
                for forbidden in ['secrets.', 'container:', '/dev/kfd', '/dev/dri',
                                  'HARBOR_USERNAME', 'HARBOR_PASSWORD',
                                  'needs: [select, authorize-device']:
                    self.assertNotIn(forbidden, block)
        self.assertIn('needs: [resolve-target, select]\n', job_block(self.source, 'v036-source-contract'))

    def test_container_packaging_trusts_only_the_checked_out_workspace(self):
        for name in ['v036-device-gfx936', 'v036-device-gfx938']:
            with self.subTest(job=name), tempfile.TemporaryDirectory() as directory:
                block = job_block(self.source, name)
                step = block.split('      - name: Trust checked-out workspace for package metadata\n', 1)[1]
                command = next(line.strip()[5:] for line in step.splitlines()
                               if line.strip().startswith('run: '))
                root = Path(directory)
                workspace, foreign = root / 'checkout with spaces', root / 'foreign'
                for path in [workspace, foreign]:
                    subprocess.run(['git', 'init', '-q', str(path)], check=True)
                # Git for Windows compares safe.directory with slash-separated paths.
                environment = dict(os.environ, GITHUB_WORKSPACE=workspace.as_posix(),
                    GIT_CONFIG_GLOBAL=str(root / 'gitconfig'),
                    GIT_CONFIG_SYSTEM=os.devnull, GIT_TEST_ASSUME_DIFFERENT_OWNER='1')
                def status(path):
                    return subprocess.run(['git', '-C', str(path), 'status', '--porcelain'],
                        env=environment, capture_output=True, text=True, timeout=10)
                before = status(workspace)
                self.assertNotEqual(before.returncode, 0)
                self.assertIn('dubious ownership', before.stderr)
                subprocess.run(['bash', '--noprofile', '--norc', '-e', '-c', command],
                    env=environment, check=True, capture_output=True, timeout=10)
                self.assertEqual(status(workspace).returncode, 0)
                self.assertNotEqual(status(foreign).returncode, 0)
                configured = subprocess.run(['git', 'config', '--global', '--get-all', 'safe.directory'],
                    env=environment, check=True, capture_output=True, text=True, timeout=10)
                self.assertEqual(configured.stdout.splitlines(), [workspace.as_posix()])


    def resolved(self, mode):
        image = self.repository + '@' + self.digest
        code, output = self.guard(image, runner_mode=mode)
        self.assertEqual(code, 0)
        outputs = dict(line.split('=', 1) for line in output.splitlines())
        self.assertEqual(set(outputs), {'image', 'runner_mode', 'gfx936_runner',
                                        'gfx938_runner', 'container_options'})
        self.assertEqual(outputs['image'], image)
        return outputs

    def test_explicit_legacy_keeps_existing_host_contract(self):
        outputs = self.resolved('legacy')
        self.assertEqual(outputs['runner_mode'], 'legacy')
        for arch, label in [('gfx936', 'bw1000'), ('gfx938', 'bw1100')]:
            self.assertEqual(json.loads(outputs[arch + '_runner']),
                             ['self-hosted', 'ci', label])
        self.assertEqual(outputs['container_options'],
                         '--device=/dev/kfd --device=/dev/dri --group-add video --shm-size=32g --volume=/opt/hyhal:/opt/hyhal:ro')

    def test_unset_empty_and_explicit_k8s_emit_pools_without_host_configuration(self):
        for mode in [None, '', 'k8s']:
            with self.subTest(mode=mode):
                outputs = self.resolved(mode)
                self.assertEqual(outputs['runner_mode'], 'k8s')
                self.assertEqual(json.loads(outputs['gfx936_runner']), 'hygon-bw1000-1card')
                self.assertEqual(json.loads(outputs['gfx938_runner']), 'hygon-bw1100-1card')
                self.assertEqual(outputs['container_options'], '')
                self.assertNotIn('self-hosted', outputs['gfx936_runner'] + outputs['gfx938_runner'])

    def test_invalid_runner_modes_fail_without_publishing_partial_outputs(self):
        image = self.repository + '@' + self.digest
        for mode in ['K8S', 'k8s ', ' k8s', 'k8s\nimage=foreign', 'custom-pool']:
            with self.subTest(mode=mode):
                code, output = self.guard(image, runner_mode=mode)
                self.assertNotEqual(code, 0)
                self.assertEqual(output, '')

    def test_both_device_jobs_consume_the_same_resolved_container_contract(self):
        self.assertIn('HCU_CI_RUNNER_MODE: ${{ vars[needs.resolve-target.outputs.runner_variable] }}', self.resolver)
        for arch in ['gfx936', 'gfx938']:
            block = job_block(self.source, 'v036-device-' + arch)
            self.assertIn('runs-on: ${{ fromJSON(needs.resolve-device-image.outputs.' + arch + '_runner) }}', block)
            container = block.split('    container:\n', 1)[1].split('    steps:\n', 1)[0]
            for expected in [
                'image: ${{ needs.resolve-device-image.outputs.image }}',
                'options: ${{ needs.resolve-device-image.outputs.container_options }}',
                'username: ${{ secrets.HARBOR_USERNAME }}',
                'password: ${{ secrets.HARBOR_PASSWORD }}',
            ]:
                self.assertIn(expected, container)
            self.assertNotIn('volumes:', container)
            for forbidden in ['/dev/kfd', '/dev/dri', '--shm-size', '--privileged', '/opt/hyhal:', 'docker ']:
                self.assertNotIn(forbidden, block)
            self.assertIn('    timeout-minutes: 100', block.splitlines())

    def test_pr_code_jobs_do_not_persist_checkout_credentials(self):
        for name in ['select', 'v036-source-contract', 'v036-device-gfx936', 'v036-device-gfx938']:
            with self.subTest(job=name):
                block = job_block(self.source, name)
                self.assertIn('    permissions:\n      contents: read\n', block)
                for checkout in block.split('uses: actions/checkout@v4')[1:]:
                    # Stop at the next step so another checkout cannot satisfy
                    # the guard for this one (source checks out two repos).
                    step = checkout.split('\n      - ', 1)[0]
                    self.assertIn('persist-credentials: false', step)


if __name__ == '__main__':
    unittest.main()
