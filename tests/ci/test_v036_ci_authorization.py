"""Exercise the reused HCU authorization policy and actual release gate script."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest
import urllib.error
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    'v036_authorization',
    ROOT / '.github/scripts/hcu_ci/check_hcu_ci_authorization.py')
AUTH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUTH)
RESOLVER_SPEC = importlib.util.spec_from_file_location(
    'v036_run_resolver', ROOT / '.github/scripts/hcu_ci/resolve_v036_run.py')
RESOLVER = importlib.util.module_from_spec(RESOLVER_SPEC)
RESOLVER_SPEC.loader.exec_module(RESOLVER)
DISPATCH_SPEC = importlib.util.spec_from_file_location(
    'v036_pr_dispatch', ROOT / '.github/scripts/hcu_ci/v036_pr_dispatch.py')
DISPATCH = importlib.util.module_from_spec(DISPATCH_SPEC)
DISPATCH_SPEC.loader.exec_module(DISPATCH)


class AuthorizationTests(unittest.TestCase):
    def authorize(self, author_permission, *, ready=False,
                  label_permission='write', api_failure=False,
                  action='labeled', event_label='ready-hcu', sender='reviewer'):
        event = {'action': action, 'label': {'name': event_label}, 'sender': {'login': sender},
                 'pull_request': {
                     'number': 42, 'user': {'login': 'contributor'},
                     'labels': [{'name': 'ready-hcu'}] if ready else []}}

        def github(url, token):
            if api_failure:
                raise AUTH.AuthorizationError('test API unavailable')
            if url.endswith('/collaborators/contributor/permission'):
                return {'permission': author_permission}
            if url.endswith('/collaborators/reviewer/permission'):
                return {'permission': label_permission}
            if '/issues/42/events?' in url:
                return [{'event': 'labeled', 'label': {'name': 'ready-hcu'},
                         'actor': {'login': 'reviewer'}}] if url.endswith('page=1') else []
            self.fail('Unexpected API path')

        with tempfile.TemporaryDirectory() as directory:
            event_path = Path(directory) / 'event.json'
            output_path = Path(directory) / 'outputs'
            event_path.write_text(json.dumps(event))
            environment = {'GITHUB_EVENT_PATH': str(event_path),
                           'GITHUB_OUTPUT': str(output_path),
                           'GITHUB_REPOSITORY': 'test/repository',
                           'GITHUB_API_URL': 'https://api.invalid',
                           'GITHUB_TOKEN': 'test-token'}
            with patch.dict(os.environ, environment, clear=True), \
                    patch.object(AUTH, '_github_json', side_effect=github), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                result = AUTH.main()
            outputs = dict(line.split('=', 1) for line in
                           output_path.read_text().splitlines()) if output_path.exists() else {}
            return result, outputs

    def test_trusted_authors_are_auto_authorized_without_label(self):
        for permission in ['admin', 'maintain', 'write', 'triage']:
            with self.subTest(permission=permission):
                result, output = self.authorize(permission)
                self.assertEqual(result, 0)
                self.assertEqual(output['authorized'], 'true')
                self.assertEqual(output['ready'], 'auto')

    def test_untrusted_author_without_label_stays_locked(self):
        result, output = self.authorize('read')
        self.assertEqual(result, 0)
        self.assertEqual(output['authorized'], 'false')

    def test_trusted_label_actor_authorizes_external_author(self):
        result, output = self.authorize('read', ready=True)
        self.assertEqual(result, 0)
        self.assertEqual(output['authorized'], 'true')
        self.assertEqual(output['actor'], 'reviewer')

    def test_stale_ready_label_does_not_authorize_a_later_head(self):
        for action in ['opened', 'synchronize', 'reopened', 'ready_for_review',
                       'unlabeled']:
            with self.subTest(action=action):
                result, output = self.authorize('read', ready=True, action=action)
                self.assertEqual(result, 0)
                self.assertEqual(output['authorized'], 'false')
                self.assertEqual(output['ready'], 'false')

    def test_unrelated_labeled_event_does_not_authorize(self):
        result, output = self.authorize('read', ready=True, event_label='bug')
        self.assertEqual(result, 0)
        self.assertEqual(output['authorized'], 'false')

    def test_untrusted_label_actor_and_api_failure_fail_closed(self):
        for options in [{'ready': True, 'label_permission': 'read'},
                        {'ready': True, 'sender': 'other'},
                        {'api_failure': True}]:
            with self.subTest(options=options):
                result, output = self.authorize('read', **options)
                self.assertNotEqual(result, 0)
                self.assertNotEqual(output.get('authorized'), 'true')


class ReleaseGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (ROOT / '.github/workflows/hcu-pr-ci-v036.yml').read_text()
        block = source.split('- name: Require each selected stage to pass\n', 1)[1]
        cls.script = textwrap.dedent(block.split('run: |\n', 1)[1])
        cls.good = dict(RESOLVE_RESULT='success', SELECT_RESULT='success', HAS_JOBS='true', SOURCE_RESULT='success',
                        AUTH_RESULT='success', AUTHORIZED='true',
                        IMAGE_RESULT='success', DEVICE_RESULT='success', GFX938_RESULT='success')

    def gate(self, **overrides):
        return subprocess.run(['bash', '--noprofile', '--norc', '-e', '-c', self.script],
                              env={**os.environ, 'GITHUB_EVENT_NAME': 'push', **self.good, **overrides},
                              capture_output=True, text=True).returncode

    def test_multi_hcu_gate_only_accepts_selected_success(self):
        self.assertEqual(self.gate(MULTI_SELECTED='false', MULTI_RESULT='skipped'), 0)
        self.assertEqual(self.gate(MULTI_SELECTED='true', MULTI_RESULT='success'), 0)
        for result in ('failure', 'cancelled', 'skipped', ''):
            with self.subTest(result=result):
                self.assertNotEqual(self.gate(MULTI_SELECTED='true', MULTI_RESULT=result), 0)

    def test_pr_gate_needs_the_confirmed_child(self):
        values = dict(GITHUB_EVENT_NAME='pull_request_target', SOURCE_RESULT='skipped',
                      IMAGE_RESULT='skipped', DEVICE_RESULT='skipped', GFX938_RESULT='skipped',
                      DISPATCH_RESULT='success', CONFIRM_RESULT='success')
        self.assertEqual(self.gate(**values), 0)
        for field in ('DISPATCH_RESULT', 'CONFIRM_RESULT', 'AUTH_RESULT'):
            for status in ('failure', 'cancelled', 'skipped', ''):
                self.assertNotEqual(self.gate(**{**values, field: status}), 0)

    def test_only_completed_selected_pipeline_or_docs_only_pass(self):
        self.assertEqual(self.gate(), 0)
        self.assertEqual(self.gate(HAS_JOBS='false', SOURCE_RESULT='skipped',
                                  AUTH_RESULT='skipped', AUTHORIZED='',
                                  IMAGE_RESULT='skipped', DEVICE_RESULT='skipped', GFX938_RESULT='skipped'), 0)

    def test_failed_cancelled_skipped_or_unauthorized_selected_stage_fails(self):
        for field in ['RESOLVE_RESULT', 'SELECT_RESULT', 'SOURCE_RESULT', 'AUTH_RESULT',
                      'IMAGE_RESULT', 'DEVICE_RESULT', 'GFX938_RESULT']:
            for result in ['failure', 'cancelled', 'skipped', '']:
                with self.subTest(field=field, result=result):
                    self.assertNotEqual(self.gate(**{field: result}), 0)
        self.assertNotEqual(self.gate(HAS_JOBS='false', RESOLVE_RESULT='failure'), 0)
        for values in [{'AUTHORIZED': 'false'}, {'AUTHORIZED': ''}, {'HAS_JOBS': ''},
                       {'HAS_JOBS': 'false', 'SELECT_RESULT': 'failure'}]:
            with self.subTest(values=values):
                self.assertNotEqual(self.gate(**values), 0)


class ManualPrTests(unittest.TestCase):
    def setUp(self):
        self.head, self.base = 'a' * 40, 'b' * 40
        self.environment = dict(GITHUB_EVENT_NAME='workflow_dispatch',
            GITHUB_REPOSITORY='test/repository', GITHUB_REF='refs/heads/main',
            GITHUB_SHA=self.base, GITHUB_ACTOR='reviewer')
        self.event = {'inputs': {'pr_number': '42', 'expected_head': self.head}}
        self.pull = dict(number=42, state='open', head={'sha': self.head},
            base={'sha': self.base, 'ref': 'main',
                  'repo': {'full_name': 'test/repository'}},
            labels=[{'name': 'ready-hcu'}], user={'login': 'external'})
        self.permission = 'write'
        self.calls = []

    def github(self, path):
        self.calls.append(path)
        if path == '/repos/test/repository/pulls/42':
            return self.pull
        if path == '/repos/test/repository/collaborators/reviewer/permission':
            return {'permission': self.permission}
        self.fail('unexpected API request: ' + path)

    def resolve(self):
        return RESOLVER.resolve(self.event, self.environment, self.github)

    def test_explicit_trusted_dispatch_binds_external_pr_head(self):
        for permission in ['write', 'maintain', 'admin', 'triage']:
            self.permission = permission
            output = self.resolve()
            self.assertEqual(output, dict(head_sha=self.head, base_sha=self.base,
                pr_number='42', manual_authorized='true', release='v0.36.0'))
        self.assertNotIn('external/permission', '\n'.join(self.calls))

    def test_stale_head_is_rejected_before_authorization(self):
        self.pull['head']['sha'] = 'c' * 40
        with self.assertRaisesRegex(RESOLVER.AUTH.AuthorizationError, 'head moved'):
            self.resolve()
        self.assertEqual(self.calls, ['/repos/test/repository/pulls/42'])

    def test_persistent_label_cannot_authorize_untrusted_manual_actor(self):
        self.permission = 'read'
        with self.assertRaisesRegex(RESOLVER.AUTH.AuthorizationError, 'trusted dispatch actor'):
            self.resolve()

    def test_api_failure_emits_no_success(self):
        with patch.object(self, 'github', side_effect=RESOLVER.AUTH.AuthorizationError('unavailable')):
            with self.assertRaises(RESOLVER.AUTH.AuthorizationError):
                self.resolve()

    def test_ref_and_input_pair_are_validated_before_api(self):
        for number, head in [('', self.head), ('42', ''), ('42\nhead=x', self.head),
                             ('0', self.head), ('-1', self.head), ('042', self.head),
                             ('42', self.head[:12]), ('42', self.head + '\n'),
                             ('42', 'A' * 40)]:
            with self.subTest(number=number, head=head):
                self.event['inputs'] = dict(pr_number=number, expected_head=head)
                with self.assertRaises(RESOLVER.AUTH.AuthorizationError):
                    self.resolve()
        self.assertEqual(self.calls, [])
        self.environment['GITHUB_REF'] = 'refs/heads/v0.28.1-dev'
        with self.assertRaises(RESOLVER.AUTH.AuthorizationError):
            self.resolve()

    def test_closed_wrong_repository_or_release_is_rejected(self):
        for field, value in [('state', 'closed'), ('number', 41)]:
            previous = self.pull[field]
            self.pull[field] = value
            with self.assertRaises(RESOLVER.AUTH.AuthorizationError):
                self.resolve()
            self.pull[field] = previous
        self.pull['base']['ref'] = 'v0.36.0'
        with self.assertRaises(RESOLVER.AUTH.AuthorizationError):
            self.resolve()
        self.pull['base']['ref'] = 'main'
        self.pull['base']['repo']['full_name'] = 'foreign/repository'
        with self.assertRaises(RESOLVER.AUTH.AuthorizationError):
            self.resolve()

    def test_push_and_empty_dispatch_keep_target_and_do_not_authorize_pr(self):
        self.event = {'inputs': {'pr_number': '', 'expected_head': ''}}
        for event_name in ['push', 'workflow_dispatch']:
            self.environment['GITHUB_EVENT_NAME'] = event_name
            self.assertEqual(self.resolve(), dict(head_sha=self.base, base_sha='',
                pr_number='', manual_authorized='', release='v0.36.0'))
        self.assertEqual(self.calls, [])

    def test_candidate_requires_manual_pr_and_complete_head_before_api(self):
        for kind, number, head in [('push', '', ''),
                                   ('push', '42', self.head),
                                   ('workflow_dispatch', '', ''),
                                   ('workflow_dispatch', '42', ''),
                                   ('workflow_dispatch', '', self.head)]:
            with self.subTest(kind=kind, number=number, head=head):
                self.environment['GITHUB_EVENT_NAME'] = kind
                self.event['inputs'] = dict(pr_number=number, expected_head=head,
                    candidate_image='harbor.invalid/hcu/base_env/vllm@sha256:' + 'c' * 64)
                with self.assertRaises(RESOLVER.AUTH.AuthorizationError):
                    self.resolve()
        self.assertEqual(self.calls, [])

    def test_candidate_keeps_live_head_and_actor_checks(self):
        self.event['inputs']['candidate_image'] = 'harbor.invalid/hcu/base_env/vllm@sha256:' + 'c' * 64
        self.assertEqual(self.resolve()['head_sha'], self.head)
        self.permission = 'read'
        with self.assertRaisesRegex(RESOLVER.AUTH.AuthorizationError, 'trusted dispatch actor'):
            self.resolve()
        self.permission = 'write'
        self.pull['head']['sha'] = 'd' * 40
        with self.assertRaisesRegex(RESOLVER.AUTH.AuthorizationError, 'head moved'):
            self.resolve()

    def test_pr_event_keeps_label_policy_instead_of_manual_authorization(self):
        self.environment['GITHUB_EVENT_NAME'] = 'pull_request_target'
        self.environment['GITHUB_REF'] = 'refs/heads/v0.28.1-dev'
        self.event = {'pull_request': self.pull, 'action': 'synchronize'}
        output = self.resolve()
        self.assertEqual(output['head_sha'], self.head)
        self.assertEqual(output['manual_authorized'], '')
        self.assertEqual(self.calls, ['/repos/test/repository/pulls/42'])


class DispatchTests(unittest.TestCase):
    def test_selection_uses_both_sides_of_renames_and_falls_back_on_incomplete_data(self):
        with patch.object(DISPATCH, 'github') as api:
            api.return_value = [{'status': 'renamed', 'filename': 'notes.md', 'previous_filename': 'tools/x.py'}]
            self.assertEqual(DISPATCH.changed_paths('42', 1), ['notes.md', 'tools/x.py'])
            self.assertEqual(DISPATCH.changed_paths('42', 2), ['.github/'])
            self.assertEqual(DISPATCH.changed_paths('42', 3001), ['.github/'])
            api.return_value = [{'status': 'added', 'filename': 'x.py\nnotes.md'}]
            self.assertEqual(DISPATCH.changed_paths('42', 1), ['.github/'])

    def test_dispatch_is_bound_to_main_and_api_response_id(self):
        with patch.object(DISPATCH, 'github', return_value={'workflow_run_id': 88}) as api:
            self.assertEqual(DISPATCH.dispatch('42', 'a' * 40, '77'), 88)
            api.assert_called_once_with('actions/workflows/hcu-pr-ci-v036.yml/dispatches', {
                'ref': 'main', 'inputs': {'pr_number': '42', 'expected_head': 'a' * 40, 'authorization_run': '77'},
            })
            api.return_value = {'workflow_run_id': True}
            with self.assertRaises(ValueError):
                DISPATCH.dispatch('42', 'a' * 40, '77')

    def child_context(self):
        env = dict(GITHUB_EVENT_NAME='workflow_dispatch', GITHUB_REPOSITORY='test/repository',
                   GITHUB_REF='refs/heads/main', GITHUB_SHA='b' * 40, GITHUB_ACTOR='github-actions[bot]',
                   GITHUB_RUN_ID='88', GITHUB_RUN_ATTEMPT='1')
        event = {'inputs': dict(pr_number='42', expected_head='a' * 40, authorization_run='77')}
        pull = dict(number=42, state='open', head={'sha': 'a' * 40},
                    base={'ref': 'main', 'sha': 'b' * 40, 'repo': {'full_name': 'test/repository'}})
        parent = dict(id=77, event='pull_request_target', path=RESOLVER.WORKFLOW, status='in_progress')
        job = dict(name='Confirm HCU 88 for PR 42 at ' + 'a' * 40, status='in_progress')

        def github(path):
            return {'pulls/42': pull, 'actions/runs/77': parent,
                    'actions/runs/77/jobs?filter=latest&per_page=100': {'jobs': [job]}}[
                        path.removeprefix('/repos/test/repository/')]

        return event, env, parent, job, pull, github

    def test_child_recovers_one_503_per_read_and_checks_fresh_data(self):
        for endpoint in ('/actions/runs/77', '/jobs?filter=latest&per_page=100', '/pulls/42'):
            for wrapped in (True, False):
                event, env, *_, github = self.child_context()
                seen = []

                def read(path):
                    seen.append(path)
                    if path.endswith(endpoint) and seen.count(path) == 1:
                        error = urllib.error.HTTPError(path, 503, 'Unavailable', {}, None)
                        if not wrapped:
                            raise error
                        with patch.object(RESOLVER.AUTH.urllib.request, 'urlopen', side_effect=error):
                            return RESOLVER.AUTH._github_json('https://example.invalid' + path, 'test')
                    return github(path)

                with self.subTest(endpoint=endpoint, wrapped=wrapped), patch.object(RESOLVER.time, 'sleep') as delay:
                    self.assertEqual(RESOLVER.resolve(event, env, read)['dispatch_authorized'], 'true')
                    self.assertEqual(len(seen), 4)
                    self.assertEqual(sum(path.endswith(endpoint) for path in seen), 2)
                    delay.assert_called_once_with(2)

    def test_child_rejects_missing_authorization_after_retry(self):
        for index in range(3):
            event, env, parent, job, pull, _ = self.child_context()
            responses = [parent, {'jobs': [job]}, pull]
            responses.insert(index, urllib.error.HTTPError('read', 503, 'Unavailable', {}, None))
            if index == 0:
                parent['status'] = 'completed'
            elif index == 1:
                job['name'] = 'Confirm HCU 89 for PR 42 at ' + 'a' * 40
            else:
                pull['head']['sha'] = 'c' * 40
            api = Mock(side_effect=responses)
            with self.subTest(index=index), patch.object(RESOLVER.time, 'sleep') as delay:
                with self.assertRaises(RESOLVER.AUTH.AuthorizationError):
                    RESOLVER.resolve(event, env, api)
                self.assertEqual(api.call_count, index + 2)
                delay.assert_called_once_with(2)

    def test_child_does_not_retry_permanent_errors_or_extend_queue_budget(self):
        event, env, *_ = self.child_context()
        for code, count in [(503, 3), (403, 1), (404, 1)]:
            api = Mock(side_effect=urllib.error.HTTPError('read', code, 'Unavailable', {}, None))
            with self.subTest(code=code), patch.object(RESOLVER.time, 'sleep') as delay:
                with self.assertRaises(urllib.error.HTTPError):
                    RESOLVER.resolve(event, env, api)
                self.assertEqual(api.call_count, count)
                self.assertEqual([c.args[0] for c in delay.call_args_list], [2, 4][:count - 1])
        api = Mock(side_effect=TimeoutError())
        with patch.object(RESOLVER, 'CONFIRM_QUEUE_SECONDS', 1), patch.object(RESOLVER.time, 'sleep') as delay:
            with self.assertRaises(TimeoutError):
                RESOLVER.resolve(event, env, api)
            api.assert_called_once()
            delay.assert_not_called()

    def test_bot_needs_active_confirmation_for_this_exact_child_and_pr(self):
        event, env, parent, job, pull, github = self.child_context()
        result = RESOLVER.resolve(event, env, github)
        self.assertEqual(result['head_sha'], 'a' * 40)
        self.assertEqual(result['dispatch_authorized'], 'true')
        self.assertEqual(result['manual_authorized'], '')
        for obj, changes in [
            (parent, {'event': 'push'}), (parent, {'status': 'completed'}), (parent, {'path': 'other.yml'}),
            (env, {'GITHUB_ACTOR': 'someone'}), (env, {'GITHUB_RUN_ATTEMPT': '2'}),
            (env, {'GITHUB_RUN_ID': '89'}), (env, {'GITHUB_SHA': 'c' * 40}),
            (job, {'name': job['name'].replace('42', '41')}), (job, {'status': 'completed'}),
            (event['inputs'], {'candidate_image': 'custom'}), (pull['head'], {'sha': 'd' * 40}),
        ]:
            with self.subTest(changes=changes), patch.dict(obj, changes), patch.object(RESOLVER.time, 'sleep'):
                with self.assertRaises(RESOLVER.AUTH.AuthorizationError):
                    RESOLVER.resolve(event, env, github)

    def test_queued_parent_cannot_authorize_before_confirm_job_starts(self):
        event, env, parent, job, pull, _ = self.child_context()
        for state in ('queued', 'waiting', 'pending', 'requested'):
            api = Mock(side_effect=[dict(parent, status=state), parent,
                                    {'jobs': [job]}, pull])
            with self.subTest(state=state), patch.object(RESOLVER.time, 'sleep') as delay:
                self.assertEqual(RESOLVER.resolve(event, env, api)['dispatch_authorized'], 'true')
                self.assertEqual(api.call_args_list[0], api.call_args_list[1])
                delay.assert_called_once_with(10)

    def test_queued_parent_still_requires_identity_and_expires(self):
        event, env, parent, *_ = self.child_context()
        for change in ({'id': 78}, {'path': 'other.yml'}, {'event': 'push'},
                       {'conclusion': 'cancelled'}, {'status': 'unknown'}):
            api = Mock(return_value={**parent, 'status': 'queued', **change})
            with self.subTest(change=change), patch.object(RESOLVER.time, 'sleep') as delay:
                with self.assertRaises(RESOLVER.AUTH.AuthorizationError):
                    RESOLVER.resolve(event, env, api)
                api.assert_called_once()
                delay.assert_not_called()
        now = 0

        def sleep(seconds):
            nonlocal now
            now += seconds

        api = Mock(return_value=dict(parent, status='queued'))
        with patch.object(RESOLVER.time, 'monotonic', lambda: now), patch.object(RESOLVER.time, 'sleep', sleep):
            with self.assertRaisesRegex(RESOLVER.AUTH.AuthorizationError, 'timed out'):
                RESOLVER.resolve(event, env, api)
        self.assertEqual(now, RESOLVER.CONFIRM_QUEUE_SECONDS)

    def test_parent_must_start_before_deadline_and_stay_active(self):
        env = dict(GITHUB_REPOSITORY='test/repository', GITHUB_ACTOR='github-actions[bot]',
                   GITHUB_RUN_ID='88', GITHUB_RUN_ATTEMPT='1')
        marker = 'Confirm HCU 88 for PR 42 at ' + 'a' * 40

        def wait(start, *, cancelled=False, name=marker):
            now = 0

            def sleep(seconds):
                nonlocal now
                now += seconds

            def github(path):
                if '/jobs?' in path:
                    if not now:
                        return {'jobs': []}
                    status = 'in_progress' if now >= start else 'queued'
                    return {'jobs': [dict(name=name, status=status)]}
                return dict(id=77, event='pull_request_target', path=RESOLVER.WORKFLOW,
                            status='completed' if cancelled and now >= 30 else 'in_progress')

            with patch.object(RESOLVER.time, 'monotonic', lambda: now), patch.object(RESOLVER.time, 'sleep', sleep):
                RESOLVER.check_dispatch(env, github, '77', '42', 'a' * 40)
            return now

        for delay in (65, 90):
            self.assertGreaterEqual(wait(delay), delay)
        with self.assertRaisesRegex(RESOLVER.AUTH.AuthorizationError, 'inactive'):
            wait(90, cancelled=True)
        with self.assertRaisesRegex(RESOLVER.AUTH.AuthorizationError, 'identity mismatch'):
            wait(90, name=marker.replace('88', '89'))
        with self.assertRaisesRegex(RESOLVER.AUTH.AuthorizationError, 'timed out'):
            wait(RESOLVER.CONFIRM_QUEUE_SECONDS)

    def test_retry_transient_result_reads_but_never_repeat_dispatch(self):
        run = dict(id=88, event='workflow_dispatch', head_branch='main', head_sha='b' * 40,
                   path=RESOLVER.WORKFLOW, status='completed', conclusion='success', run_attempt=1)
        jobs = [dict(name=name, conclusion='success') for name in DISPATCH.REQUIRED]
        responses = [TimeoutError(), run, urllib.error.URLError(TimeoutError()), {'jobs': jobs}]
        with patch.object(DISPATCH, 'github', side_effect=responses) as api, patch.object(DISPATCH.time, 'sleep'):
            DISPATCH.confirm('88', 'b' * 40)
            self.assertEqual(api.call_count, 4)
        with patch.object(DISPATCH, 'github', side_effect=TimeoutError) as api, patch.object(DISPATCH.time, 'sleep'):
            with self.assertRaises(TimeoutError):
                DISPATCH.confirm('88', 'b' * 40)
            self.assertEqual(api.call_count, 3)
            api.reset_mock()
            with self.assertRaises(TimeoutError):
                DISPATCH.dispatch('42', 'a' * 40, '77')
            api.assert_called_once()

    def test_final_pr_read_retries_503_and_validates_the_fresh_head(self):
        env = dict(PR_NUMBER='42', HEAD_SHA='a' * 40, BASE_SHA='b' * 40, CHILD_ID='88',
                   GITHUB_REPOSITORY='test/repository', GITHUB_EVENT_NAME='pull_request_target',
                   GITHUB_SERVER_URL='https://github.com')
        pr = dict(state='open', head={'sha': env['HEAD_SHA']},
                  base=dict(ref='main', sha=env['BASE_SHA'], repo={'full_name': env['GITHUB_REPOSITORY']}))
        for changed in (False, True):
            failure = urllib.error.HTTPError('pulls/42', 503, 'Unavailable', {}, None)
            final = dict(pr, head={'sha': 'c' * 40}) if changed else pr
            with self.subTest(changed=changed), patch.dict(os.environ, env), \
                    patch.object(DISPATCH.sys, 'argv', ['dispatch.py', 'confirm']), \
                    patch.object(DISPATCH, 'confirm') as confirm, patch.object(DISPATCH.time, 'sleep') as delay, \
                    patch.object(DISPATCH, 'github', side_effect=[pr, failure, final]) as api:
                if changed:
                    with self.assertRaisesRegex(ValueError, 'PR or main changed'):
                        DISPATCH.main()
                else:
                    DISPATCH.main()
                confirm.assert_called_once_with('88', env['BASE_SHA'])
                self.assertEqual([c.args for c in api.call_args_list], [('pulls/42',)] * 3)
                delay.assert_called_once_with(2)

    def test_pr_read_bounds_retries_and_rejects_permission_errors_immediately(self):
        for code, calls in [(503, 3), (403, 1), (404, 1)]:
            error = urllib.error.HTTPError('pulls/42', code, 'Unavailable', {}, None)
            with self.subTest(code=code), patch.object(DISPATCH.time, 'sleep') as delay, \
                    patch.object(DISPATCH, 'github', side_effect=error) as api:
                with self.assertRaises(urllib.error.HTTPError):
                    DISPATCH.live_pr('42', 'a' * 40, 'b' * 40)
                self.assertEqual(api.call_count, calls)
                self.assertEqual(delay.call_count, calls - 1)

    def test_child_queue_handoff_rechecks_parent_then_job_then_pr(self):
        event, env, parent, job, pull, _ = self.child_context()
        queued = dict(parent, status='queued')
        waiting = {'jobs': [dict(job, status='queued')]}
        api = Mock(side_effect=[queued, parent, waiting, parent, {'jobs': [job]}, pull])
        with patch.object(RESOLVER.time, 'sleep') as delay:
            self.assertEqual(RESOLVER.resolve(event, env, api)['dispatch_authorized'], 'true')
        self.assertEqual(delay.call_count, 2)
        self.assertEqual([c.args[0].split('/')[-1].split('?')[0] for c in api.call_args_list],
                         ['77', '77', 'jobs', '77', 'jobs', '42'])

    def test_failure_reports_only_known_child_jobs_without_reading_their_logs(self):
        run = dict(id=88, event='workflow_dispatch', head_branch='main', head_sha='b' * 40,
                   path=RESOLVER.WORKFLOW, status='completed', conclusion='failure', run_attempt=1)
        for stage in ('resolve-target', 'resolve-device-image', 'v036-device-gfx936'):
            jobs = [dict(name=name, conclusion='failure') for name in (stage, 'v036-ci-gate', 'unexpected')]
            with self.subTest(stage=stage), patch.object(DISPATCH, 'github', side_effect=[
                    run, {'jobs': jobs}]) as api:
                with self.assertRaises(ValueError) as failure:
                    DISPATCH.confirm('88', 'b' * 40)
                self.assertEqual(str(failure.exception), 'device workflow 88 failed at ' + stage)
                self.assertEqual(api.call_args.args, ('actions/runs/88/jobs?per_page=100',))

    def test_confirm_rejects_unrelated_or_incomplete_child_even_when_green(self):
        run = dict(id=88, event='workflow_dispatch', head_branch='main', head_sha='b' * 40,
                   path=RESOLVER.WORKFLOW, status='completed', conclusion='success', run_attempt=1)
        jobs = [dict(name=name, conclusion='success') for name in DISPATCH.REQUIRED]
        with patch.object(DISPATCH, 'github', side_effect=lambda p: {'jobs': jobs} if '/jobs?' in p else run):
            DISPATCH.confirm('88', 'b' * 40)
            for job in jobs:
                with patch.dict(job, conclusion='skipped'), self.assertRaises(ValueError):
                    DISPATCH.confirm('88', 'b' * 40)
            for change in [{'conclusion': 'cancelled'}, {'id': 89}, {'head_sha': 'c' * 40}, {'run_attempt': 2}]:
                with patch.dict(run, change), self.assertRaises(ValueError):
                    DISPATCH.confirm('88', 'b' * 40)


class WorkflowTargetTests(unittest.TestCase):
    def test_every_submitted_code_checkout_uses_validated_target(self):
        from test_v036_ci_image_policy import job_block
        source = (ROOT / '.github/workflows/hcu-pr-ci-v036.yml').read_text()
        self.assertEqual(source.count('actions: write'), 1)
        sender = job_block(source, 'dispatch-device')
        self.assertIn('actions: write', sender)
        self.assertIn("needs.authorize-device.outputs.authorized == 'true'", sender)
        for name in ['select', 'dispatch-device', 'confirm-device']:
            job = job_block(source, name)
            self.assertIn('ref: ${{ needs.resolve-target.outputs.trusted_sha }}', job)
            self.assertNotIn('ref: ${{ needs.resolve-target.outputs.head_sha }}', job)
            self.assertNotIn('secrets.', job)
        for name in ['v036-source-contract', 'v036-device-gfx936', 'v036-device-gfx938']:
            with self.subTest(job=name):
                job = job_block(source, name)
                self.assertIn("if: github.event_name != 'pull_request_target'", job)
                self.assertNotIn('actions: write', job)
                checkout = job.split('uses: actions/checkout@v4', 1)[1].split('\n      - ', 1)[0]
                self.assertIn('ref: ${{ needs.resolve-target.outputs.head_sha }}', checkout)
                self.assertNotIn('github.sha', checkout)
                self.assertNotIn('inputs.expected_head', checkout)
        resolver = job_block(source, 'resolve-target')
        self.assertIn("ref: ${{ github.event_name == 'pull_request_target' && 'main' || github.sha }}", resolver)
        self.assertNotIn('pull_request.head.sha', resolver)
        authorization = job_block(source, 'authorize-device')
        self.assertIn('ref: ${{ needs.resolve-target.outputs.trusted_sha }}', authorization)
        self.assertIn('steps.manual-authorization.outputs.authorized', authorization)
        self.assertIn("needs.resolve-target.outputs.pr_number == ''", authorization)
        self.assertIn('github.event.pull_request.number || inputs.pr_number || github.ref', source)


if __name__ == '__main__':
    unittest.main()
