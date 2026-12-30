"""Installed CI accepts the same PEP 440 release builds as activation."""
import importlib.util
from pathlib import Path
import sys

import pytest


spec = importlib.util.spec_from_file_location(
    '_hcu_v036_ci_release', Path(__file__).resolve().parents[2] / 'tools/run_v036_ci.py')
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


@pytest.mark.parametrize('version', [
    '0.36.0', '0.36.0+das.da8b48faa.dtk2610', '0.36.0rc1',
    '0.36.0.dev7', '0.36.0.post1', '0!0.36.0',
])
def test_compatible_release_builds(version):
    assert runner._vllm_release(version)[:2] == (0, 36)


@pytest.mark.parametrize('version', ['0.33.0', '0.35.9', '0.37.0', '0.360.0'])
def test_other_release_lines_do_not_match(version):
    assert runner._vllm_release(version)[:2] != (0, 36)


@pytest.mark.parametrize('version', ['1!0.36.0', 'not-a-version'])
def test_epoch_and_invalid_versions_refuse(version):
    with pytest.raises(ValueError):
        runner._vllm_release(version)


def test_release_files_follow_runner_minor():
    """Detect incomplete release renames before installing a device wheel."""
    import json
    import re
    from packaging.version import Version

    root = runner.ROOT
    tag = Path(runner.__file__).stem.removeprefix("run_").removesuffix("_ci")
    mapping = root / ".github" / "configs" / f"hcu-test-map-{tag}.json"
    config = json.loads(mapping.read_text())
    version = Version(config["release"])
    assert tag == f"v{version.major}{version.minor:02d}"
    assert Path(__file__).parent.name == f"vllm{tag[1:]}"
    assert all(job.startswith(tag + "-") for job in config["jobs"])
    assert set(config["fallback_jobs"]) == set(config["jobs"])
    assert all((root / name).is_file() for name in runner.SOURCE_TESTS)
    for name in ("README.md", "README.zh-CN.md", "adapter_extension/README.md"):
        guide = (root / name).read_text(encoding="utf-8")
        assert str(version) in guide.splitlines()[0], name
        assert f"vllm=={version}" in guide, name
        assert f"hcu_vllm_das_plugin-{version}-*.whl" in guide, name
        assert all(f"vllm{tag[1:]}" == path for path in re.findall(r"tests/(vllm\d+)/", guide))
        if name != "adapter_extension/README.md":
            assert f"tests/vllm{tag[1:]}/" in guide
            assert f"tools/run_{tag}_ci.py --tier source" in guide
            assert "VLLM_USE_RUST_FRONTEND=1 vllm serve" in guide
    assert f"hcu-vllm-das-plugin {version}" in (root / "setup.py").read_text()
    ci = root / ".github" / "scripts" / "hcu_ci"
    for path in (
        ci / f"select_{tag}_tests.py",
        ci / f"resolve_{tag}_run.py",
        ci / f"{tag}_candidate_image.py",
        root / "docker" / f"Dockerfile.{tag}-ci-candidate",
        root / ".github" / "workflows" / f"hcu-ci-image-{tag}.yml",
        root / ".github" / "workflows" / f"hcu-pr-ci-{tag}.yml",
    ):
        source = path.read_text()
        for ref in re.findall(r"(?:run_|select_|resolve_|hcu-test-map-|Dockerfile\.)(v\d{3,})", source):
            assert ref == tag, f"{path}: stale release reference {ref}"
    workflow = (root / ".github" / "workflows" / f"hcu-pr-ci-{tag}.yml").read_text()
    import subprocess
    release = subprocess.check_output(
        [sys.executable, "-ISB", str(ci / "vllm_target.py")], text=True).strip()
    assert release == config["release"]
    assert '--release "$RELEASE_REF"' in workflow
    assert 'ref: ${{ needs.resolve-target.outputs.upstream_sha }}' in workflow
    assert f"tools/run_{tag}_ci.py --tier source" in workflow
    assert all(f"--tier {tier}" in workflow for tier in ("device", "device-gfx938"))


@pytest.mark.parametrize('workers', [1, 2, 3, 4])
def test_parallel_portable_selection_is_exhaustive_and_disjoint(workers):
    files = runner.test_files('portable')
    groups = runner.portable_groups(files, workers)
    assert len(groups) == workers
    assert sorted(f for g in groups for f in g) == sorted(set(files))
    for group in groups:
        assert group == [f for f in files if f in group]
    assert 'tests/vllm036/test_glm_loop_cpu.py' in files
    mixed = 'tests/vllm036/test_hy4_standalone_gate_flags.py'
    assert mixed in files and mixed in runner.test_files('device-gfx938')


def test_external_swap_selection_is_explicit():
    files = runner.test_files("portable")
    assert runner.portable_args({}, ["unrelated.py"]) == ["-m", "not hcu"]
    flags = runner.portable_args({}, files)
    assert any('test_tra176a_undo_lifecycle.py' in a for a in flags)
    assert runner.portable_args({
        'RSIBOX_ROOT': '/missing', 'VLLM_HCU_BASE_ROOT': '/missing',
        'RSIBOX_LIVELAB': '/missing',
    }, files) == ['-m', 'not hcu']


@pytest.mark.parametrize('failure', ['none', 'skip', 'missing', 'malformed', 'empty', 'nonzero'])
def test_parallel_junit_keeps_every_result_and_refuses_stale_success(
        monkeypatch, tmp_path, failure):
    files = ['tests/vllm036/test_aiter_int8_publication.py', 'ordinary.py']
    report = tmp_path / 'combined.xml'
    report.write_text('<testsuite><testcase name="stale"/></testsuite>')
    seen = []

    def execute(cmd, *, cwd, env):
        path = Path(cmd[cmd.index('--junitxml') + 1])
        seen.append(next(x for x in cmd if x.startswith('cache_dir=')))
        first = files[0] in cmd
        case = 'first' if first else 'second'
        if first and failure == 'malformed':
            path.write_text('<')
        elif first and failure == 'empty':
            path.write_text('<testsuite/>')
        elif not (first and failure == 'missing'):
            marker = '<skipped/>' if first and failure == 'skip' else ''
            path.write_text(f'<testsuites><testsuite><testcase name="{case}">'
                            f'{marker}</testcase></testsuite></testsuites>')
        return runner.subprocess.CompletedProcess(cmd, 3 if first and failure == 'nonzero' else 0)

    monkeypatch.setattr(runner.subprocess, 'run', execute)
    if failure in ('missing', 'skip', 'malformed', 'empty'):
        with pytest.raises(ValueError):
            runner.run_portable_tests(files, {}, report, 2)
    else:
        assert runner.run_portable_tests(files, {}, report, 2) == (3 if failure == 'nonzero' else 0)
    assert len(set(seen)) == 2
    cases = {case.get('name') for case in runner.ET.parse(report).iter('testcase')}
    assert cases == {'second', 'shard-report' if failure in ('missing', 'malformed', 'empty') else 'first'}


def test_source_proxy_runs_with_pinned_checkout_without_mutating_selection():
    proxy = "tests/vllm036/test_hy4_standard_pd_proxy.py"
    for env in ({"HY4_PD_PROXY_PATH": "/actual/checkout"}, {}, {}):
        assert runner.selected_files("source", env).count(proxy) == int(bool(env))
    assert proxy not in runner.SOURCE_TESTS
    workflow = (runner.ROOT / ".github/workflows/hcu-pr-ci-v036.yml").read_text()
    assert "HY4_PD_PROXY_PATH:" in workflow
    assert "target-vllm/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py" in workflow


def test_extension_replays_bind_installed_core_version():
    """Replay fixtures must exercise the wheel being validated."""
    import ast

    used = set()
    for path in Path(__file__).parent.glob("replay_*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        versions = {
            name.asname or name.name for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "vllm"
            for name in node.names if name.name == "__version__"
        }
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                continue
            if call.func.id != "ExtensionContext":
                continue
            used.add(path)
            assert len(call.args) >= 2 and isinstance(call.args[1], ast.Name), path
            assert call.args[1].id in versions, path
    assert used, "no extension replays discovered"
