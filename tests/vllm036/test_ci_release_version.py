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
    assert config["release"] in workflow
    assert f"tools/run_{tag}_ci.py --tier source" in workflow
    assert all(f"--tier {tier}" in workflow for tier in ("device", "device-gfx938"))
