# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Portable contracts for the HCU CI change selector."""

from __future__ import annotations

import ast
import builtins
from collections import defaultdict
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from types import SimpleNamespace

import pytest

REPOSITORY = Path(__file__).resolve().parents[2]
CI_SCRIPTS = REPOSITORY / ".github" / "scripts" / "hcu_ci"
if str(CI_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(CI_SCRIPTS))

from select_hcu_tests import (  # noqa: E402
    DEFAULT_CONFIG,
    _load_config,
    _write_github_outputs,
    select_jobs,
    validate_config,
)
from hcu_ci_preflight import PreflightError, run_preflight  # noqa: E402
from hcu_ci_preflight import (  # noqa: E402
    _check_environment_lock,
    _check_requirements,
    _version_specification,
)
from run_hcu_ci_job import (  # noqa: E402
    _export_resolved_resource_environment,
    _pid_cgroup_snapshot,
)
from build_hcu_matrix import MatrixError, build_matrix  # noqa: E402
from compile_changed_python import _compile as compile_python_file  # noqa: E402
from compile_changed_python import main as compile_changed_python_main  # noqa: E402
from hcu_ci_register import (  # noqa: E402
    HCURegistry,
    RegistrationError,
    parse_registry,
    partition_registrations,
    validate_registrations,
)


def _config() -> dict:
    return _load_config(DEFAULT_CONFIG)


def _selected_job_ids(*paths: str) -> set[str]:
    jobs, _, _ = select_jobs(_config(), paths)
    return {job["registry_job"] for job in jobs}


def _enabled_registry_jobs() -> set[str]:
    return {
        registration.job
        for registration in parse_registry()
        if registration.disabled is None
    }


def _contains_pytest_hcu_marker(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return any(
        isinstance(node, ast.Attribute)
        and node.attr == "hcu"
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "mark"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "pytest"
        for node in ast.walk(tree)
    )


def test_selector_configuration_is_valid() -> None:
    jobs = validate_config(_config())
    assert "accuracy-gfx936" in jobs
    assert "deepseek-tp-ep" in jobs
    assert "single-node-topology" in jobs
    kv_requirements = jobs["kv-transfer"]["requirements"]
    assert kv_requirements == [
        {
            "kind": "model",
            "env": "VLLM_HCU_KV_TRANSFER_MODEL",
            "relative": "Qwen/Qwen3-4B",
        }
    ]


def test_v0281_contract_job_deselects_v0251_only_bootstrap_tests() -> None:
    pytest_args = _config()["jobs"]["contract-hcu-gfx936"]["pytest_args"]
    assert pytest_args == [
        "--deselect",
        (
            "tests/patch/test_base_linear_parameter.py::"
            "test_official_registry_stdin_protocol_applies_adapter_and_one_linear"
        ),
        "--deselect",
        (
            "tests/patch/test_base_linear_parameter.py::"
            "test_qwen35_real_inspect_cache_miss_uses_official_registry_command"
        ),
    ]


def test_full_matrix_contains_every_enabled_registered_job() -> None:
    config = _config()
    matrix = build_matrix(config, profile="full")
    assert {job["registry_job"] for job in matrix} == _enabled_registry_jobs()


def test_static_hcu_registry_covers_every_configured_job() -> None:
    jobs = validate_config(_config())
    registrations = parse_registry()
    validate_registrations(registrations, jobs)
    assert {registration.job for registration in registrations} == set(jobs)


def test_static_hcu_registry_rejects_runtime_generated_metadata(
    tmp_path: Path,
) -> None:
    registry = tmp_path / "registry.py"
    registry.write_text(
        "duration = 10\n"
        "register_hcu_ci(job='example', target='tests/test_example.py', "
        "est_time=duration)\n",
        encoding="utf-8",
    )
    with pytest.raises(RegistrationError, match="est_time must be a Python literal"):
        parse_registry(registry)


def test_changed_python_checker_compiles_critical_sources(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert compile_changed_python_main([]) == 0
    assert "Python syntax check passed" in capsys.readouterr().out


def test_changed_python_checker_rejects_syntax_error(tmp_path: Path) -> None:
    broken = tmp_path / "broken.py"
    broken.write_text("def broken(:\n    pass\n", encoding="utf-8")
    with pytest.raises(SyntaxError):
        compile_python_file(broken)


def test_changed_python_checker_fails_closed_when_diff_is_unavailable() -> None:
    assert (
        compile_changed_python_main(
            ["--base", "not-a-real-commit", "--head", "HEAD"]
        )
        == 2
    )


def test_lpt_partitioning_is_deterministic_and_balances_longest_first() -> None:
    registrations = [
        HCURegistry(job="example", target=f"tests/test_{index}.py", est_time=seconds)
        for index, seconds in enumerate((10, 9, 8, 1))
    ]
    first = partition_registrations(registrations, 0, 2)
    second = partition_registrations(registrations, 1, 2)
    assert [item.est_time for item in first] == [10, 1]
    assert [item.est_time for item in second] == [9, 8]
    assert partition_registrations(registrations, 0, 2) == first


def test_configured_multi_target_jobs_expand_into_lpt_partitions() -> None:
    matrix = build_matrix(_config(), profile="full")
    qwen25 = [item for item in matrix if item["registry_job"] == "qwen25-models"]
    assert [item["partition_id"] for item in qwen25] == [0, 1]
    assert {item["partition_size"] for item in qwen25} == {2}
    assert sum(item["estimated_seconds"] for item in qwen25) == 3600


def test_nightly_matrix_explicitly_covers_extended_models_and_topology() -> None:
    config = _config()
    matrix = build_matrix(config, profile="nightly")
    ids = {job["id"] for job in matrix}
    registry_jobs = {job["registry_job"] for job in matrix}
    assert len(ids) == len(matrix)
    assert registry_jobs == _enabled_registry_jobs()
    assert {
        "accuracy-gfx938",
        "integration-smoke-gfx938",
        "qwen25-models",
        "qwen3-pooling",
        "qwen3-protocol",
        "single-node-topology",
    }.issubset(registry_jobs)


def test_kimi_k25_keeps_configuration_but_is_not_scheduled() -> None:
    config = _config()
    job = config["jobs"]["kimi-k25-humaneval"]
    assert job == {
        "runner": "bw1100",
        "arch": "gfx938",
        "cards": 8,
        "suite": "model",
        "pytest_args": ["-k", "kimi_k25_humaneval_evalscope_server"],
        "timeout_minutes": 360,
        "requirements": [
            {
                "kind": "distribution",
                "name": "evalscope",
                "match": "exact",
                "version": "1.9.1",
            },
            {
                "kind": "model",
                "env": "VLLM_HCU_KIMI_K25_MODEL",
                "relative": "Kimi-K2.5",
            },
            {
                "kind": "dataset",
                "env": "VLLM_HCU_HUMANEVAL_DATASET",
                "relative": "humaneval",
            },
        ],
        "isolate_generated_code": True,
    }

    target = (
        "tests/integration/server/test_evalscope_kimi_k25_humaneval.py::"
        "test_kimi_k25_humaneval_evalscope_server"
    )
    assert any(
        registration.job == "kimi-k25-humaneval"
        and registration.target == target
        and registration.est_time == 14400
        and registration.disabled is not None
        and "startup" in registration.disabled
        for registration in parse_registry()
    )
    assert "kimi-k25-humaneval" not in {
        item["registry_job"] for item in build_matrix(config, profile="nightly")
    }

    jobs, groups, fallback = select_jobs(
        config,
        ["tests/models/kimi_k25_humaneval_evalscope.yaml"],
    )
    assert jobs == []
    assert groups == ["kimi-k25-evalscope"]
    assert fallback is False


def test_every_registered_hcu_test_file_routes_to_one_of_its_jobs() -> None:
    jobs_by_file: dict[str, set[str]] = defaultdict(set)
    for registration in parse_registry():
        if registration.disabled is None:
            jobs_by_file[registration.test_file].add(registration.job)

    missing = {
        test_file: sorted(expected_jobs)
        for test_file, expected_jobs in jobs_by_file.items()
        if not expected_jobs.issubset(_selected_job_ids(test_file))
    }
    assert missing == {}


@pytest.mark.parametrize(
    "test_file",
    [
        "tests/accuracy/test_aiter_batched_gemm_bf16.py",
        "tests/accuracy/test_gpt_oss_attention_sinks.py",
    ],
)
def test_registered_hcu_test_routes_without_workflow_pattern_or_fallback(
    test_file: str,
) -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        [test_file],
    )
    assert {job["registry_job"] for job in jobs} == {"accuracy-gfx938"}
    assert groups == ["registered-hcu-test"]
    assert fallback is False


def test_every_hcu_marked_test_file_is_registered() -> None:
    hcu_test_files = {
        path.relative_to(REPOSITORY).as_posix()
        for path in (REPOSITORY / "tests").rglob("test_*.py")
        if _contains_pytest_hcu_marker(path)
    }
    registered_files = {registration.test_file for registration in parse_registry()}
    assert hcu_test_files <= registered_files


def test_due_quarantine_builds_a_fail_closed_retest_job(tmp_path: Path) -> None:
    quarantine = tmp_path / "quarantine.json"
    quarantine.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "entries": [
                    {
                        "id": "qwen35-regression",
                        "job": "qwen35-smoke",
                        "owner": "hcu-runtime-owner",
                        "reason": "Tracked model regression",
                        "issue": "#123",
                        "nodeid": (
                            "tests/integration/models/test_qwen35_9b_smoke.py::"
                            "test_qwen35_9b_greedy_generation_smoke"
                        ),
                        "retest_after": "2026-08-01",
                        "expires": "2026-08-31",
                        "pytest_args": ["-k", "qwen35_9b_greedy_generation_smoke"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    matrix = build_matrix(
        _config(),
        profile="quarantine",
        quarantine_path=quarantine,
        today=dt.date(2026, 8, 3),
    )
    assert [job["id"] for job in matrix] == ["quarantine-qwen35-regression"]
    assert matrix[0]["pytest_args"] == [
        "-k",
        "qwen35_9b_greedy_generation_smoke",
    ]


def test_expired_quarantine_requires_maintenance(tmp_path: Path) -> None:
    quarantine = tmp_path / "quarantine.json"
    quarantine.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "entries": [
                    {
                        "id": "expired-case",
                        "job": "qwen35-smoke",
                        "owner": "hcu-runtime-owner",
                        "reason": "Tracked model regression",
                        "issue": "#123",
                        "nodeid": (
                            "tests/integration/models/test_qwen35_9b_smoke.py::"
                            "test_qwen35_9b_greedy_generation_smoke"
                        ),
                        "retest_after": "2026-07-01",
                        "expires": "2026-07-31",
                        "pytest_args": [
                            "-k",
                            "qwen35_9b_greedy_generation_smoke",
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(MatrixError, match="expired on 2026-07-31"):
        build_matrix(
            _config(),
            profile="quarantine",
            quarantine_path=quarantine,
            today=dt.date(2026, 8, 3),
        )


def test_environment_lock_detects_distribution_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_root = tmp_path / "dtk"
    version_file = runtime_root / ".info" / "rocm_version"
    version_file.parent.mkdir(parents=True)
    version_file.write_text("26.04\n", encoding="utf-8")
    monkeypatch.setenv("TEST_HCU_RUNTIME_ROOT", str(runtime_root))
    monkeypatch.setattr("hcu_ci_preflight.platform.python_version", lambda: "3.10.12")
    lock = tmp_path / "environment.json"
    lock.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "python": "3.10.12",
                "torch_hip": "6.3.26113",
                "rocm": {
                    "environment": "TEST_HCU_RUNTIME_ROOT",
                    "version_file": ".info/rocm_version",
                    "version": "26.04",
                },
                "distributions": {
                    "torch": {"match": "exact", "version": "2.11.0+hcu"},
                    "vllm-hcu": {"match": "prefix", "version": "0.25.1+"},
                },
            }
        ),
        encoding="utf-8",
    )
    report = _check_environment_lock(
        lock,
        versions={"torch": "2.11.0+hcu", "vllm-hcu": "0.25.1+build.1"},
        torch_hip="6.3.26113",
    )
    assert report["rocm"] == "26.04"
    with pytest.raises(PreflightError, match="distribution drift for torch"):
        _check_environment_lock(
            lock,
            versions={"torch": "2.12.0+hcu", "vllm-hcu": "0.25.1+build.1"},
            torch_hip="6.3.26113",
        )


def test_environment_lock_allows_compatible_hip_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_root = tmp_path / "dtk"
    version_file = runtime_root / ".info" / "rocm_version"
    version_file.parent.mkdir(parents=True)
    version_file.write_text("26.04\n", encoding="utf-8")
    monkeypatch.setenv("TEST_HCU_RUNTIME_ROOT", str(runtime_root))
    monkeypatch.setattr("hcu_ci_preflight.platform.python_version", lambda: "3.10.12")
    lock = tmp_path / "environment.json"
    lock.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "python": "3.10.12",
                "torch_hip": {"match": "prefix", "version": "6.3."},
                "rocm": {
                    "environment": "TEST_HCU_RUNTIME_ROOT",
                    "version_file": ".info/rocm_version",
                    "version": "26.04",
                },
                "distributions": {
                    "torch": {"match": "prefix", "version": "2.11.0+"},
                    "vllm-hcu": {"match": "prefix", "version": "0.25.1+"},
                    "aiter": {"match": "prefix", "version": "0.1."},
                },
            }
        ),
        encoding="utf-8",
    )
    _check_environment_lock(
        lock,
        versions={
            "torch": "2.11.0+build.1",
            "vllm-hcu": "0.25.1+build.1",
            "aiter": "0.1.5+dtk2604.torch2110.2608211546.g6ddaa7",
        },
        torch_hip="6.3.26093",
    )
    with pytest.raises(PreflightError, match="torch HIP drift"):
        _check_environment_lock(
            lock,
            versions={
                "torch": "2.11.0+build.1",
                "vllm-hcu": "0.25.1+build.1",
                "aiter": "0.1.5+dtk2604.torch2110.2608211546.g6ddaa7",
            },
            torch_hip="6.4.0",
        )


@pytest.mark.parametrize(
    "specification",
    (
        {"match": "exact", "version": "3.10.12", "versions": []},
        {"match": "exact", "version": "3.10.12", "versions": [3, 10]},
        {"match": "exact", "version": 31012, "versions": ["3.12.12"]},
    ),
)
def test_version_specification_rejects_conflicting_or_malformed_secondary_field(
    specification: dict,
) -> None:
    with pytest.raises(PreflightError, match="exactly one"):
        _version_specification(specification, name="test version")


def test_v0281_runner_lock_matches_audited_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_path = (
        REPOSITORY / ".github/workflows/configs/hcu-runner-environment.json"
    )
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock["python"] == {
        "match": "exact",
        "versions": ["3.10.12", "3.12.12"],
    }
    assert lock["torch_hip"] == {
        "match": "prefix",
        "versions": ["6.3.", "7.2."],
    }
    assert lock["rocm"] == {
        "environment": "ROCM_PATH",
        "version_file": ".info/rocm_version",
        "match": "release_line",
        "versions": ["26.04", "26.10"],
    }
    assert lock["distributions"] == {
        "torch": {"match": "prefix", "version": "2.11.0+"},
        "vllm": {"match": "release", "version": "0.28.1"},
        "vllm-hcu": {"match": "release", "version": "0.28.1"},
        "aiter": {"match": "prefix", "version": "0.1."},
        "pytest": {"match": "exact", "version": "9.1.1"},
    }

    runtime_root = tmp_path / "dtk"
    version_file = runtime_root / lock["rocm"]["version_file"]
    version_file.parent.mkdir(parents=True)
    version_file.write_text("26.04.1\n", encoding="utf-8")
    monkeypatch.setenv("ROCM_PATH", str(runtime_root))
    monkeypatch.setattr("hcu_ci_preflight.platform.python_version", lambda: "3.10.12")
    versions = {
        "torch": "2.11.0+dtk2604.2609291046.ge12687",
        "vllm": "0.28.1+dtk2604.torch2110.2609171627.g77acaf",
        "vllm-hcu": "0.28.1rc1.dev491+das.5d5fe2f.dtk26041",
        "aiter": "0.1.6+dtk2604.torch2110.2609300837.gf9b9c8",
        "pytest": "9.1.1",
    }

    report = _check_environment_lock(
        lock_path,
        versions=versions,
        torch_hip="6.3.26113",
    )
    assert report["rocm"] == "26.04.1"

    version_file.write_text("26.10\n", encoding="utf-8")
    report = _check_environment_lock(
        lock_path,
        versions=versions,
        torch_hip="7.2.26365",
    )
    assert report["rocm"] == "26.10"
    monkeypatch.setattr("hcu_ci_preflight.platform.python_version", lambda: "3.12.12")
    _check_environment_lock(
        lock_path,
        versions=versions,
        torch_hip="7.2.26365",
    )
    monkeypatch.setattr("hcu_ci_preflight.platform.python_version", lambda: "3.10.12")
    version_file.write_text("26.04.1\n", encoding="utf-8")

    for distribution, compatible_version in (
        ("vllm", "0.28.1"),
        ("vllm", "0.28.1rc2"),
        ("vllm", "0.28.1.dev2"),
        ("vllm", "0.28.1.post1"),
        ("vllm", "0.28.1+dtk2604"),
        ("vllm-hcu", "0.28.1rc2+das.test"),
        ("vllm-hcu", "0.28.1.dev2+das.test"),
        ("vllm-hcu", "0.28.1.post1+das.test"),
    ):
        compatible = dict(versions, **{distribution: compatible_version})
        _check_environment_lock(
            lock_path,
            versions=compatible,
            torch_hip="6.3.26113",
        )

    for distribution, incompatible_version in (
        ("vllm", "0.25.1+das.legacy"),
        ("vllm", "0.28.10+future"),
        ("vllm", "0.28.1.0"),
        ("vllm", "0.28.1.1"),
        ("vllm", "0.28.1.1rc1+dtk2604"),
        ("vllm-hcu", "0.28.10rc1+future"),
        ("vllm-hcu", "0.28.1.1"),
        ("vllm-hcu", "0.28.1.1rc1+dtk2604"),
    ):
        incompatible = dict(versions, **{distribution: incompatible_version})
        with pytest.raises(
            PreflightError,
            match=f"distribution drift for {distribution}",
        ):
            _check_environment_lock(
                lock_path,
                versions=incompatible,
                torch_hip="6.3.26113",
            )

    with monkeypatch.context() as unsupported_python:
        unsupported_python.setattr(
            "hcu_ci_preflight.platform.python_version", lambda: "3.11.12"
        )
        with pytest.raises(PreflightError, match="runner Python drift"):
            _check_environment_lock(
                lock_path, versions=versions, torch_hip="6.3.26113"
            )
    with pytest.raises(PreflightError, match="runner torch HIP drift"):
        _check_environment_lock(
            lock_path, versions=versions, torch_hip="6.4.0"
        )
    version_file.write_text("27.01\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="DTK/ROCm drift"):
        _check_environment_lock(
            lock_path, versions=versions, torch_hip="6.3.26113"
        )


@pytest.fixture
def dtk_environment_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> SimpleNamespace:
    lock = json.loads(
        (REPOSITORY / ".github/workflows/configs/hcu-runner-environment.json")
        .read_text(encoding="utf-8")
    )
    # Exercise the generic release-line matcher independently of the branch's
    # exact audited DTK patch release.
    lock["rocm"].pop("versions", None)
    lock["rocm"].update({"match": "release_line", "version": "26.04"})
    lock["python"] = "3.10.12"
    lock["torch_hip"] = {"match": "prefix", "version": "6.3."}
    runtime_root = tmp_path / "dtk"
    version_file = runtime_root / lock["rocm"]["version_file"]
    version_file.parent.mkdir(parents=True)
    version_file.write_text("26.04\n", encoding="utf-8")
    monkeypatch.setenv(lock["rocm"]["environment"], str(runtime_root))
    monkeypatch.setattr(
        "hcu_ci_preflight.platform.python_version", lambda: lock["python"]
    )
    path = tmp_path / "environment.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    return SimpleNamespace(
        path=path,
        lock=lock,
        version_file=version_file,
        runtime={
            "versions": {
                name: spec["version"] for name, spec in lock["distributions"].items()
            },
            "torch_hip": "6.3.26113",
        },
    )


@pytest.mark.parametrize(
    "version",
    (
        "26.04",
        "26.04.1",
        "26.04.12",
        "26.04.1.2",
        "26.04-72cu-0911",
        "26.04.1-72cu-0911",
        "26.04.1+build.20261008",
    ),
)
def test_environment_lock_accepts_dtk_release_line_and_reports_full_version(
    dtk_environment_lock: SimpleNamespace,
    version: str,
) -> None:
    env = dtk_environment_lock
    env.version_file.write_text(f"  {version}  \n", encoding="utf-8")
    report = _check_environment_lock(env.path, **env.runtime)
    assert report["rocm"] == version


@pytest.mark.parametrize(
    "version",
    (
        "26.03.9",
        "26.05",
        "27.04.1",
        "26.040",
        "26.040.1",
        "26.04foo",
        "26.04.",
        "26.04..1",
        "26.04.x",
        "26.04.1-",
        "26.04.1+",
        "26.04.1 build 123",
        "unknown",
        "",
    ),
)
def test_environment_lock_rejects_other_or_malformed_dtk_versions(
    dtk_environment_lock: SimpleNamespace,
    version: str,
) -> None:
    env = dtk_environment_lock
    env.version_file.write_text(f"{version}\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="DTK/ROCm drift"):
        _check_environment_lock(env.path, **env.runtime)


@pytest.mark.parametrize("match", (None, "exact"))
def test_environment_lock_preserves_exact_dtk_matching(
    dtk_environment_lock: SimpleNamespace,
    match: str | None,
) -> None:
    env = dtk_environment_lock
    env.lock["rocm"].pop("match", None)
    if match is not None:
        env.lock["rocm"]["match"] = match
    env.path.write_text(json.dumps(env.lock), encoding="utf-8")
    assert _check_environment_lock(env.path, **env.runtime)["rocm"] == "26.04"
    env.version_file.write_text("26.04.1\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="DTK/ROCm drift"):
        _check_environment_lock(env.path, **env.runtime)


@pytest.mark.parametrize(
    "specification",
    (
        {"match": "prefix"},
        {"match": []},
        {"version": "26.04", "versions": ["26.04", "26.10"]},
        {"version": None, "versions": []},
        {"version": None, "versions": ["26.04", 26.10]},
        {"version": None, "versions": ["26.04", "26.04"]},
        {"match": "release_line", "version": "26"},
        {"match": "release_line", "version": "26.04.1"},
        {"match": "release_line", "version": "26.04|27.01"},
    ),
)
def test_environment_lock_rejects_invalid_dtk_matching_rules(
    dtk_environment_lock: SimpleNamespace,
    specification: dict,
) -> None:
    env = dtk_environment_lock
    env.lock["rocm"].update(specification)
    env.path.write_text(json.dumps(env.lock), encoding="utf-8")
    with pytest.raises(PreflightError, match="DTK/ROCm.*(match|release line)"):
        _check_environment_lock(env.path, **env.runtime)


@pytest.mark.parametrize("failure", ("missing_version_file", "missing_root"))
def test_environment_lock_requires_readable_dtk_version(
    dtk_environment_lock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    env = dtk_environment_lock
    if failure == "missing_version_file":
        env.version_file.unlink()
        message = "cannot read DTK/ROCm version"
    else:
        monkeypatch.delenv(env.lock["rocm"]["environment"])
        message = "runner environment is missing"
    with pytest.raises(PreflightError, match=message):
        _check_environment_lock(env.path, **env.runtime)


def test_evalscope_is_required_only_by_evalscope_jobs() -> None:
    config = _config()
    evalscope_jobs = {
        "qwen35-gsm8k",
        "qwen3-vl-mmmu",
        "qwen3-8b-gsm8k",
        "qwen38-flash-next-humaneval",
        "qwen38-flash-next-int8-pp2-tp4-humaneval",
        "deepseek-gsm8k",
        "glm52-pcp",
        "glm53-flash-channel-fp8-humaneval",
        "kimi-k25-humaneval",
    }
    expected = {
        "kind": "distribution",
        "name": "evalscope",
        "match": "exact",
        "version": "1.9.1",
    }
    for job_id in evalscope_jobs:
        assert expected in config["jobs"][job_id]["requirements"]
    assert expected not in config["jobs"]["qwen35-smoke"]["requirements"]


def test_unavailable_model_tests_are_disabled_without_blocking_related_jobs() -> None:
    config = _config()
    full_jobs = {
        job["registry_job"] for job in build_matrix(config, profile="full")
    }
    nightly_jobs = {
        job["registry_job"] for job in build_matrix(config, profile="nightly")
    }
    assert {"mamba-smoke", "glm52-pcp"}.isdisjoint(full_jobs)
    assert {"mamba-smoke", "glm52-pcp"}.isdisjoint(nightly_jobs)

    pooling_requirements = config["jobs"]["qwen3-pooling"]["requirements"]
    assert not any(
        requirement.get("env") == "VLLM_HCU_QWEN3_RERANKER_SEQCLS_06B_MODEL"
        for requirement in pooling_requirements
    )
    disabled_targets = {
        registration.target
        for registration in parse_registry()
        if registration.disabled is not None
    }
    assert (
        "tests/integration/server/test_qwen3_pooling_server.py::"
        "test_qwen3_reranker_score_and_rerank_server_smoke"
    ) in disabled_targets

    environment_lock = json.loads(
        (
            REPOSITORY
            / ".github/workflows/configs/hcu-runner-environment.json"
        ).read_text(encoding="utf-8")
    )
    assert "evalscope" not in environment_lock["distributions"]


def test_distribution_requirement_is_checked_on_demand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requirement = {
        "kind": "distribution",
        "name": "evalscope",
        "match": "exact",
        "version": "1.9.1",
    }
    monkeypatch.setattr(
        "hcu_ci_preflight._distribution_version",
        lambda name: None,
    )
    with pytest.raises(
        PreflightError,
        match="required distribution is missing: evalscope",
    ):
        _check_requirements([requirement], None)

    monkeypatch.setattr(
        "hcu_ci_preflight._distribution_version",
        lambda name: "1.9.1",
    )
    assert _check_requirements([requirement], None) == [
        {
            "kind": "distribution",
            "name": "evalscope",
            "version": "1.9.1",
        }
    ]


@pytest.mark.parametrize("marker", ["config.json", "params.json"])
def test_incomplete_primary_model_falls_back_in_preflight_and_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker: str,
) -> None:
    from tests.fixtures.resources import TestResources
    from tests.integration.model_runtime import require_model_runtime

    first, second = tmp_path / "public", tmp_path / "public4"
    relative = "qwen3/Qwen3-4B"
    lora_env = "VLLM_HCU_LORA_BASE_MODEL"
    kv_env = "VLLM_HCU_KV_TRANSFER_MODEL"
    item = {"kind": "model", "env": kv_env, "relative": relative}
    monkeypatch.delenv(kv_env, raising=False)
    for root in (first, second):
        (root / relative).mkdir(parents=True)
    monkeypatch.delenv(lora_env, raising=False)
    monkeypatch.setenv(
        "VLLM_HCU_TEST_MODEL_ROOTS", os.pathsep.join(map(str, (first, second)))
    )
    monkeypatch.setattr("tests.integration.model_runtime.available_hcu_count", lambda: 1)

    def smoke() -> Path:
        return require_model_runtime(
            TestResources(model_root=first, strict=True),
            env_name=lora_env, relative_path=relative, label="Qwen3-4B",
        )

    def preflight() -> Path:
        return Path(_check_requirements([item], first, (second,))[0]["path"])

    # Missing everywhere must still fail, including an explicit invalid override.
    with pytest.raises(PreflightError, match="not loadable") as missing:
        preflight()
    assert str((second / relative).resolve()) in str(missing.value)
    with pytest.raises(pytest.fail.Exception, match="not a loadable"):
        smoke()
    (second / relative / marker).write_text("{}", encoding="utf-8")
    assert preflight() == smoke() == (second / relative).resolve()
    with monkeypatch.context() as overrides:
        overrides.setenv(lora_env, str(first / relative))
        overrides.setenv(kv_env, str(first / relative))
        with pytest.raises(PreflightError, match="not loadable"):
            preflight()
        with pytest.raises(pytest.fail.Exception, match="not a loadable"):
            smoke()
    (first / relative / marker).write_text("{}", encoding="utf-8")
    assert preflight() == smoke() == (first / relative).resolve()


def test_lora_adapter_path_needs_no_base_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.fixtures.resources import TestResources
    from tests.integration.model_runtime import require_resource_path

    first, second = tmp_path / "public", tmp_path / "public4"
    adapter = second / "lora" / "adapter"
    adapter.mkdir(parents=True)
    monkeypatch.setenv(
        "VLLM_HCU_TEST_MODEL_ROOTS", os.pathsep.join(map(str, (first, second)))
    )
    monkeypatch.delenv("VLLM_HCU_QWEN3_4B_LORA_A", raising=False)
    assert require_resource_path(
        TestResources(model_root=first, strict=True),
        env_name="VLLM_HCU_QWEN3_4B_LORA_A", relative_path="lora/adapter", label="LoRA",
    ) == adapter.resolve()


def test_model_requirement_searches_additional_model_roots(
    tmp_path: Path,
) -> None:
    primary_root = tmp_path / "public"
    secondary_root = tmp_path / "parastor"
    model_path = secondary_root / "qwen3.5" / "Qwen3.5-9B"
    primary_root.mkdir()
    model_path.mkdir(parents=True)
    (model_path / "config.json").write_text("{}\n", encoding="utf-8")
    requirement = {
        "kind": "model",
        "env": "VLLM_HCU_QWEN35_9B_MODEL",
        "relative": "qwen3.5/Qwen3.5-9B",
    }

    assert _check_requirements(
        [requirement],
        primary_root,
        (secondary_root,),
    ) == [
        {
            "env": "VLLM_HCU_QWEN35_9B_MODEL",
            "kind": "model",
            "path": str(model_path.resolve()),
        }
    ]


def test_resolved_model_path_is_exported_for_selected_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_name = "VLLM_HCU_QWEN35_9B_MODEL"
    monkeypatch.delenv(env_name, raising=False)

    _export_resolved_resource_environment(
        [{"env": env_name, "kind": "model", "path": "/models/parastor/qwen"}]
    )

    assert os.environ[env_name] == "/models/parastor/qwen"


def test_hcu_container_uses_checked_out_environment_lock() -> None:
    source = (
        REPOSITORY / "scripts/ci/hcu/hcu_ci_start_container.sh"
    ).read_text(encoding="utf-8")
    assert (
        "HCU_CI_ENVIRONMENT_LOCK=/vllm-plugin-das/.github/workflows/"
        "configs/hcu-runner-environment.json"
    ) in source
    assert "/parastor/opendas/DL_DATA/llm-models" in source
    assert "VLLM_HCU_TEST_MODEL_ROOTS" in source
    assert "/models/public" in source
    assert "/models/parastor" in source
    assert ":/models/llm-models:ro" not in source


def test_selected_hcu_path_uses_resolved_supported_python() -> None:
    paths = (
        "scripts/ci/hcu/hcu_ci_start_container.sh",
        "scripts/ci/hcu/hcu_ci_install_dependency.sh",
        "scripts/ci/hcu/hcu_ci_resolve_image.sh",
        ".github/workflows/_selected-hcu-tests.yml",
    )
    sources = {
        path: (REPOSITORY / path).read_text(encoding="utf-8") for path in paths
    }

    assert 'command -v python3' in sources[paths[0]]
    assert "for python_name in" not in sources[paths[0]]
    assert "hcu_ci_create_python_wrapper.sh" in sources[paths[0]]
    assert "ln -sf" not in sources[paths[0]]
    assert "/usr/local/bin/hcu-ci-python" in sources[paths[0]]
    assert "/usr/local/bin/hcu-ci-python" in sources[paths[1]]
    assert "/usr/local/bin/hcu-ci-python" in sources[paths[3]]
    assert "command -v python3" in sources[paths[2]]
    assert "for name in python3.10 python3.12" not in sources[paths[2]]
    assert "without the default python3" in sources[paths[2]]
    assert "github.workflow_sha" in sources[paths[3]]
    assert "Preserve caller HCU CI bootstrap" in sources[paths[3]]
    assert "docker cp" in sources[paths[3]]
    assert "hcu_ci_create_python_wrapper.sh" in sources[paths[3]]
    assert "hcu_ci_bootstrap_python.sh" in sources[paths[3]]
    bootstrap = (
        REPOSITORY / "scripts/ci/hcu/hcu_ci_bootstrap_python.sh"
    ).read_text(encoding="utf-8")
    assert "/usr/local/bin/python3.10" in bootstrap

    for path in paths[:3]:
        assert "/usr/local/bin/python3.10" not in sources[path]


def test_hcu_control_workflows_use_image_python_without_fixed_minor() -> None:
    paths = (
        ".github/workflows/hcu-pr-ci.yml",
        ".github/workflows/nightly-hcu.yml",
        ".github/workflows/patch-coverage.yml",
        ".github/workflows/full-enabled-hcu.yml",
    )
    for path in paths:
        source = (REPOSITORY / path).read_text(encoding="utf-8")
        assert "python3.10" not in source, path
        assert "python3 " in source or "python3\n" in source, path

    for path in (
        ".github/workflows/hcu-pr-ci.yml",
        ".github/workflows/nightly-hcu.yml",
        ".github/workflows/patch-coverage.yml",
        ".github/workflows/full-enabled-hcu.yml",
    ):
        source = (REPOSITORY / path).read_text(encoding="utf-8")
        assert "hcu_ci_preflight.py" in source, path
        assert "--check-lock-only" in source, path

    weekly = (
        REPOSITORY / ".github/workflows/weekly-multi-node.yml"
    ).read_text(encoding="utf-8")
    assert "run: python3.10 .github/scripts/hcu_ci/run_hcu_ci_job.py" in weekly


def test_control_preflight_runs_with_python312_only(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    shutil.copy2(sys.executable, bin_dir / "python3")
    isolated_path = str(bin_dir)

    assert shutil.which("python3", path=isolated_path) == str(bin_dir / "python3")
    assert shutil.which("python3.10", path=isolated_path) is None
    completed = subprocess.run(
        [
            str(bin_dir / "python3"),
            str(CI_SCRIPTS / "hcu_ci_preflight.py"),
            "--environment-lock",
            str(
                REPOSITORY
                / ".github/workflows/configs/hcu-runner-environment.json"
            ),
            "--check-lock-only",
        ],
        check=False,
        capture_output=True,
        env={"PATH": isolated_path},
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert '"versions": [' in completed.stdout
    assert '"3.12.12"' in completed.stdout


def test_default_python312_wins_over_invalid_python310(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    default_python = bin_dir / "python3"
    invalid_python = bin_dir / "python3.10"
    shutil.copy2(sys.executable, default_python)
    invalid_python.write_text("#!/bin/sh\nexit 97\n", encoding="utf-8")
    invalid_python.chmod(0o755)
    isolated_path = str(bin_dir)

    selected = shutil.which("python3", path=isolated_path)
    assert selected == str(default_python)
    assert shutil.which("python3.10", path=isolated_path) == str(invalid_python)
    completed = subprocess.run(
        [
            selected,
            str(CI_SCRIPTS / "hcu_ci_preflight.py"),
            "--environment-lock",
            str(
                REPOSITORY
                / ".github/workflows/configs/hcu-runner-environment.json"
            ),
            "--check-lock-only",
        ],
        check=False,
        capture_output=True,
        env={"PATH": isolated_path},
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.skipif(os.name == "nt", reason="HCU CI wrapper is a Bash entrypoint")
def test_hcu_python_wrapper_preserves_venv_context(tmp_path: Path) -> None:
    venv_root = tmp_path / "runtime-venv"
    venv.EnvBuilder(with_pip=False, symlinks=False).create(venv_root)
    venv_python = venv_root / "bin" / "python3"
    purelib = Path(
        subprocess.check_output(
            [
                str(venv_python),
                "-c",
                "import sysconfig; print(sysconfig.get_paths()['purelib'])",
            ],
            text=True,
        ).strip()
    )
    (purelib / "hcu_ci_venv_marker.py").write_text(
        "VALUE = 'venv-only'\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / "external-bin" / "hcu-ci-python"
    helper = REPOSITORY / "scripts/ci/hcu/hcu_ci_create_python_wrapper.sh"

    subprocess.run(
        ["bash", str(helper), str(venv_python), str(wrapper)],
        check=True,
    )
    completed = subprocess.run(
        [
            str(wrapper),
            "-c",
            (
                "import hcu_ci_venv_marker, sys; "
                "print(sys.prefix); print(hcu_ci_venv_marker.VALUE)"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == [str(venv_root), "venv-only"]


@pytest.mark.skipif(os.name == "nt", reason="HCU CI bootstrap is a Bash entrypoint")
def test_caller_bootstrap_supports_legacy_tested_revision(tmp_path: Path) -> None:
    legacy_python = tmp_path / "usr/local/bin/python3.10"
    legacy_python.parent.mkdir(parents=True)
    shutil.copy2(sys.executable, legacy_python)
    wrapper = tmp_path / "usr/local/bin/hcu-ci-python"
    bootstrap = REPOSITORY / "scripts/ci/hcu/hcu_ci_bootstrap_python.sh"
    creator = REPOSITORY / "scripts/ci/hcu/hcu_ci_create_python_wrapper.sh"

    subprocess.run(
        [
            "bash",
            str(bootstrap),
            str(wrapper),
            str(legacy_python),
            str(creator),
        ],
        check=True,
    )
    completed = subprocess.run(
        [str(wrapper), "-c", "import sys; print(sys.version_info[:2])"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == str(sys.version_info[:2])


def test_hcu_control_container_uses_runner_identity() -> None:
    source = (
        REPOSITORY / "scripts/ci/hcu/hcu_ci_run_control_container.sh"
    ).read_text(encoding="utf-8")
    assert '--user "$(id -u):$(id -g)"' in source
    assert "--volume /etc/passwd:/etc/passwd:ro" in source
    assert "--volume /etc/group:/etc/group:ro" in source
    assert '--env "LOGNAME=$runner_user"' in source
    assert '--env "USER=$runner_user"' in source


def test_hcu_control_container_does_not_expose_accelerator_devices() -> None:
    source = (
        REPOSITORY / "scripts/ci/hcu/hcu_ci_run_control_container.sh"
    ).read_text(encoding="utf-8")
    assert "--privileged" not in source
    assert "/dev/kfd" not in source
    assert "/dev/dri" not in source


def test_workspace_repairs_detect_wrong_owners_and_directories() -> None:
    for relative in (
        ".github/workflows/hcu-pr-ci.yml",
        ".github/workflows/_selected-hcu-tests.yml",
        ".github/workflows/validate-docker-image.yml",
    ):
        source = (REPOSITORY / relative).read_text(encoding="utf-8")
        assert '! -uid "$uid"' in source
        assert '-type d ! -writable' in source
        assert '-type f ! -writable' not in source

    for relative in (
        ".github/workflows/hcu-pr-ci.yml",
        ".github/workflows/validate-docker-image.yml",
    ):
        source = (REPOSITORY / relative).read_text(encoding="utf-8")
        assert "docker image ls --format '{{.ID}}'" in source
        assert "--user 0:0" in source

    cleanup = (
        REPOSITORY / "scripts/ci/hcu/hcu_ci_cleanup_container.sh"
    ).read_text(encoding="utf-8")
    assert "docker image ls --format '{{.ID}}'" in cleanup
    assert "--user 0:0" in cleanup


def test_job_container_workflows_remove_root_owned_workspace() -> None:
    for relative in (
        ".github/workflows/patch-coverage.yml",
        ".github/workflows/nightly-hcu.yml",
        ".github/workflows/full-enabled-hcu.yml",
        ".github/workflows/weekly-multi-node.yml",
    ):
        source = (REPOSITORY / relative).read_text(encoding="utf-8")
        assert "Remove container-owned workspace files" in source


def test_docs_only_change_does_not_select_hardware() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["docs/runtime_patch_architecture_v0251.md"],
    )
    assert jobs == []
    assert groups == ["docs-only"]
    assert fallback is False


@pytest.mark.parametrize("jobs, expected", [([], "false"), ([{"id": "a"}], "true")])
def test_pr_selector_uses_shared_has_jobs_output(
    tmp_path: Path,
    jobs: list[dict[str, str]],
    expected: str,
) -> None:
    output = tmp_path / "github-output"
    _write_github_outputs(
        output,
        {
            "jobs": jobs,
            "groups": [],
            "docs_only": not jobs,
            "fallback": False,
        },
    )
    values = dict(
        line.split("=", 1)
        for line in output.read_text(encoding="utf-8").splitlines()
    )
    assert values["has_jobs"] == expected
    assert "has_hcu" not in values


def test_selected_hcu_workflow_pins_mutable_image_before_matrix() -> None:
    source = (
        REPOSITORY / ".github/workflows/_selected-hcu-tests.yml"
    ).read_text(encoding="utf-8")
    assert "resolve-image:" in source
    assert "docker pull \"$SOURCE_IMAGE\"" in source
    assert "Using immutable HCU CI image" in source
    assert "needs: resolve-image" in source
    assert "HCU_CI_IMAGE: ${{ needs.resolve-image.outputs.image }}" in source


def test_release_push_is_independent_from_image_validation() -> None:
    release = (
        REPOSITORY / ".github/workflows/release-docker-image.yml"
    ).read_text(encoding="utf-8")
    validation = (
        REPOSITORY / ".github/workflows/validate-docker-image.yml"
    ).read_text(encoding="utf-8")

    assert (
        'docker push "${HARBOR_SITE}/${HARBOR_NAMESPACE}/${IMAGE_TAG}"'
        in release
    )
    assert (
        'docker push "${HARBOR_SITE}/${HARBOR_NAMESPACE}/${LATEST_TAG}"'
        in release
    )
    assert 'echo "LATEST_TAG=vllm:${BASE_VERSION}-latest"' in release
    assert "CANDIDATE_TAG" not in release
    assert "hcu-image-reference" not in release
    assert "tools/run_patch_tests.py --suite contract" not in release
    assert "HCU_CI_VARIABLE_TOKEN" not in release

    assert "validate-image:" in release
    assert "uses: ./.github/workflows/validate-docker-image.yml" in release
    assert "image: ${{ needs.build.outputs.docker_image }}" in release
    assert "workflow_call:" in validation
    assert "image:" in validation
    assert "required: true" in validation
    assert "actions/download-artifact@v4" not in validation
    assert "vllm:0.25.1-latest" not in validation
    assert "HCU_CI_IMAGE_V0281" in validation
    assert 'docker pull "$SOURCE_IMAGE"' in validation
    assert "tools/run_patch_tests.py --suite contract" in validation
    assert "promote_latest" not in validation
    assert 'docker push "$latest_image"' not in validation


def test_moe_change_selects_kernel_and_tp_ep_jobs() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["vllm_hcu/model_executor/layers/fused_moe/aiter_runtime.py"],
    )
    assert {job["registry_job"] for job in jobs}.issuperset(
        {"accuracy-gfx936", "accuracy-gfx938", "qwen35-tp-ep"}
    )
    assert "moe" in groups
    assert fallback is False


def test_unified_aiter_moe_accuracy_test_selects_gfx938() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["tests/accuracy/test_unified_aiter_moe_operator.py"],
    )
    assert {job["registry_job"] for job in jobs} == {
        "accuracy-gfx936",
        "accuracy-gfx938",
    }
    assert groups == ["kernel-accuracy-tests"]


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("include_related_paths", [False, True])
def test_gfx938_indexer_regression_is_selected_and_partitioned(
    full: bool, include_related_paths: bool,
) -> None:
    target = "tests/kernels/test_gfx938_indexer_normal_layout.py"
    changed_paths = [target]
    if include_related_paths:
        changed_paths.extend([
            "vllm_hcu/v1/attention/ops/rocm_aiter_mla_sparse.py",
            "tests/runtime_patch/test_indexer_cache_backing_view.py",
            "tests/runtime_patch/test_lightop_categorized_api.py",
        ])
    jobs, _, _ = select_jobs(_config(), changed_paths, full=full)
    selected_jobs = [
        job for job in jobs if job["registry_job"] == "accuracy-gfx938"
    ]
    assert selected_jobs
    registrations = [
        registration for registration in parse_registry()
        if registration.job == "accuracy-gfx938"
        and registration.disabled is None
    ]
    assigned_targets = [
        registration.target
        for job in selected_jobs
        for registration in partition_registrations(
            registrations, job["partition_id"], job["partition_size"],
        )
    ]
    assert assigned_targets.count(target) == 1
    assert _contains_pytest_hcu_marker(REPOSITORY / target)


def test_deepseek_runtime_change_selects_deepseek_jobs() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["vllm_hcu/model_executor/layers/deepseek_v4_attention.py"],
    )
    assert {job["id"] for job in jobs} == {
        "deepseek-tp-ep",
        "deepseek-gsm8k",
    }
    assert "deepseek-runtime" in groups
    assert fallback is False


def test_gpu_memory_helper_selects_all_enabled_model_jobs() -> None:
    config = _config()
    selected, groups, fallback = select_jobs(
        config, ["tests/integration/gpu_memory.py"],
    )
    selected_jobs = {job["registry_job"] for job in selected}
    expected = {
        job_id for job_id, job in config["jobs"].items()
        if (job["suite"] == "model" or job_id == "integration-smoke-gfx938")
        and job_id in _enabled_registry_jobs()
    }
    assert selected_jobs == expected
    assert groups == ["gpu-memory-helper"]
    assert fallback is False
    assert selected_jobs.isdisjoint({
        "qwen38-flash-next-humaneval",
        "qwen38-flash-next-int8-pp2-tp4-humaneval",
        "glm53-flash-channel-fp8-humaneval",
        "kimi-k25-humaneval",
    })


def test_model_runtime_change_selects_text_vl_and_pooling_models() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["tests/integration/model_runtime.py"],
    )
    assert {job["registry_job"] for job in jobs}.issuperset(
        {
            "qwen35-smoke",
            "qwen25-models",
            "qwen3-pooling",
        }
    )
    assert "model-runtime-helper" in groups
    assert fallback is False


def test_qwen35_smoke_change_selects_every_registered_job() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["tests/integration/models/test_qwen35_9b_smoke.py"],
    )
    assert {job["registry_job"] for job in jobs} == {
        "integration-smoke-gfx938",
        "qwen35-smoke",
    }
    assert groups == ["qwen35-smoke-tests"]
    assert fallback is False


def test_deepseek_eval_change_does_not_select_tp_ep() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["tests/integration/server/test_evalscope_deepseek_r1_gsm8k.py"],
    )
    assert {job["registry_job"] for job in jobs} == {"deepseek-gsm8k"}
    assert groups == ["deepseek-evalscope"]
    assert fallback is False


def test_evalscope_report_change_runs_the_changed_test_job() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["tests/integration/server/test_evalscope_report_threshold.py"],
    )
    assert {job["registry_job"] for job in jobs} == {
        "integration-smoke-gfx938"
    }
    assert groups == ["evalscope-report-tests"]
    assert fallback is False


def test_gfx936_only_kernel_cases_stay_on_the_gfx936_job() -> None:
    jobs, _, _ = select_jobs(_config(), ["tests/accuracy/test_hcu_kernel_accuracy.py"])
    args = {job["registry_job"]: job["pytest_args"] for job in jobs}
    module = "tests/accuracy/test_hcu_kernel_accuracy.py::"
    indexer = module + "test_bf16_indexer_decode_ignores_interleaved_pages"
    workspace = module + "test_hcu_prefill_workspace_releases_scratch_between_layers"
    assert args["accuracy-gfx938"] == ["--deselect", indexer, "--deselect", workspace]
    assert indexer not in args["accuracy-gfx936"]
    assert workspace not in args["accuracy-gfx936"]


def test_kernel_accuracy_change_runs_both_supported_architectures() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["tests/accuracy/test_hcu_kernel_accuracy.py"],
    )
    assert {job["registry_job"] for job in jobs} == {
        "accuracy-gfx936",
        "accuracy-gfx938",
    }
    assert groups == ["kernel-accuracy-tests"]
    assert fallback is False


@pytest.mark.parametrize(
    "changed_path",
    [
        "scripts/ci/hcu/hcu_ci_start_container.sh",
        ".github/configs/hcu-test-map.json",
    ],
)
def test_ci_preparation_change_selects_ci_smoke(changed_path: str) -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        [changed_path],
    )
    assert {job["registry_job"] for job in jobs} == {
        "accuracy-gfx936",
        "contract-hcu-gfx936",
        "integration-smoke-gfx938",
    }
    assert groups == ["ci"]
    assert fallback is False


def test_classified_and_unclassified_changes_keep_conservative_fallback() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        [
            "tests/integration/lora/test_qwen3_4b_lora_switching.py",
            "vllm_hcu/forward_context_runtime.py",
        ],
    )
    assert {job["registry_job"] for job in jobs} == {
        "accuracy-gfx936",
        "contract-hcu-gfx936",
        "integration-smoke-gfx938",
        "lora",
    }
    assert groups == ["lora", "conservative-fallback"]
    assert fallback is True


def test_non_hcu_document_does_not_add_fallback_to_classified_change() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        [
            "tests/README.md",
            "tests/integration/lora/test_qwen3_4b_lora_switching.py",
        ],
    )
    assert {job["registry_job"] for job in jobs} == {
        "lora",
    }
    assert groups == ["lora"]
    assert fallback is False


def test_protocol_change_selects_protocol_server_job() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["tests/integration/server/test_qwen3_protocol_features.py"],
    )
    assert {job["registry_job"] for job in jobs} == {"qwen3-protocol"}
    assert "qwen3-protocol-tests" in groups
    assert fallback is False


def test_pooling_server_change_selects_pooling_job() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["tests/integration/server/test_qwen3_pooling_server.py"],
    )
    assert {job["registry_job"] for job in jobs} == {"qwen3-pooling"}
    assert "pooling-tests" in groups
    assert fallback is False


def test_protocol_helper_change_selects_all_server_consumers() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["tests/integration/server/openai_server.py"],
    )
    assert {job["registry_job"] for job in jobs} == {
        "qwen25-models",
        "qwen3-pooling",
        "qwen3-protocol",
    }
    assert "protocol-tests" in groups
    assert fallback is False


def test_mamba_change_does_not_select_disabled_model_smoke() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["vllm_hcu/model_executor/layers/mamba_runtime.py"],
    )
    assert jobs == []
    assert "mamba" in groups
    assert fallback is False


def test_unknown_production_change_uses_conservative_fallback() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["vllm_hcu/new_runtime_area.py"],
    )
    assert {job["registry_job"] for job in jobs} == {
        "accuracy-gfx936",
        "contract-hcu-gfx936",
        "integration-smoke-gfx938",
    }
    assert groups == ["conservative-fallback"]
    assert fallback is True


def test_accuracy_mode_adds_all_accuracy_jobs() -> None:
    jobs, groups, fallback = select_jobs(
        _config(),
        ["docs/accuracy-notes.md"],
        accuracy=True,
    )
    assert {job["registry_job"] for job in jobs}.issuperset(
        {
            "qwen35-gsm8k",
            "qwen3-8b-gsm8k",
            "qwen3-vl-mmmu",
            "deepseek-gsm8k",
        }
    )
    assert "docs-only" in groups
    assert "accuracy-hcu" in groups
    assert fallback is False


def test_preflight_hides_runtime_dependency_import_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__
    private_backend_name = "".join(("A", "M", "D"))

    def fail_torch_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError(
                f"{private_backend_name} backend package is unavailable"
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_torch_import)

    with pytest.raises(
        PreflightError,
        match="^HCU runtime dependency initialization failed\\.$",
    ) as error:
        run_preflight(
            expected_arch="gfx936",
            required_cards=1,
            requirements=[],
        )

    assert error.value.__suppress_context__ is True
    assert private_backend_name not in str(error.value)


def test_preflight_hides_device_inspection_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    private_link_name = "".join(("XG", "MI"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "device_count",
        lambda: (_ for _ in ()).throw(
            RuntimeError(f"{private_link_name} backend query failed")
        ),
    )

    with pytest.raises(
        PreflightError,
        match="^HCU device inspection failed\\.$",
    ) as error:
        run_preflight(
            expected_arch="gfx936",
            required_cards=1,
            requirements=[],
        )

    assert error.value.__suppress_context__ is True
    assert private_link_name not in str(error.value)


def test_dataset_preflight_searches_dataset_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = [tmp_path / "public", tmp_path / "parastor"]
    source = roots[1] / "gsm8k/main"
    source.mkdir(parents=True)
    (source / "test-00000-of-00001.parquet").write_bytes(b"parquet")
    monkeypatch.setenv("VLLM_HCU_TEST_DATASET_ROOTS", os.pathsep.join(map(str, roots)))
    monkeypatch.delenv("VLLM_HCU_GSM8K_DATASET", raising=False)
    requirement = {"kind": "dataset", "env": "VLLM_HCU_GSM8K_DATASET", "relative": "gsm8k"}
    assert _check_requirements([requirement], tmp_path / "models") == [
        {"env": requirement["env"], "kind": "dataset", "path": str(source.parent)}
    ]


def test_dataset_preflight_rejects_empty_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "gsm8k"
    source.mkdir()
    monkeypatch.setenv("VLLM_HCU_TEST_DATASET_ROOT", str(tmp_path))
    monkeypatch.delenv("VLLM_HCU_TEST_DATASET_ROOTS", raising=False)
    monkeypatch.delenv("VLLM_HCU_GSM8K_DATASET", raising=False)
    with pytest.raises(PreflightError, match="local dataset is unavailable"):
        _check_requirements(
            [{"kind": "dataset", "env": "VLLM_HCU_GSM8K_DATASET", "relative": "gsm8k"}], None
        )


def test_humaneval_jobs_request_isolated_containers() -> None:
    human_jobs = [
        job for name, job in _config()["jobs"].items() if "humaneval" in name
    ]
    assert human_jobs
    assert all(job["isolate_generated_code"] is True for job in human_jobs)
    assert all(
        any(item.get("env") == "VLLM_HCU_HUMANEVAL_DATASET" for item in job["requirements"])
        for job in human_jobs
    )


def test_temporarily_disabled_model_jobs_are_not_scheduled() -> None:
    disabled_jobs = {
        "kimi-k25-humaneval",
        "qwen38-flash-next-humaneval",
        "qwen38-flash-next-int8-pp2-tp4-humaneval",
        "glm53-flash-channel-fp8-humaneval",
    }
    config = _config()
    registrations = parse_registry()
    for job in disabled_jobs:
        entries = [entry for entry in registrations if entry.job == job]
        assert entries
        assert all(entry.disabled and "temporarily disabled" in entry.disabled for entry in entries)
    nightly = build_matrix(config, profile="nightly")
    assert disabled_jobs.isdisjoint({job["registry_job"] for job in nightly})
    selected, _, _ = select_jobs(config, ["tests/integration/server/evalscope_server.py"])
    assert disabled_jobs.isdisjoint({job["registry_job"] for job in selected})
    assert "kimi-k25-humaneval" not in {job["registry_job"] for job in selected}


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_pid_controller_snapshot_records_thread_limits_and_events(tmp_path: Path, version: str) -> None:
    missing = tmp_path / "unavailable"
    root = tmp_path / version
    root.mkdir()
    for name, value in {
        "pids.max": "8192", "pids.current": "2305", "pids.events": "max 0"
    }.items():
        (root / name).write_text(value + "\n")
    if version == "v2":
        (root / "pids.peak").write_text("2306\n")
    actual = _pid_cgroup_snapshot((missing, root))
    assert actual == {
        "path": str(root), "pids.max": "8192", "pids.current": "2305",
        "pids.events": "max 0", "pids.peak": "2306" if version == "v2" else None,
    }


def test_pid_controller_snapshot_handles_missing_controller(tmp_path: Path) -> None:
    assert _pid_cgroup_snapshot((tmp_path,)) == {"path": None}


@pytest.mark.parametrize("value", ["0", "-1", "not-a-number", "8192; echo invalid"])
def test_ci_container_rejects_invalid_pid_limit_before_docker(
    tmp_path: Path, value: str
) -> None:
    env = os.environ.copy()
    env.update(
        HCU_CI_IMAGE="example.invalid/vllm@sha256:" + "0" * 64,
        HCU_CI_CONTAINER_NAME="ci-pids-validation",
        GITHUB_WORKSPACE=str(tmp_path),
        HCU_CI_PIDS_LIMIT=value,
    )
    result = subprocess.run(
        ["bash", str(REPOSITORY / "scripts/ci/hcu/hcu_ci_start_container.sh")],
        env=env, text=True, capture_output=True,
    )
    assert result.returncode == 2
    assert "HCU_CI_PIDS_LIMIT must be a positive integer" in result.stderr
