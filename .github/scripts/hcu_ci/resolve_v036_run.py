# SPDX-License-Identifier: Apache-2.0
"""Resolve a frozen release/PR checkout before running any submitted code."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import sys
import time

SPEC = importlib.util.spec_from_file_location(
    "hcu_authorization", Path(__file__).with_name("check_hcu_ci_authorization.py")
)
AUTH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUTH)
TARGET = runpy.run_path(str(Path(__file__).with_name("vllm_target.py")))
VERSION, UPSTREAM_SHA = TARGET["read_target"]()


def sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise AUTH.AuthorizationError("expected a complete lowercase commit SHA")
    return value


WORKFLOW = ".github/workflows/hcu-pr-ci-v036.yml"
CONFIRM_QUEUE_SECONDS = 15 * 60


def check_dispatch(environment, github, parent, number, head):
    """Bind the child to an active, trusted PR job naming this exact child ID."""
    if (environment["GITHUB_ACTOR"] != "github-actions[bot]"
            or not isinstance(parent, str) or not re.fullmatch(r"[1-9][0-9]*", parent)
            or environment["GITHUB_RUN_ATTEMPT"] != "1"):
        raise AUTH.AuthorizationError("invalid automatic dispatch identity")
    child = environment["GITHUB_RUN_ID"]
    # A repository token or an existing label alone is never authorization.
    # Only the parent receives this child ID in the response to its POST.
    marker = f"Confirm HCU {child} for PR {number} at {head}"
    path = f'/repos/{environment["GITHUB_REPOSITORY"]}/actions/runs/{parent}'
    deadline = time.monotonic() + CONFIRM_QUEUE_SECONDS
    while time.monotonic() < deadline:
        run = AUTH.read_with_retry(github, path, deadline=deadline)
        if (run.get("event") != "pull_request_target" or run.get("path") != WORKFLOW
                or str(run.get("id")) != parent or run.get("conclusion") is not None):
            raise AUTH.AuthorizationError("invalid or inactive authorization run")
        # The child may be scheduled before the parent confirmation job.
        # A queued run can only be polled, never used to grant access.
        status = run.get("status")
        if status in ("queued", "waiting", "pending", "requested"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(10, remaining))
            continue
        if status != "in_progress":
            raise AUTH.AuthorizationError("inactive authorization run")
        jobs = AUTH.read_with_retry(
            github, path + "/jobs?filter=latest&per_page=100", deadline=deadline
        )["jobs"]
        confirmations = [j for j in jobs if j["name"].startswith("Confirm HCU ")]
        if confirmations:
            if len(confirmations) != 1 or confirmations[0]["name"] != marker:
                raise AUTH.AuthorizationError("parent confirmation identity mismatch")
            status = confirmations[0]["status"]
            if status not in ("queued", "waiting", "pending", "requested", "in_progress"):
                raise AUTH.AuthorizationError("inactive parent confirmation job")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if confirmations and confirmations[0]["status"] == "in_progress":
            return
        time.sleep(min(10, remaining))
    raise AUTH.AuthorizationError("timed out waiting for parent confirmation to start")


def resolve(event, environment, github):
    """Validate the live PR and manual actor; return only bounded output values."""
    kind = environment["GITHUB_EVENT_NAME"]
    repository = environment["GITHUB_REPOSITORY"]
    inputs = event.get("inputs") or {}
    number = inputs.get("pr_number", "")
    expected = inputs.get("expected_head", "")
    candidate = inputs.get("candidate_image", "")
    parent = inputs.get("authorization_run", "")
    if kind not in ("push", "workflow_dispatch", "pull_request_target"):
        raise AUTH.AuthorizationError("unsupported release event")
    if kind != "pull_request_target" and environment["GITHUB_REF"] != "refs/heads/main":
        raise AUTH.AuthorizationError("release/manual runs require ref main")
    if candidate and (kind != "workflow_dispatch" or not number or not expected):
        raise AUTH.AuthorizationError("candidate image requires an exact-head manual PR run")
    manual_pr = kind == "workflow_dispatch" and bool(number or expected)
    if parent and (not manual_pr or candidate):
        raise AUTH.AuthorizationError("automatic dispatch requires a PR and the configured image")
    if manual_pr:
        if not isinstance(number, str) or not re.fullmatch(r"[1-9][0-9]*", number):
            raise AUTH.AuthorizationError("manual PR requires a positive pr_number")
        sha(expected)
    elif kind == "pull_request_target":
        pull = event.get("pull_request", {})
        number = pull.get("number")
        if type(number) is not int or number <= 0:
            raise AUTH.AuthorizationError("PR event has no valid number")
        number = str(number)
        expected = sha(pull.get("head", {}).get("sha"))
    else:
        return dict(head_sha=sha(environment["GITHUB_SHA"]), base_sha="",
                    pr_number="", manual_authorized="", release="v" + VERSION)

    if parent:
        check_dispatch(environment, github, parent, number, expected)
    # Read the live head and base *after* any runner queue delay.
    pull = AUTH.read_with_retry(github, f"/repos/{repository}/pulls/{number}")
    if (not isinstance(pull, dict) or pull.get("state") != "open"
            or pull.get("number") != int(number)
            or pull.get("base", {}).get("ref") != "main"
            or pull.get("base", {}).get("repo", {}).get("full_name") != repository):
        raise AUTH.AuthorizationError("PR must be open against this repository's main")
    if sha(pull.get("head", {}).get("sha")) != expected:
        raise AUTH.AuthorizationError("PR head moved; dispatch the current expected_head")
    if parent:
        if sha(environment["GITHUB_SHA"]) != sha(pull["base"].get("sha")):
            raise AUTH.AuthorizationError("main moved before dispatch")
    elif manual_pr:
        actor = environment["GITHUB_ACTOR"]
        # Explicit dispatch binds this actor's authorization to expected_head.
        # A persistent ready-hcu label never grants manual authorization.
        from urllib.parse import quote
        permission = AUTH.read_with_retry(
            github, f"/repos/{repository}/collaborators/{quote(actor, safe='')}/permission"
        )
        if permission.get("permission") not in AUTH.TRUSTED_PERMISSIONS:
            raise AUTH.AuthorizationError("manual PR execution requires a trusted dispatch actor")
    result = dict(head_sha=expected, base_sha=sha(pull["base"].get("sha")),
                  pr_number=number, manual_authorized="true" if manual_pr and not parent else "",
                  release="v" + VERSION)
    if parent:
        result["dispatch_authorized"] = "true"
    return result


def image_policy(release, path=None):
    """Read only the release policy in the trusted checkout, never the PR tree."""
    path = path or TARGET["release_map"](release)
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["release"] != release:
        raise AUTH.AuthorizationError("image policy and Core release differ")
    suffix = TARGET["release_key"](release).upper()
    values = {"image_variable": "HCU_CI_IMAGE_" + suffix,
              "runner_variable": "HCU_CI_RUNNER_MODE_" + suffix}
    for role in ("daily", "release"):
        repo = config["image_repositories"][role]
        if not re.fullmatch(r"(?:[a-z0-9][a-z0-9_.-]*/)+vllm", repo):
            raise AUTH.AuthorizationError("invalid vLLM image repository")
        values[role + "_repository"] = repo
    return values


def main():
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        def github(path):
            return AUTH._github_json(os.environ["GITHUB_API_URL"] + path,
                                     os.environ["GITHUB_TOKEN"])
        output = resolve(event, os.environ, github)
        output["upstream_sha"] = UPSTREAM_SHA
        output.update(image_policy(output["release"]))
        AUTH._write_outputs(output)
        print(json.dumps(output, sort_keys=True))
    except (AUTH.AuthorizationError, KeyError, OSError, ValueError, TypeError) as exc:
        print(f"v0.36 run resolution failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
