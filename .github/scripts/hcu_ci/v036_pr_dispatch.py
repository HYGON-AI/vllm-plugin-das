# SPDX-License-Identifier: Apache-2.0
"""Trusted main only. Never fetch a fork tree, execute PR code or consume its artifacts."""

import json
import os
from pathlib import Path
import re
import runpy
import sys
import time
import urllib.request


read_with_retry = runpy.run_path(
    str(Path(__file__).with_name("check_hcu_ci_authorization.py"))
)["read_with_retry"]
WORKFLOW = "hcu-pr-ci-v036.yml"
REQUIRED = {
    "resolve-target", "select", "authorize-device", "v036-source-contract",
    "resolve-device-image", "v036-device-gfx936", "v036-device-gfx938", "v036-ci-gate",
}


def github(path, body=None):
    url = f'{os.environ["GITHUB_API_URL"]}/repos/{os.environ["GITHUB_REPOSITORY"]}/{path}'
    request = urllib.request.Request(url, headers={
        "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
        "Content-Type": "application/json",
        "X-GitHub-Api-Version": "2026-03-10",
    }, data=None if body is None else json.dumps(body).encode())
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def live_pr(number, head, base):
    pr = read_github(f"pulls/{number}")
    if (pr["state"] != "open" or pr["head"]["sha"] != head
            or pr["base"]["ref"] != "main" or pr["base"]["sha"] != base
            or pr["base"]["repo"]["full_name"] != os.environ["GITHUB_REPOSITORY"]):
        raise ValueError("PR or main changed during authorization")
    return pr


def changed_paths(number, count):
    # Do not allow a truncated file list or an ambiguous filename to select docs only.
    if type(count) is not int or not 0 < count <= 3000:
        return [".github/"]
    paths = []
    for offset in range(0, count, 100):
        page = read_github(f"pulls/{number}/files?per_page=100&page={offset // 100 + 1}")
        if not isinstance(page, list) or len(page) != min(100, count - offset):
            return [".github/"]
        for item in page:
            paths.append(item["filename"])
            if item["status"] == "renamed":
                paths.append(item["previous_filename"])
    if any(not p or p.strip() != p or p.splitlines() != [p] for p in paths):
        return [".github/"]
    return paths


def dispatch(number, head, parent):
    reply = github(f"actions/workflows/{WORKFLOW}/dispatches", {
        "ref": "main", "inputs": {"pr_number": number, "expected_head": head,
                                  "authorization_run": parent},
    })
    child = reply["workflow_run_id"]
    if type(child) is not int or child <= 0:
        raise ValueError("dispatch did not return a valid run ID")
    return child


def read_github(path):
    # Only GET paths go through this helper. Never replay a dispatch POST.
    return read_with_retry(github, path)


def confirm(child, base):
    path = f"actions/runs/{child}"
    while True:
        run = read_github(path)
        if (str(run["id"]) != child or run["event"] != "workflow_dispatch"
                or run["head_branch"] != "main" or run["head_sha"] != base
                or run["path"] != f".github/workflows/{WORKFLOW}" or run["run_attempt"] != 1):
            raise ValueError("unexpected device workflow")
        if run["status"] == "completed":
            jobs = read_github(path + "/jobs?per_page=100")["jobs"]
            if run["conclusion"] != "success":
                # The aggregate gate fails along with the underlying job.
                # Report only trusted stage names, never fetch job logs.
                failed = {j["name"] for j in jobs if j["conclusion"] == "failure"}
                stages = sorted((failed & REQUIRED) - {"v036-ci-gate"})
                if stages:
                    raise ValueError(f"device workflow {child} failed at {', '.join(stages)}")
                raise ValueError(f"device workflow {child} did not succeed")
            if not REQUIRED.issubset({j["name"] for j in jobs if j["conclusion"] == "success"}):
                raise ValueError("missing successful device or source checks")
            return
        time.sleep(30)


def main():
    number, head, base = (os.environ[k] for k in ("PR_NUMBER", "HEAD_SHA", "BASE_SHA"))
    if (os.environ["GITHUB_EVENT_NAME"] != "pull_request_target"
            or not re.fullmatch("[1-9][0-9]*", number)
            or not all(re.fullmatch("[0-9a-f]{40}", s) for s in (base, head))):
        raise ValueError("invalid trusted PR context")
    pr = live_pr(number, head, base)
    if sys.argv[1] == "paths":
        paths = changed_paths(number, pr["changed_files"])
        live_pr(number, head, base)
        Path("changed-v036.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    elif sys.argv[1] == "dispatch":
        if os.environ["READY"] == "true" and not any(label["name"] == "ready-hcu" for label in pr["labels"]):
            raise ValueError("ready-hcu was removed before dispatch")
        child = dispatch(number, head, os.environ["GITHUB_RUN_ID"])
        with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
            print(f"child={child}", file=stream)
    elif sys.argv[1] == "confirm":
        child = os.environ["CHILD_ID"]
        if not re.fullmatch("[1-9][0-9]*", child):
            raise ValueError("missing device run ID")
        print(f'Device run: {os.environ["GITHUB_SERVER_URL"]}/{os.environ["GITHUB_REPOSITORY"]}'
              f'/actions/runs/{child}', flush=True)
        confirm(child, base)
        live_pr(number, head, base)
    else:
        raise ValueError("unknown operation")


if __name__ == "__main__":
    main()
