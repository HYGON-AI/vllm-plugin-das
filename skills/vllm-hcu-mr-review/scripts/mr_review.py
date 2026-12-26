# SPDX-License-Identifier: Apache-2.0
"""Collect local or GitHub review inputs without checking out PR code."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

REPO = "HYGON-AI/vllm-plugin-das"
TARGET = "v0.36.0"


def run(*args):
    return subprocess.run(args, check=True, stdout=subprocess.PIPE).stdout


def git(*args):
    return run("git", *args).decode("utf-8").strip()


def resolve(ref):
    return git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")


def pull_request(number):
    fields = "number,state,url,baseRefName,baseRefOid,headRefOid"
    info = json.loads(run("gh", "pr", "view", str(number), "--repo", REPO,
                          "--json", fields))
    if (info["number"] != number or info["state"] != "OPEN"
            or info["baseRefName"] != TARGET):
        raise ValueError(f"Expected an open {REPO} PR targeting {TARGET}")
    # Resolve by SHA after fetching, never execute a submitted checkout.
    git("fetch", "--no-tags", "--no-write-fetch-head", "--no-recurse-submodules",
        f"https://github.com/{REPO}.git", f"refs/heads/{TARGET}",
        f"refs/pull/{number}/head")
    current = json.loads(run("gh", "pr", "view", str(number), "--repo", REPO,
                             "--json", fields))
    if info != current:
        raise ValueError("The PR changed during fetch. Refresh the review.")
    return info


def prepare(base, head, staged=False, pr=None):
    if staged:
        start = target = resolve("HEAD")
        end = git("write-tree")
    else:
        target, end = resolve(base), resolve(head)
        start = git("merge-base", target, end)
    diff = ("diff", "--no-ext-diff", "--no-textconv", "--find-renames", "--no-color")
    data = run("git", *diff, start, end, "--")
    if not data.strip():
        raise ValueError("No changes in the requested scope")
    names = run("git", *diff, "--name-only", "-z", start, end, "--")
    metadata = dict(repository=REPO, target=TARGET, base=target, merge_base=start,
                    head=end, staged=staged, files=names.decode("utf-8").split("\0")[:-1])
    if pr:
        metadata["pull_request"] = pr["url"]
    return metadata, data


def write_report(output, metadata, diff):
    if output is None:
        output = Path(tempfile.mkdtemp(prefix="vllm-hcu-review-"))
    else:
        output.mkdir(parents=True, exist_ok=False)
    (output / "meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "change.diff").write_bytes(diff)
    scope = "暂存区树" if metadata["staged"] else "提交"
    report = f"""# 海光 HCU Plugin 审查

目标分支 `{TARGET}`，合并基点 `{metadata['merge_base']}`，
待审{scope} `{metadata['head']}`，共 {len(metadata['files'])} 个文件。

## 结论

待人工审查，填写 approve、request changes 或 comment。

## 按严重程度列出的发现

记录文件与行号、触发条件、影响、证据和建议修改。

## 复现命令和验证结果

记录上游对照、配套 wheel、卡型、后端、图模式与 CI 结果。

## 建议补充验证和剩余风险
"""
    (output / "review.md").write_text(report, encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    subs.add_parser("list")
    local = subs.add_parser("local")
    local.add_argument("--staged", action="store_true")
    local.add_argument("--base")
    local.add_argument("--head")
    remote = subs.add_parser("full")
    remote.add_argument("--pr", "--mr", type=int, required=True)
    for sub in (local, remote):
        sub.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if args.mode == "list":
        print(run("gh", "pr", "list", "--repo", REPO, "--base", TARGET,
                  "--state", "open").decode("utf-8"))
        return
    if args.mode == "local":
        if args.staged and (args.base or args.head):
            parser.error("--staged cannot be combined with a revision range")
        payload = prepare(args.base or TARGET, args.head or "HEAD", args.staged)
    else:
        if args.pr < 1:
            parser.error("expected a positive PR number")
        pr = pull_request(args.pr)
        payload = prepare(pr["baseRefOid"], pr["headRefOid"], pr=pr)
    print(write_report(args.out_dir, *payload))


if __name__ == "__main__":
    main()
