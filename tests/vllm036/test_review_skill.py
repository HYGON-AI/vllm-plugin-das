# SPDX-License-Identifier: Apache-2.0
"""Keep the Plugin review entry point aligned with its release."""
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills/vllm-hcu-mr-review"
SPEC = importlib.util.spec_from_file_location("review", SKILL / "scripts/mr_review.py")
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


def test_review_target_and_links():
    release = json.loads((ROOT / ".github/configs/hcu-test-map-v036.json").read_text(encoding="utf-8"))
    assert release["release"] == "v0.36.0"
    assert review.TARGET == "main"
    assert review.REPO == "HYGON-AI/vllm-plugin-das"
    assert "name: vllm-hcu-mr-review" in (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert (SKILL / "example/usage.md").is_file()
    upgrade = ROOT / "skills/upgrading-vllm-hcu-upstream-first/SKILL.md"
    assert "../vllm-hcu-mr-review/SKILL.md" in upgrade.read_text(encoding="utf-8")


def test_review_uses_committed_or_staged_scope(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
                        "-c", "commit.gpgsign=false", *args], check=True)

    git("init", "-q", "-b", "work")
    source = tmp_path / "模型.py"
    source.write_text("base\n")
    git("add", source.name)
    git("commit", "-qm", "base")
    git("branch", review.TARGET)
    source.write_text("committed\n")
    git("commit", "-qam", "head")
    source.write_text("staged\n")
    git("add", source.name)
    source.write_text("unpublished\n")
    meta, diff = review.prepare(review.TARGET, "HEAD")
    assert meta["files"] == [source.name]
    assert b"+committed" in diff and b"+staged" not in diff
    staged, delta = review.prepare(None, None, staged=True)
    assert staged["staged"] and b"+staged" in delta and b"unpublished" not in delta
    out = review.write_report(tmp_path / "review", meta, diff)
    assert json.loads((out / "meta.json").read_text(encoding="utf-8")) == meta
    assert (out / "change.diff").read_bytes() == diff
    assert meta["head"] in (out / "review.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        review.write_report(out, meta, diff)
    assert source.read_text(encoding="utf-8") == "unpublished\n"


def test_foreign_target_rejected_before_fetch(monkeypatch):
    def wrong_target(*args):
        assert args[0] == "gh"
        return b'{"number": 1, "state": "OPEN", "baseRefName": "v0.36.0"}'

    monkeypatch.setattr(review, "run", wrong_target)
    with pytest.raises(ValueError, match="main"):
        review.pull_request(1)


def test_pr_changed_during_fetch(monkeypatch):
    metadata = dict(number=789, state="OPEN", baseRefName=review.TARGET,
                    baseRefOid="a" * 40, headRefOid="b" * 40)
    actions = []

    def fetch(*args):
        actions.append(args[0])
        if args[0] == "git":
            assert args[1] == "fetch"
            assert f"refs/heads/{review.TARGET}" in args
            assert "refs/pull/789/head" in args
            metadata["headRefOid"] = "c" * 40
            return b""
        assert review.REPO in args
        return json.dumps(metadata).encode()

    monkeypatch.setattr(review, "run", fetch)
    with pytest.raises(ValueError, match="changed during fetch"):
        review.pull_request(789)
    assert actions == ["gh", "git", "gh"]
