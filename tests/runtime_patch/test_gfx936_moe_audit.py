import json
from pathlib import Path

import pytest

from vllm_hcu.gfx936_fusions.moe import dispatch


@pytest.mark.parametrize("preexisting", [False, True])
def test_moe_audit_marker_creates_nested_directory(tmp_path, preexisting):
    target = tmp_path / "audit" / "moe"
    if preexisting:
        target.mkdir(parents=True)
    policy = json.loads((Path(dispatch.__file__).parents[1] / "policy/moe.json").read_text())
    observer = dispatch.Dispatch(policy, audit=target)
    observer.mark_installed(123)
    observer.mark_installed(123)
    assert json.loads((target / "moe-installed-123.json").read_text()) == {
        "aiter_sha256": policy["aiter_sha256"], "cells": len(policy["cells"])}


def test_disabled_moe_audit_writes_nothing(tmp_path):
    policy = json.loads((Path(dispatch.__file__).parents[1] / "policy/moe.json").read_text())
    dispatch.Dispatch(policy).mark_installed(123)
    assert list(tmp_path.iterdir()) == []
