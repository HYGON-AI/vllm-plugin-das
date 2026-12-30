# SPDX-License-Identifier: Apache-2.0
"""Audit the v0.36 runner inventory on CPU without importing model packages."""
import ast
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_v036_tests import RELEASE
sys.path.insert(0, str(ROOT / "tools"))
import run_v036_ci as runner


def inventory():
    tiers = {tier: runner.test_files(tier)
             for tier in ("source", "portable", *runner.DEVICE_TIERS)}
    # Discovered by unittest, or invoked in a fresh interpreter per case.
    directory = ROOT / "tests/vllm036/layer_split_acceptance"
    tiers["layer-split-cpu"] = sorted(
        p.relative_to(ROOT).as_posix() for p in directory.glob("test_*.py"))
    tiers["public-selector"] = [runner.PUBLIC_SELECTOR_TEST]
    return tiers


def verify(root, tiers):
    covered = set()
    functions = {}
    for tier, entries in tiers.items():
        if not entries or len(entries) != len(set(entries)):
            raise ValueError(f"Empty tier or duplicate selector: {tier}")
        for entry in entries:
            name, separator, function = entry.partition("::")
            path = root / name
            if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Missing or external test in {tier}: {name}")
            if separator:
                # The runner selects top-level functions. Do not import device
                # modules or accept a same-named method after a test is moved.
                if path not in functions:
                    tree = ast.parse(path.read_bytes(), filename=str(path))
                    functions[path] = {
                        node.name for node in tree.body
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    }
                if function not in functions[path]:
                    raise ValueError(f"Missing top-level test in {tier}: {entry}")
            if tier not in runner.QUALIFICATION:
                covered.add(name)
    discovered = {p.relative_to(root).as_posix()
                  for p in (root / "tests/vllm036").rglob("test_*.py")}
    if discovered - covered:
        raise ValueError(f"Unregistered v0.36 tests: {sorted(discovered - covered)}")


def main(selection):
    tiers = inventory()
    verify(ROOT, tiers)
    jobs = [job["id"] for job in selection["jobs"]]
    if selection["release"] != RELEASE or (
        selection["changed_paths"] and not selection["docs_only"] and not jobs
    ):
        raise ValueError("Expected v0.36 selection for executable changes")
    print("## v0.36 PR selection")
    print("Selected jobs", ", ".join(jobs) or "none")
    print("\nThis inventory does not certify device execution. "
          "Optional inputs and runner authorization are checked separately.")
    print("\n| Tier | Registered selectors |\n|---|---:|")
    for tier, entries in tiers.items():
        print(f"| {tier} | {len(entries)} |")


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
