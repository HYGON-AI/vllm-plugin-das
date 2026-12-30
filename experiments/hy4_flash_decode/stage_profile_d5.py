# SPDX-License-Identifier: Apache-2.0
"""Stage a dedicated profile launcher for existing TP4 synthetic DFly5 trials."""

import argparse
from pathlib import Path

from stage_d8_peer import change, checked

LAUNCH = {
    "ar6q_candidate.py": "daaf9cc7ce049d8dac7768c83f19c1b89fc88f662affe8646678ff3db6a2fc5e",
    "tpq1m_candidate.py": "85caf2b0d8c40a432112cb7aea1fd16fce7d0dbde6c9a4bfee6a893f1fd53bda",
}


def adapt(body):
    if "HIP_GRAPH_ACCUMULATE_DISPATCH" in body:
        raise ValueError("Profile support already present")
    return change(
        body,
        "    if args.profile:\n        argv.extend(",
        '    if args.profile:\n        env["HIP_GRAPH_ACCUMULATE_DISPATCH"] = "0"\n        argv.extend(',
    )


def stage(root, name):
    if not name.isalnum() or not (root / name).is_dir():
        raise ValueError(name)
    before = (root / f"go{name}.sh").read_text()
    (candidate,) = [k for k in LAUNCH if k in before]
    code = adapt(checked(root / candidate, LAUNCH[candidate]).decode())
    runner = root / f"{name}_trace_d5.py"
    script = root / f"go{name}_trace.sh"
    if runner.exists() or script.exists():
        raise FileExistsError(name)
    compile(code, str(runner), "exec")
    new = change(before, candidate, runner.name + " --profile")
    with runner.open("x") as fh:
        fh.write(code)
    with script.open("x") as fh:
        fh.write(new)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    stage(Path.cwd(), p.parse_args().source)
