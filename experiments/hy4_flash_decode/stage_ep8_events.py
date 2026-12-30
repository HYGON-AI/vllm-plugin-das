# SPDX-License-Identifier: Apache-2.0
"""Build a separate unscored EP8 latency probe from an exact qualified plugin."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from stage_d8_peer import LIB, ROOT, change, checked
from stage_ep8_live import LAUNCH
from stage_mega98 import BINARY

BASES = {
    "sm98": (
        "ts98",
        "48409f0a2bbf542358be37cb0c2fa125ea2e2e45e009c9dd83d539eae93c097b",
    ),
    "lr98": (
        "tl98",
        "cdab357e06cf2ea49202d2cb74f96e1041aefb696e53f14f07f97f6b5bf777bc",
    ),
}
LAUNCHERS = {
    "sm98ops": (
        LAUNCH["sm98ops"],
        "b7e6e158ed1447694acf55f6079a1e0093052a6e2a8f191cbf4472d28df6b75e",
    ),
    "sm98longops": (
        LAUNCH["sm98longops"],
        "72e852ccb8128da9f4ccb2fdcb234eb92fb50a10875ed82e4cd8268f68520759",
    ),
    "lr98ops": (
        "65cc5e9d15bf46861098f47906acc3c86e625cdfd60821a3d453b3e5baea18dd",
        "d66c9bf7c1ee6009bac0f112212f40ba1d69ad9a672cb075de28b6af65a3721e",
    ),
    "lr98longops": (
        "578138e9ae9055af5d94fc56272132198ee06844b0f6fdd1ddc8e702d2cba522",
        "1cc4d56799e3668bd601ed7f8245255da62f6b665f79e59fe5b53d0614d387e5",
    ),
}


def patch_phase(source):
    at = "    @wraps(native_execute)"
    return change(
        source,
        at,
        """    if not graph or os.environ.get("HY4_EP8_SAMPLE_EVENTS")!="1":
        raise RuntimeError("Diagnostic runner requires explicit marker and graph")
    from .ep8_stage_events import install
    native_execute = install(runner, native_execute)

"""
        + at,
    )


def patch_cli(source):
    at = '    if args.profile:\n        env["HIP_GRAPH_ACCUMULATE_DISPATCH"]="0"'
    return change(
        source,
        at,
        '''    if args.profile or getattr(args,"ep8_count",False):
        raise ValueError("Keep stage diagnostics separate from traces and calibration")
    env["HY4_EP8_SAMPLE_EVENTS"]="1"''',
    )


def stage(work, base):
    source = work / base
    dest, pin = BASES[base]
    checked(source / LIB, BINARY)
    name = "deepep1536_phase.py"
    module = "ep8_stage_events.py"
    phase = patch_phase(checked(source / ROOT / name, pin).decode())
    timer = Path(__file__).with_name(module).read_text()
    compile(phase, name, "exec")
    compile(timer, module, "exec")
    files = {}
    for old, (cli, launcher) in LAUNCHERS.items():
        if not old.startswith(base):
            continue
        new = old.replace(base, dest)
        before = old + "_candidate.py"
        after = new + "_candidate.py"
        files[after] = patch_cli(checked(work / before, cli).decode())
        compile(files[after], after, "exec")
        shell = checked(work / ("go" + old + ".sh"), launcher).decode()
        shell = change(shell, "$PWD/" + base, "$PWD/" + dest)
        files["go" + new + ".sh"] = change(shell, " " + before + " ", " " + after + " ")
    for key in [dest, *files]:
        if (work / key).exists() or (work / key).is_symlink():
            raise FileExistsError(key)
    with TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp) / dest
        shutil.copytree(
            source,
            root,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "triton_tmp_dir"),
        )
        (root / ROOT / name).write_text(phase)
        with (root / ROOT / module).open("x") as f:
            f.write(timer)
        checked(root / LIB, BINARY)
        for key, data in files.items():
            (root.parent / key).write_text(data)
        for key in [dest, *files]:
            (root.parent / key).rename(work / key)
    print("EP8 stage event probe only", work / dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", choices=BASES)
    stage(Path.cwd(), p.parse_args().base)
