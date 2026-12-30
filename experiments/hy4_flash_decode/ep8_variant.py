# SPDX-License-Identifier: Apache-2.0
"""Create an isolated EP8 candidate from one of two qualified plugins."""

import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from stage_d8_peer import LIB, ROOT, change, checked
from stage_ep8_events import LAUNCHERS
from stage_mega98 import BINARY


def create(work, base, dest, patches, extra, config, *, only_short=False):
    if base not in ("lr98", "sm98") or not re.fullmatch("[a-z][a-z0-9]{2,15}", dest):
        raise ValueError("Check EP8 source and destination")
    source = work / base
    checked(source / LIB, BINARY)
    modules = {}
    for name, (sha, fn) in patches.items():
        modules[name] = fn(checked(source / ROOT / name, sha).decode())
    for name, code in extra.items():
        path = source / ROOT / name
        if name in modules or path.exists() or path.is_symlink():
            raise FileExistsError(name)
        modules[name] = code
    for name, code in modules.items():
        if not re.fullmatch(r"[a-z0-9_]+\.py", name):
            raise ValueError(name)
        compile(code, name, "exec")
    scripts = {}
    for old, (cli, sha) in LAUNCHERS.items():
        if not old.startswith(base) or (only_short and "long" in old):
            continue
        new = old.replace(base, dest)
        before = old + "_candidate.py"
        after = new + "_candidate.py"
        scripts[after] = config(checked(work / before, cli).decode())
        compile(scripts[after], after, "exec")
        shell = checked(work / ("go" + old + ".sh"), sha).decode()
        shell = change(shell, "$PWD/" + base, "$PWD/" + dest)
        scripts["go" + new + ".sh"] = change(
            shell, " " + before + " ", " " + after + " "
        )
    for key in [dest, *scripts]:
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
        for name, code in modules.items():
            path = root / ROOT / name
            if path.resolve() != path:
                raise ValueError(name)
            path.write_text(code)
        checked(root / LIB, BINARY)
        for key, data in scripts.items():
            (root.parent / key).write_text(data)
        for key in [dest, *scripts]:
            (root.parent / key).rename(work / key)
    return work / dest
