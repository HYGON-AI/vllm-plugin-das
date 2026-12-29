# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual pinned FULL graph dispatch on CPU with fake managers."""

import importlib.util
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

from stage_ihc import check
from stage_score_bank import BANKS, LIMIT, PINS, RUNNER, rewrite


def trial_module(body):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trial.py"
        path.write_text(body)
        spec = importlib.util.spec_from_file_location("_trial", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def verify(root):
    check(root, {name: PINS[name] for name in (RUNNER, BANKS)})
    _, code = rewrite((root / RUNNER).read_text(), (root / BANKS).read_text())
    env = trial_module(code)
    full = object()

    def manager(label):
        return NS(
            pool=object(),
            _capture_descs={full: [4, 16]},
            dispatch=lambda mode: NS(cg_mode=mode),
            run_fullgraph=lambda desc: label,
        )

    banks = env.FlashFullGraphBanks(
        manager("wide"),
        manager("short"),
        [NS(group_budget=511, ratio=4, max_model_len=327680)],
        2048,
        full,
        short_pool_factory=object,
        scoring_banks=[(LIMIT, manager("middle"))],
    )
    banks._d_seen.update(("short", "middle", "wide"))
    checks = 0

    def run(expected, mode=full):
        nonlocal checks
        desc = banks.dispatch(mode)
        if banks.run_fullgraph(desc) != expected:
            raise AssertionError(expected)
        checks += 1

    for limits, expected in (
        ([2044], "short"),
        ([2045], "middle"),
        ([103680 + 848], "middle"),
        ([LIMIT - 4], "middle"),
        ([LIMIT - 3], "wide"),
        ([103680 + 848, 306688 + 524], "wide"),
        ([306688 + 524], "wide"),
        ([], "wide"),
        ([0], "wide"),
        ([True], "wide"),
        ([3.5], "wide"),
    ):
        banks.set_request_limits(limits, 4)
        run(expected)
        banks.use_wide_bank()
        run("wide")
    banks.set_request_limits([103680 + 848], 4)
    run("wide", object())
    print("passed", checks, "dispatch boundary checks")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(strict=True))
