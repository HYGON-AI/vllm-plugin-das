# SPDX-License-Identifier: Apache-2.0
"""Reproduce the isolated EP8 diagnostic without changing pdbench or real sampling."""

import hashlib
import sys
from pathlib import Path

from stage_d5_synthetic import render
from stage_d8_peer import change

PINS = {
    "ep60_candidate.py": "8ab49ec1e4167ab1c63bbb6cacef4d2bc24e912c46e9f462708feda8d376ef90",
    "ep60_replay_big.py": "7b5305c43e4ccb91c1c5a926e87689678b0742b2f40a8e88f8aa7f213cdb3f3b",
    "god8peer60.sh": "29fec2f79d8c5ade678920e06af7a544ced3bee60b0d0007e32bdaf344d8ba33",
}


def stage(work):
    launcher = render("candidate.py", (work / "candidate.py").read_bytes())
    replay = render("replay_big.py", (work / "replay_big.py").read_bytes())
    outputs = {
        "ep60_candidate.py": change(
            change(launcher, "(4,1,False,5,", "(1,8,True,5,"),
            "Only TP4",
            "Only DP8+EP8",
        ),
        "ep60_replay_big.py": change(
            replay, "(tp,dp)==(4,1)", '(tp,dp)==(1,8) and trial["ep"]==8'
        ),
        "god8peer60.sh": change(
            (work / "god8peer.sh").read_text(), " candidate.py", " ep60_candidate.py"
        ),
    }
    for name, code in outputs.items():
        if hashlib.sha256(code.encode()).hexdigest() != PINS[name]:
            raise ValueError(name)
        if name.endswith(".py"):
            compile(code, name, "exec")
        if (work / name).exists() or (work / name).is_symlink():
            raise FileExistsError(name)
    for name, code in outputs.items():
        (work / name).write_text(code)


if __name__ == "__main__":
    stage(Path(sys.argv[1]).resolve())
