# SPDX-License-Identifier: Apache-2.0
"""Use the qualified shared-metadata EP8 source for the 1M DFly5 replay."""

import argparse
from pathlib import Path

from stage_d8_peer import change, checked
from stage_mega94 import LIB, NEW

CANDIDATE = "96eaeda719fbf9e469c494f4d8a0737fba588cb544b730e14c5aaa75bb751fe5"
SHELL = "9f2cf951c656b85fadbb6f97982b0a40b6c0354437ea107ff1a28c3e8d44f124"


def adapt(code):
    result = change(
        code,
        '"synthetic_acceptance_length": 4.4575,',
        '"synthetic_acceptance_length": 4.042,',
    )
    return change(
        result,
        '"--max-model-len",\n        "262144",',
        '"--max-model-len",\n        "327680",',
    )


def enable(code):
    # compose() requires the adapter master switch in addition to the two
    # metadata switches. Never enable it implicitly in the reference runner.
    anchor = 'env.update(HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY="1",HY41_D8_LOCAL_SUM="1",HCU_HY4_FLASH_DP_METADATA_SHM="1")'
    if "VLLM_HCU_USE_CUSTOM_OPS" in code:
        raise ValueError("Preexisting master setting")
    return change(code, anchor, anchor[:-1] + ',VLLM_HCU_USE_CUSTOM_OPS="1")')


def stage(root, *, bucket="1m", master=False):
    if bucket not in ("256k", "1m") or (bucket == "256k" and not master):
        raise ValueError("Use original 256K runner for reference")
    checked(root / "sm94" / LIB, NEW)
    tag = "sm94" + ("long" if bucket == "1m" else "") + ("ops" if master else "")
    runner = root / (tag + "_candidate.py" if master else "sm94_long.py")
    launcher = root / ("go" + tag + ".sh")
    if any(k.exists() or k.is_symlink() for k in (runner, launcher)):
        raise FileExistsError("Archive previous launcher")
    code = checked(root / "sm94_candidate.py", CANDIDATE).decode()
    if bucket == "1m":
        code = adapt(code)
    if master:
        code = enable(code)
    sh = change(
        checked(root / "gosm94.sh", SHELL).decode(),
        " sm94_candidate.py ",
        " " + runner.name + " ",
    )
    compile(code, runner.name, "exec")
    with runner.open("x") as f:
        f.write(code)
    with launcher.open("x") as f:
        f.write(sh)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", choices=["256k", "1m"], default="1m")
    p.add_argument("--master", action="store_true")
    stage(Path.cwd(), **vars(p.parse_args()))
