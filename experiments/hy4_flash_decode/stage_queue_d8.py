# SPDX-License-Identifier: Apache-2.0
"""Isolate cache-aware admission control in a single DP8 service."""

import argparse
from pathlib import Path

from stage_d8_peer import change, checked

CANDIDATE = "dddd9ad0d81aa88edfb41f3bde8ba846a8ad41b85cc6e20a50b39373cb060013"
LAUNCH = "cb5cb0457b23aed648065c9ab50d527895069a9b02be49ae16a2bbd8ceadf3f7"


def build(work, tree, driver):
    if (
        not tree.isidentifier()
        or not driver.isidentifier()
        or tree.startswith("_")
        or driver.startswith("_")
    ):
        raise ValueError("Use simple names inside the staging directory")
    if not (work / tree).is_dir() or (work / tree).resolve().parent != work:
        raise ValueError(tree)
    code = checked(work / "d8b64_candidate.py", CANDIDATE).decode()
    launch = checked(work / "god8b64.sh", LAUNCH).decode()
    tools = Path(__file__).resolve().parent
    if tools != work / "eval/experiments/hy4_flash_decode":
        raise ValueError(
            "Copy this tool and local_route.py and serve.py to the pinned evaluation tree first"
        )
    code = change(
        code,
        '    env["HY4_REPLAY_STRIPE_NEW"]',
        """    if not (args.tp==1 and args.dp==8 and args.ep and args.dp8_engram and args.stripe_new):
        raise ValueError("Require a striped EP8 diagnostic")
    if not 0 <= args.queue_extra <= args.seqs:
        raise ValueError("Invalid route limits")
    if args.profile:
        env["HIP_GRAPH_ACCUMULATE_DISPATCH"]="0"
    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]=str(args.queue_extra)
    env["HY4_REPLAY_STRIPE_NEW"]""",
    )
    code = change(
        code,
        '    p.add_argument("--start"',
        '''    p.add_argument("--queue-extra",type=int,default=0)
    p.add_argument("--start"''',
    )
    code = change(
        code,
        'str(Path(__file__).with_name("serve.py"))',
        'str(Path(__file__).parent/"eval/experiments/hy4_flash_decode/serve.py")',
    )
    code = change(
        code,
        '                "files": files,',
        """                "files": files,
                "replay_sources": {
                    n:hashlib.sha256((Path(__file__).resolve().parent/"eval/experiments/hy4_flash_decode"/n).read_bytes()).hexdigest()
                    for n in ("local_route.py","serve.py")
                },""",
    )
    launch = change(launch, "$PWD/d8tuned", "$PWD/" + tree)
    launch = change(launch, " d8b64_candidate.py ", " " + driver + "_candidate.py ")
    cli = work / (driver + "_candidate.py")
    cmd = work / ("go" + driver + ".sh")
    compile(code, str(cli), "exec")
    if any(p.exists() or p.is_symlink() for p in (cli, cmd)):
        raise FileExistsError(driver)
    with cli.open("x") as out:
        out.write(code)
    with cmd.open("x") as out:
        out.write(launch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("tree")
    parser.add_argument("driver")
    args = parser.parse_args()
    build(args.work.resolve(), args.tree, args.driver)
