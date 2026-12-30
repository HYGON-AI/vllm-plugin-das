# SPDX-License-Identifier: Apache-2.0
"""CPU voting only for the shared-memory variant."""

from pathlib import Path

from stage_d8_peer import change

BASE = "c81325327fd5da180b2cd5f12c99b3c36b95315ecd45edf63792cae580bfbdb1"


def patch(code):
    key = "    dispatch = bind(utils.dispatch_cg_and_sync_dp,"
    return change(
        code,
        key,
        "    from .ep8_vote import build as build_vote\n    sync = build_vote(sync,utils,proxy)\n"
        + key,
    )


def cli(src):
    key = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
    return change(src, key, '    env["HY4_EP8_CPU_VOTE"]="1"\n' + key)


def modifications(_):
    return {"flash_dp_metadata.py": (BASE, patch)}


def extensions():
    f = Path(__file__).with_name("ep8_vote.py")
    return {f.name: f.read_text()}
