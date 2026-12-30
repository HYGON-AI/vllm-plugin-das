# SPDX-License-Identifier: Apache-2.0
"""EP8 full graph H16 scoring experiment with long-sequence fallback."""

import argparse
from pathlib import Path

from ep8_variant import create
from stage_d8_peer import change
from stage_ep8_events import BASES

INDEX = "2a5494156167bd7b109a695a7108f762cefe24ac8948b379bf3b16194223e424"
DP = "c81325327fd5da180b2cd5f12c99b3c36b95315ecd45edf63792cae580bfbdb1"


def rewrite_index(code):
    marker = "            bound = scoring_max_seq_len(self, self.max_model_len)"
    return change(
        code,
        marker,
        marker
        + """
            if (self.max_model_len != 262144 or bound != self.max_model_len
                    or os.environ.get("HY4_EP8_SCORE_CAP")!="131072"):
                raise RuntimeError("Expected a plain 256K EP8 H16 graph")
            from .ep8_score_guard import CAP
            bound=CAP""",
    )


def rewrite_dp(code):
    marker = "    execute = bind(native_execute.__func__, {'dispatch_cg_and_sync_dp': dispatch})"
    code = change(
        code,
        marker,
        """    from vllm.config import CUDAGraphMode
    from .ep8_score_guard import guarded
    dispatch=guarded(runner,dispatch,CUDAGraphMode.FULL)
"""
        + marker,
    )
    return change(
        code,
        "        return native_execute, None",
        "        raise RuntimeError('EP8 score experiment requires active metadata transport')",
    )


def rewrite_phase(code):
    mark = "        native_execute = compose(runner, native_execute, config)"
    return change(
        code,
        mark,
        mark
        + """
    if not graph or os.environ.get("HY4_EP8_SCORE_CAP")!="131072" or "gather_batch_req_state" not in vars(runner):
        raise RuntimeError("EP8 H16 needs the per-step request budget guard")""",
    )


def cli(code):
    anchor = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
    return change(code, anchor, '    env["HY4_EP8_SCORE_CAP"]="131072"\n' + anchor)


def modifications(base):
    return {
        "compressed_indexer.py": (INDEX, rewrite_index),
        "flash_dp_metadata.py": (DP, rewrite_dp),
        "deepep1536_phase.py": (BASES[base][1], rewrite_phase),
    }


def extensions():
    return {
        "ep8_score_guard.py": Path(__file__).with_name("ep8_score_guard.py").read_text()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", choices=BASES)
    a = p.parse_args()
    print(
        create(
            Path.cwd(),
            a.base,
            {"sm98": "bs98", "lr98": "bl98"}[a.base],
            modifications(a.base),
            extensions(),
            cli,
            only_short=True,
        )
    )
