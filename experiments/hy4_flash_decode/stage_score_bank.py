# SPDX-License-Identifier: Apache-2.0
"""TP4 trial using a second long-context IndexPool scoring width under APC."""

import argparse
import hashlib
import shutil
from pathlib import Path

from stage_ihc import ROOT, check
from stage_rope import PINS as WINDOW

LIMIT = 131072
RUNNER = "fullgraph_runner.py"
BANKS = "fullgraph_banks.py"
PINS = {
    **WINDOW,
    RUNNER: "7324c87d0a082c1a7289662e2361b3305bbf95120c790e98f00262b0cd8362b6",
    BANKS: "a15458f08dc583fc76a10cb588042e83f6da642b4acf8f17f95e0b0a9d33179c",
    "quantization.py": "951b97ca91b9868871bdc9586f9de12ad1f784a228e9fcae31a100de713de040",
    "model.py": "d4ddf0c8304a06a7032980669c41324407c93461c0d1d956cbbc793d77d47423",
}

GUARD = """
def _d_text_bank(cfg, *, breakable):
    # Reuse the staged text-APC admission. Do not relax quantization or change
    # the global Flash runner predicate for other consumers.
    if breakable or (getattr(cfg, "additional_config", None) or {}).get(
            "hy4_flash_text_apc_trial") is not True:
        return False
    from .quantization import _admits_image_prefix_graph
    spec = cfg.speculative_config
    mm = cfg.model_config.multimodal_config
    return (
        cfg.parallel_config.tensor_parallel_size == 4
        and cfg.model_config.max_model_len == 327680
        and mm is not None and mm.language_model_only is True
        and cfg.kv_transfer_config is None and spec is not None
        and spec.num_speculative_tokens == 3
        and spec.draft_sample_method == "probabilistic"
        and _admits_image_prefix_graph(cfg, breakable=False)
    )

"""

LOG = """
        if self._scoring_banks:
            label = "wide"
            if self._selected is self._short:
                label = "short"
            elif self._selected is self._scoring_banks[0][1]:
                label = "middle"
            if label not in self._d_seen:
                self._d_seen.add(label)
                from vllm.logger import init_logger
                init_logger(__name__).info(
                    "HY4 decode IndexPool bank=%s request_limit=%s middle_limit=%d",
                    label, self._request_bound, self._scoring_banks[0][0],
                )"""


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError("Review bank anchor " + old)
    return src.replace(old, new)


def rewrite(runner, banks):
    guard = "def middle_scoring_enabled(cfg, device):"
    runner = once(runner, guard, GUARD + guard)
    for arg in ("False", "is_breakable_cudagraph_enabled()"):
        predicate = f"is_qualified_config(cfg, breakable={arg})"
        old = "if not " + predicate + ":"
        runner = once(
            runner, old, f"if not ({predicate} or _d_text_bank(cfg, breakable={arg})):"
        )
    # Change the middle width only for the new text trial. The unpruned
    # short bank and the max-model-length graph retain their original widths.
    anchor = '                if not hasattr(self, "_hcu_middle_scoring_enabled"):'
    before, sep, after = runner.partition(anchor)
    if not sep or after.count("_MIDDLE_SCORING_BOUND") != 3:
        raise ValueError("Review bank capture")
    runner = (
        before
        + f"                score_limit = {LIMIT} if _d_text_bank(self.vllm_config, breakable=False) else _MIDDLE_SCORING_BOUND\n"
        + sep
        + after.replace("_MIDDLE_SCORING_BOUND", "score_limit")
    )
    banks = once(
        banks,
        "        self._scoring_banks = tuple(normalized)",
        "        self._scoring_banks = tuple(normalized)\n        self._d_seen = set()",
    )
    site = "        return self._selected.run_fullgraph(descriptor)"
    banks = once(banks, site, LOG + "\n" + site)
    for name, body in ((RUNNER, runner), (BANKS, banks)):
        compile(body, name, "exec")
    return runner, banks


def stage(src, dst):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Choose a fresh sibling directory")
    check(src / ROOT, PINS)
    body = rewrite(*((src / ROOT / file).read_text() for file in (RUNNER, BANKS)))
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    for name, text in zip((RUNNER, BANKS), body, strict=True):
        (dst / ROOT / name).write_text(text)
        print(name, hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    stage(args.src, args.dst)
