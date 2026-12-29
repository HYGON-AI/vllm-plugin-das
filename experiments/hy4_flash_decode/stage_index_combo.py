# SPDX-License-Identifier: Apache-2.0
"""Stage packed IndexPool write and score preparation on the TP4 rotation tree."""

import argparse
from pathlib import Path

import stage_score_pack as score


def stage(src, dst):
    score.stage(src, dst, packed_write=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    a = p.parse_args()
    stage(a.src, a.dst)
