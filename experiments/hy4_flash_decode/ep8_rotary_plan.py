# SPDX-License-Identifier: Apache-2.0
"""Keep head-count-specific settings and verify decode graph coverage."""

import re

DEFAULT = "8x2,16x2"
CHOICES = ((4, 1), (8, 1), (8, 2), (16, 2), (16, 4), (32, 4))


def parse(spec):
    if not isinstance(spec, str) or not re.fullmatch(
        r"(?:4|8|16|32)x[124],(?:4|8|16|32)x[124]", spec
    ):
        raise ValueError("Expected tile and wave count for both H32 and H64")
    plans = dict(
        zip((32, 64), (tuple(map(int, item.split("x"))) for item in spec.split(",")))
    )
    if not all(v in CHOICES for v in plans.values()):
        raise ValueError("Unknown tile or wave count")
    return plans


def audit(text, spec, rows):
    matches = {
        tuple(map(int, m))
        for m in re.findall(
            r"\bEP8_ROTARY_CAPTURE +(\d+) +(\d+) +(\d+) +(\d+) +(\d+)\b", text
        )
    }
    if spec is None:
        if matches:
            raise ValueError("Unexpected Q/K rotary capture")
        return
    plans = parse(spec)
    pids = {m[0] for m in matches}
    expected = {
        (p, n, h, b, w) for p in pids for n in rows for h, (b, w) in plans.items()
    }
    if (
        len(pids) != 8
        or not expected <= matches
        or any((b, w) != plans.get(h) or not 1 <= n <= 128 for _, n, h, b, w in matches)
    ):
        raise ValueError("Incomplete target rotary capture")
