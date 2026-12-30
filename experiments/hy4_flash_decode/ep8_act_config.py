# SPDX-License-Identifier: Apache-2.0
"""Qualified gate widths. Each width can be disabled independently."""

import re

DEFAULT = "1536p4,8192p4,16384p8"


def selection(value):
    result = {}
    for part in value.split(","):
        m = re.fullmatch(r"(1536|8192|16384)(p|f)(2|4|8)", part)
        if not m:
            raise ValueError("Invalid EP8 activation setting")
        width = int(m[1])
        waves = int(m[3])
        if width in result or (width == 16384 and waves == 2):
            raise ValueError("Duplicate or spilling EP8 activation setting")
        result[width] = (m[2] == "p", waves)
    return result


def audit_capture(log, value, rows):
    bindings = re.findall(r"\bEP8_ACT_BOUND +(\d+) +(\S+)", log)
    hits = re.findall(r"\bEP8_ACT_CAPTURE +(\d+) +(\d+) +(\d+) +([01]) +(\d+)\b", log)
    if value is None:
        if bindings or hits:
            raise ValueError("Unrequested activation captures")
        return
    choices = selection(value)
    pids = {p for p, v in bindings if v == value}
    expected = {
        (p, str(r), str(k), str(int(precise)), str(waves))
        for p in pids
        for r in rows
        for k, (precise, waves) in choices.items()
    }
    if (
        len(pids) != 8
        or len(bindings) != 8
        or set(hits) != expected
        or len(hits) != len(expected)
    ):
        raise ValueError("Missing or inconsistent activation captures")
