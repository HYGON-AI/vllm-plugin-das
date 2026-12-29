# SPDX-License-Identifier: Apache-2.0
"""Resolve a finite set of verified shapes once, before starting vLLM."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

TARGET = "gfx946-96cu-dtk1222"
BUILTIN = Path(__file__).with_name("gfx946_1222.json")
TYPES = {"bf16": "BBH", "hpa": "HBH", "int8": "I8II_BH", "f8ss": "F8SS_BH"}
LAYOUTS = {"NN": "Ailk_Bljk", "NT": "Ailk_Bjlk", "TN": "Alik_Bljk"}


def dimension(n: int) -> int:
    if type(n) is not int or not 0 < n < 2**31:
        raise ValueError(f"Invalid GEMM dimension {n!r}")
    return n


@dataclass(frozen=True, order=True)
class Shape:
    dtype: str
    layout: str
    m: int
    n: int
    k: int
    b: int = 1

    def __post_init__(self):
        if self.dtype not in TYPES or self.layout not in LAYOUTS:
            raise ValueError(f"Unsupported DTK section {self.dtype}/{self.layout}")
        for v in self.key:
            dimension(v)

    @property
    def key(self):
        return self.m, self.n, self.k, self.b

    @property
    def section(self):
        return self.dtype, self.layout

    @property
    def x(self):
        return self.m if self.layout == "NT" else self.n

    @property
    def kernel_prefix(self):
        return f"Cijk_{LAYOUTS[self.layout]}_{TYPES[self.dtype]}_"

    def at(self, x):
        return replace(self, m=x) if self.layout == "NT" else replace(self, n=x)


@dataclass(frozen=True)
class Choice:
    priority: str
    kernel: str | None = None
    anchor: int | None = None


class Profile:
    """P0 is enforced by the launcher before any file access."""

    def __init__(self, data):
        if data["target"] != TARGET or set(data) != {"target", "entries"}:
            raise ValueError("Unexpected GEMM profile format or target")
        self.exact: dict[Shape, str] = {}
        self.near: dict[Shape, Shape] = {}
        for item in data["entries"]:
            row = dict(item)
            if row.pop("verified") is not True:
                continue
            kernel = row.pop("kernel")
            band = row.pop("segment", None)
            shape = Shape(**row)
            if not kernel.startswith(shape.kernel_prefix) or not re.fullmatch(
                r"\w+", kernel, re.ASCII
            ):
                raise ValueError(f"Kernel incompatible with {shape}")
            if self.exact.setdefault(shape, kernel) != kernel:
                raise ValueError(f"Conflicting exact results for {shape}")
            if band is not None and band["verified"] is True:
                self._expand(shape, band)

    @classmethod
    def read(cls, path: Path):
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def _expand(self, anchor, band):
        # A band's verification covers only its specified arithmetic progression.
        if set(band) - {"points"} != {"first", "last", "step", "verified"}:
            raise ValueError("Invalid verified segment")
        lo, hi, step = (dimension(band[k]) for k in ("first", "last", "step"))
        if not lo <= anchor.x <= hi or (anchor.x - lo) % step or (hi - lo) % step:
            raise ValueError("Anchor and endpoints must be aligned within the segment")
        if (hi - lo) // step >= 131072:
            raise ValueError("Segment too large for a private DTK table")
        # A sampled band can have holes (DTK exact hits, rejected or untested M).
        # Expand only the points that passed replay, never interpolate over a hole.
        points = range(lo, hi + 1, step)
        if "points" in band:
            xs = band["points"]
            if (
                not isinstance(xs, list)
                or not xs
                or any(dimension(x) not in points for x in xs)
                or len(xs) != len(set(xs))
            ):
                raise ValueError("Invalid verified points in segment")
            points = xs
        for x in points:
            key = anchor.at(x)
            other = self.near.get(key)
            if other is None or (abs(x - anchor.x), anchor.x) < (
                abs(x - other.x),
                other.x,
            ):
                self.near[key] = anchor

    def select(self, shape: Shape, stock_exact: bool) -> Choice:
        if shape in self.exact:
            return Choice("P1", self.exact[shape], shape.x)
        if stock_exact:
            return Choice("P2")
        if shape in self.near:
            src = self.near[shape]
            return Choice("P3", self.exact[src], src.x)
        return Choice("P4")
