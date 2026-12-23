# SPDX-License-Identifier: Apache-2.0
"""DTK 1222 MLS table codec. Keep all unrelated sections byte-for-byte intact."""

from __future__ import annotations

from array import array
from collections import defaultdict
from itertools import product
from pathlib import Path

from .policy import Profile

CUSTOM = ("GemmGeneralityAdd_MLS.dat", "GemmGeneralityAdd_SolutionName_MLS.txt")
INFER = ("GemmGenerality_AI_MLS.dat", "GemmGenerality_SolutionName_AI_MLS.txt")
GRID = "GemmGenerality_MLS.dat"
SECTIONS = tuple(
    product(
        (
            "sgemm",
            "hpa",
            "dgemm",
            "bf16",
            "int8",
            "bss",
            "cgemm",
            "zgemm",
            "f8ss",
            "b8ss",
            "tf32",
        ),
        ("NN", "NT", "TN", "TT", "NC", "CN"),
    )
)
AI_SECTIONS = tuple(product(("hpa", "bf16", "int8", "f8ss", "b8ss"), ("NN", "TN")))


class Reader:
    def __init__(self, path):
        self.data = array("i", path.read_bytes())
        self.pos = 0

    def take(self, size):
        begin = self.pos
        self.pos += size
        if size < 0 or self.pos > len(self.data):
            raise ValueError("Invalid MLS table size")
        return self.data[begin : self.pos]

    def done(self):
        if self.pos != len(self.data):
            raise ValueError("Unsupported MLS section count")


def grid_hits(path, queries):
    """General tables use a shared axis for M and N, plus K and batch axes."""
    hits = set()
    reader = Reader(path)
    for section in SECTIONS:
        for batched in (False, True):
            count, _ = reader.take(2)
            if count == -1:
                continue
            mn, nk, nb = reader.take(3)
            if count != mn * mn * nk * nb:
                raise ValueError("Inconsistent general GEMM grid")
            sizes, depths, batches = (set(reader.take(n)) for n in (mn, nk, nb))
            reader.take(count)
            for s in queries.get(section, ()):
                if (
                    (s.b > 1) == batched
                    and s.m in sizes
                    and s.n in sizes
                    and s.k in depths
                    and s.b in batches
                ):
                    hits.add(s)
    reader.done()
    return hits


class Tables:
    """Stream sections and rewrite only touched ones. Offsets are section-local."""

    def __init__(self, root, files):
        self.reader = Reader(root / files[0])
        self.names = iter((root / files[1]).read_text(encoding="ascii").splitlines())
        self.files = files
        self.output = array("i")
        self.kernels = []

    def names_for(self, count):
        return [next(self.names) for _ in range(count)]

    def write(self, dest):
        self.reader.done()
        if next(self.names, None) is not None:
            raise ValueError("Unused MLS kernel names")
        (dest / self.files[0]).write_bytes(self.output.tobytes())
        (dest / self.files[1]).write_text(
            "".join(k + "\n" for k in self.kernels), encoding="ascii"
        )

    def inference(self, queries, profile):
        hits = set()
        for section in AI_SECTIONS:
            count, num_names = self.reader.take(2)
            if count == -1:
                self.output.extend((-1, 0))
                continue
            rows, cols = self.reader.take(2)
            if rows * cols != count:
                raise ValueError("Inconsistent inference table")
            pairs, ns, ids = (self.reader.take(n) for n in (2 * rows, cols, count))
            names = self.names_for(num_names)
            row = {pair: i for i, pair in enumerate(zip(pairs[::2], pairs[1::2]))}
            col = {n: i for i, n in enumerate(ns)}
            for s in sorted(queries.get(section, ())):
                if s.b != 1 or (s.m, s.k) not in row or s.n not in col:
                    continue
                hits.add(s)
                if s in profile.exact:
                    kernel = profile.exact[s]
                    if kernel not in names:
                        names.append(kernel)
                    ids[row[s.m, s.k] * cols + col[s.n]] = names.index(kernel)
            self.output.extend((count, len(names), rows, cols))
            self.output.extend(pairs)
            self.output.extend(ns)
            self.output.extend(ids)
            self.kernels.extend(names)
        return hits

    def custom(self, queries, profile, ai, grid):
        decisions = {}
        for section in SECTIONS:
            # Both batch partitions share one name index, stored in the second header.
            begin = self.reader.pos
            parts = []
            for _ in range(2):
                count, num_names = self.reader.take(2)
                parts.append([self.reader.take(max(0, count)) for _ in range(5)])
            names = self.names_for(num_names)
            if section not in queries:
                self.output.extend(self.reader.data[begin : self.reader.pos])
                self.kernels.extend(names)
                continue
            entries = {
                (m, n, k, b): names[i] for part in parts for m, n, k, b, i in zip(*part)
            }
            if len(entries) != sum(len(p[0]) for p in parts):
                raise ValueError("Duplicate DTK custom records")
            changed = False
            for shape in sorted(queries[section]):
                found = shape.key in entries
                choice = profile.select(shape, found or shape in ai or shape in grid)
                decisions[shape] = choice
                # P1 replaces both copies when the same key exists in both tables.
                if choice.kernel and (found or shape not in ai):
                    changed |= entries.get(shape.key) != choice.kernel
                    entries[shape.key] = choice.kernel
            if not changed:
                self.output.extend(self.reader.data[begin : self.reader.pos])
                self.kernels.extend(names)
                continue
            names = sorted(set(entries.values()))
            indices = {k: i for i, k in enumerate(names)}
            self.kernels.extend(names)
            for batched in (False, True):
                keys = sorted(k for k in entries if (k[3] > 1) == batched)
                self.output.extend((len(keys) or -1, len(names) if batched else 0))
                for axis in range(4):
                    self.output.extend(k[axis] for k in keys)
                self.output.extend(indices[entries[k]] for k in keys)
        return decisions


def compile_profile(root: Path, dest: Path, profile: Profile):
    """Compile into an empty private directory, never open an installed file for writing."""
    root = root.resolve(strict=True)
    if dest.resolve().is_relative_to(root) or any(dest.iterdir()):
        raise ValueError("Use an empty destination outside the DTK tree")
    queries = defaultdict(set)
    for shape in profile.exact.keys() | profile.near.keys():
        queries[shape.section].add(shape)
    ai = set()
    if any(section in AI_SECTIONS for section in queries):
        table = Tables(root, INFER)
        ai = table.inference(queries, profile)
        if ai.intersection(profile.exact):
            table.write(dest)
    grid = grid_hits(root / GRID, queries) if profile.near else set()
    table = Tables(root, CUSTOM)
    decisions = table.custom(queries, profile, ai, grid)
    table.write(dest)
    for path in root.iterdir():
        if not (dest / path.name).exists():
            (dest / path.name).symlink_to(path)
    return decisions
