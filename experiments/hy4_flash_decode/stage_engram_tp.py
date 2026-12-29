# SPDX-License-Identifier: Apache-2.0
"""Stage an isolated HY4 Flash TP Engram projection communication experiment."""

import hashlib
import shutil
import sys
from pathlib import Path

REL = Path("hcu_vllm_das/models/hy_v4_flash/engram.py")
PIN = "8d2bfeceea6a4aca1cc53e7cf8f7e7dd7ad592a7c764cbeeb381ff2fb5661224"
KEYS = """        gates = []
        for channel in range(self.hc_mult):
            key = self.key_projs[channel](x)
            if local.tp_size > 1:
                key = tensor_model_parallel_all_reduce(key)
"""
VALUE = """        value = self.value_proj(x)
        if local.tp_size > 1:
            value = tensor_model_parallel_all_reduce(value)
"""
PACK = """        # Keep the original local GEMMs and rank-zero biases. Leading
        # channel dimension gives contiguous (tokens, hidden) slices.
        if local.tp_size not in (2, 4) or self.hc_mult != 4:
            raise ValueError("Experimental HY4 Engram requires TP2/4 and hc_mult=4")
        packed = torch.cat([proj(x) for proj in self.key_projs] + [self.value_proj(x)], dim=0)
        projected = tensor_model_parallel_all_reduce(packed).view(
            self.hc_mult + 1, x.shape[0], self.hidden_size
        )
        gates = []
        for channel in range(self.hc_mult):
            key = projected[channel]
"""


def convert(raw):
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Requalify Engram source")
    body = raw.decode()
    if body.count(KEYS) != 1 or body.count(VALUE) != 1:
        raise ValueError("Expected one set of Engram projections")
    body = body.replace(KEYS, PACK).replace(
        VALUE, "        value = projected[self.hc_mult]\n"
    )
    compile(body, str(REL), "exec")
    return body


def stage(src, dst):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents or (src / REL).resolve() != src / REL:
        raise ValueError("Use a fresh sibling directory and regular source")
    body = convert((src / REL).read_bytes())
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    (dst / REL).write_text(body)
    print(hashlib.sha256((dst / REL).read_bytes()).hexdigest())


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
