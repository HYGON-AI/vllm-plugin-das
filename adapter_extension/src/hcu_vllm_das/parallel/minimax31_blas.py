# SPDX-License-Identifier: Apache-2.0
"""Build a private gfx938 hipBLASLt library for MiniMax W8A8.

The audited DTK 26.10 code object contains TN I8BS channelwise kernels
for multiple operand orientations. Change selected epilogues while preserving
the number or width of instructions, branches, register count or metadata.
Both the input and the resulting image are pinned. No system file is modified.
"""
import fcntl
from functools import cache
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

LIBRARY = Path("/opt/dtk/lib/hipblaslt/library_gfx938")
OBJECT = "FusedMatmulKernel_gfx938.co"
ORIGINAL = "92734413dfa2e2abb8e0bc4e717df1b3b146c7d988011d130ac5408e7056881b"
ORDERED = "6ea9ce26816324a16454d26b9b50059b1193e132eb20592018c421a2c3037405"
LIB_SHA = "678aa236b3406c7f2ab809bdebf7d9d1d85da21dfee8271c93e5a15562247b34"
ENV = "HIPBLASLT_TENSILE_LIBPATH"

# Qualified zero-workspace TN solutions for A=weights and B=tokens.
# Keep the native QKV, draft and dense Gate/Up solutions byte-identical.
# Names and IDs are paired by the pinned gfx938 library, not by ELF order.
ORDERED_KERNELS = {
    27223: "MT32x32x256_TT2_2_WG16_16_1_MFWGS256_WGM1_bias",
    27290: "MT96x64x128_TT6_4_WG16_16_1_MFWGS256_PGR3_WGM1_bias",
    27301: "MT96x96x128_TT6_6_WG16_16_1_MFWGS256_WGM1_bias",
    27278: "MT96x128x256_TT6_4_WG16_32_1_MFWGS768_SLC_WGM1_bias",
}


def _digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _mul(dst, x, y):
    # gfx938 v_pk_mul_f32 (op_sel_hi:[0,0]), VGPR operands.
    return struct.pack("<II", 0xD3954000 | dst, 0x20100 | x | (y << 9))


def _transform(data, begin, end, offset):
    """Reassociate paired vector multiplies at a fixed instruction distance."""
    changed = 0
    for pc in range(begin, end - offset - 7, 4):
        first, src = struct.unpack_from("<II", data, pc)
        if first >> 8 != 0xD39540:
            continue
        tmp, channel, token = first & 255, src & 255, (src >> 9) & 255
        other = pc + offset
        acc = data[other]
        # tmp = channel * token, then acc = tmp * acc
        if (data[pc:pc + 8] == _mul(tmp, channel, token)
                and data[other:other + 8] == _mul(acc, tmp, acc)):
            data[pc:pc + 8] = _mul(tmp, acc, token)
            data[other:other + 8] = _mul(acc, tmp, channel)
            changed += 1
    return changed


def build(path):
    data = bytearray(path.read_bytes())
    if hashlib.sha256(data).hexdigest() != ORIGINAL:
        raise RuntimeError("Unsupported gfx938 hipBLASLt code object")
    symbols = subprocess.check_output(["readelf", "--dyn-syms", "-W", str(path)], text=True)
    functions = sorted((int(a, 16), name) for a, name in re.findall(
        r"\d+:\s+([0-9a-f]+)\s+\d+\s+FUNC\s+GLOBAL\s+PROTECTED\s+7\s+(\S+)", symbols))
    selected = {f"Cijk_Alik_Bljk_I8BS_{v}_channelwise": key for key, v in ORDERED_KERNELS.items()}
    counts = []
    for (addr, name), (end, _) in zip(functions, functions[1:]):
        if name in selected:
            # The .text segment in ORIGINAL has sh_addr - sh_offset = 4096.
            offset = 32 if selected[name] == 27223 else 48
            counts.append(_transform(data, addr - 4096, end - 4096, offset))
    digest = hashlib.sha256(data).hexdigest()
    if len(counts) != len(ORDERED_KERNELS) or sum(counts) != 300 or digest != ORDERED:
        raise RuntimeError(f"Unexpected ordered BLAS image {len(counts)} {sum(counts)} {digest}")
    return data


def _check_runtime():
    if _digest(LIBRARY.parents[1] / "libhipblaslt.so.0.10") != LIB_SHA:
        raise RuntimeError("MiniMax fused BLAS requires the qualified DTK 26.10 library")


def prepare(directory):
    """Prepare once before launching the dedicated MiniMax workers."""
    _check_runtime()
    dest = Path(directory).resolve()
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    if dest == LIBRARY.resolve():
        raise ValueError("Use a private MiniMax BLAS directory")
    with (dest / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        out = dest / OBJECT
        if not out.exists():
            data = build(LIBRARY / OBJECT)
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as fp:
                fp.write(data)
            os.replace(fp.name, out)
        if out.is_symlink() or _digest(out) != ORDERED:
            raise RuntimeError("Unexpected MiniMax BLAS cache contents")
        for path in LIBRARY.iterdir():
            if path.name != OBJECT:
                link = dest / path.name
                if not link.is_symlink():
                    link.symlink_to(path)
                if link.resolve() != path.resolve():
                    raise RuntimeError(f"Unexpected hipBLASLt library entry {link}")
    return dest


@cache
def activate():
    """Set the library path before the dedicated MiniMax worker initializes Lt."""
    root = os.environ.get(ENV)
    if root:
        _check_runtime()
        if _digest(Path(root) / OBJECT) != ORDERED:
            raise RuntimeError(f"Conflicting {ENV} for the MiniMax worker")
    else:
        cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        root = str(prepare(cache_dir / "hcu_vllm_das" / ORDERED))
        os.environ[ENV] = root
    return root


@cache
def _solution(device, m, k):
    """Select a qualified zero-workspace tile for this exact shape."""
    import torch
    from lightop.minimax31_decode_lt import _library

    lib = _library(None)
    left = torch.ones(6144, device=device, dtype=torch.float32)
    right = torch.ones(m, device=device, dtype=torch.float32)
    plan = lib.create_plan(6144, m, k, left.data_ptr(), right.data_ptr(), 0)
    if not plan:
        raise RuntimeError(f"No hipBLASLt plan for M={m}, K={k}")
    try:
        eligible = {lib.solution_id(plan, i) for i in range(lib.plan_count(plan))
                    if lib.solution_workspace(plan, i) == 0}
        # Choose a tile covering the local row count with minimal padding.
        # Use the widest tile for larger projections. There is no M whitelist.
        preferred = 27223 if m <= 32 else 27290 if m <= 64 else 27301 if m <= 96 else 27278
        for solution in (preferred, 27278, 27301, 27290, 27223):
            if solution in eligible:
                return solution
    finally:
        lib.destroy_plan(plan)
    raise RuntimeError(f"No ordered hipBLASLt solution for M={m}, K={k}")


def fused_mm(q, weight, token_scales, channel_scales):
    """BLAS A is the weight and B is the activation. Store contiguous [M,N]."""
    from lightop.minimax31_decode_lt import project

    if weight.shape != (q.size(1), 6144) or weight.stride() != (1, q.size(1)):
        raise ValueError("Expected MiniMax KN weight view with N=6144")
    solution = _solution(q.device, *q.shape)
    return project(None, weight.t(), channel_scales, q, token_scales, solution)


@cache
def verify_library(device):
    """Detect an earlier initialization of stock Lt even if the path now matches."""
    import torch

    root = activate()
    q = torch.zeros((128, 8192), dtype=torch.int8, device=device)
    w = torch.zeros((6144, 8192), dtype=torch.int8, device=device)
    q[0, :4] = q.new_tensor([127, 127, 105, 66])
    w[0, :4] = w.new_tensor([127, 127, 127, 1])
    s = torch.full((128, 1), 1 / 127, device=device, dtype=torch.float32)
    t = torch.full((6144, 1), 0.0027, device=device, dtype=torch.float32)
    if fused_mm(q, w.t(), s, t)[0, 0].item() != 0.97265625:
        raise RuntimeError(f"Start a fresh worker with {ENV}={root} before initializing Lt")
    print(f"MINIMAX_FUSED_BLAS {device} {ORDERED}", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(prepare(parser.parse_args().directory))
