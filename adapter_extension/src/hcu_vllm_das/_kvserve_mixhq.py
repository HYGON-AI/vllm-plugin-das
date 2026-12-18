# SPDX-License-Identifier: Apache-2.0
"""Batched gfx936 KVServe codec. Each call processes up to 16 slabs."""

import ctypes
import os
from array import array
from pathlib import Path

import torch


class MixHQ:
    capacity = 16
    size = 788480 + 11 * (1120 * 520 + 3 * 16)

    def __init__(self, device, region_size=0):
        root = os.environ.get("KVSERVE_DCU_NATIVE_DIR")
        if not root:
            raise ValueError(
                "Set KVSERVE_DCU_NATIVE_DIR to the KVServe library directory"
            )
        lib = ctypes.CDLL(str(Path(root).resolve() / "libq4.so"))
        self.launch = lib.kvserve_dense_v1 if region_size else lib.kvserve_q4_v1
        self.groups = region_size // 128
        ptr = ctypes.c_void_p
        self.launch.argtypes = [
            ctypes.POINTER(ptr),
            ctypes.POINTER(ptr),
            ctypes.c_int,
            ctypes.c_int,
            ptr,
            ptr,
        ]
        if self.groups:
            self.launch.argtypes += [ctypes.c_int]
        self.launch.restype = ctypes.c_int
        self.bad = torch.empty((), dtype=torch.int32, device=device)

    def run(self, pairs, encode, stream):
        if not pairs:
            return
        if self.groups:
            stride = 16 + self.groups * 68
            # Build the native arrays directly; avoid an intermediate Python
            # tuple and a pair of ctypes conversions for every layer and page.
            pages = array("Q")
            wires = array("Q")
            for regions, wire in pairs:
                pages.extend(regions)
                wires.extend(range(wire, wire + len(regions) * stride, stride))
            addresses = ctypes.c_void_p * len(pages)
            src = addresses.from_buffer(pages)
            dst = addresses.from_buffer(wires)
        else:
            addresses = ctypes.c_void_p * len(pairs)
            src = addresses(*(p for p, _ in pairs))
            dst = addresses(*(w for _, w in pairs))
        rc = self.launch(
            src,
            dst,
            len(src),
            encode,
            self.bad.data_ptr(),
            stream.cuda_stream,
            *((self.groups,) if self.groups else ()),
        )
        if rc:
            raise RuntimeError(f"KVServe HIP launch failed: {rc}")

    def check(self):
        if self.bad.item():
            raise ValueError("Invalid KVServe BitPack4 header")
