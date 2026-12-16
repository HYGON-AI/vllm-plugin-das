# SPDX-License-Identifier: Apache-2.0
"""Fixed-shape gfx936 KVServe codec. Each call processes up to 16 slabs."""

import ctypes
import os
from pathlib import Path

import torch


class MixHQ:
    capacity = 16
    size = 788480 + 11 * (1120 * 520 + 3 * 16)

    def __init__(self, device):
        root = os.environ.get("KVSERVE_DCU_NATIVE_DIR")
        if not root:
            raise ValueError(
                "Set KVSERVE_DCU_NATIVE_DIR to the KVServe library directory"
            )
        self.launch = ctypes.CDLL(str(Path(root).resolve() / "libq4.so")).kvserve_q4_v1
        ptr = ctypes.c_void_p
        self.launch.argtypes = [
            ctypes.POINTER(ptr),
            ctypes.POINTER(ptr),
            ctypes.c_int,
            ctypes.c_int,
            ptr,
            ptr,
        ]
        self.launch.restype = ctypes.c_int
        self.bad = torch.empty((), dtype=torch.int32, device=device)

    def run(self, pairs, encode, stream):
        if not pairs:
            return
        addresses = ctypes.c_void_p * len(pairs)
        rc = self.launch(
            addresses(*(p for p, _ in pairs)),
            addresses(*(w for _, w in pairs)),
            len(pairs),
            encode,
            self.bad.data_ptr(),
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"KVServe HIP launch failed: {rc}")

    def check(self):
        if self.bad.item():
            raise ValueError("Invalid KVServe BitPack4 header")
