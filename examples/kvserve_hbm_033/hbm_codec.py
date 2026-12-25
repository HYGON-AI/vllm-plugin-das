"""Single-layer KVServe workspace for serialized attention layers."""

import ctypes as ct
from pathlib import Path

import torch

from .native_operators import p0_ops, run_pack, run_unpack
from .paged_encode import _fused_encode
from .paged_restore import _restore

P, I = ct.c_void_p, ct.c_int
ops = ct.CDLL(str(Path(__file__).with_name("pages.so"))).pages
ops.argtypes = [I, P, P, I, P, I, P, P, P, P, P, P, I, I, P, I, I, P]


class Native:
    def __init__(self, n, mix):
        if n != 3584:
            raise ValueError("expected 3584 pages")
        self.n = n
        self.mix = mix

        def alloc(num, dtype):
            return torch.empty(num, dtype=dtype, device="cuda")

        # Temporary dense E5M2 views and BF16 inputs to the upstream operators.
        self.tmp = alloc((n, 8, 64, 256), torch.uint8)
        b = n
        t = b * 131072
        self.val = alloc(t, torch.bfloat16)
        self.bases = torch.tensor(
            [self.val.data_ptr()], device="cuda", dtype=torch.long
        )
        # [count, seen bitmap, unique IDs] and (physical, compact) pairs.
        self.w = alloc(2 * n + 1, torch.int32)
        self.ids = alloc(n * 2, torch.long)
        self.frame = alloc(b * 69632 + 16, torch.uint8)
        if mix:
            self.p0 = p0_ops()
            self.signs = alloc((1, 1, 1, 128), torch.bfloat16).fill_(1.0)
            self.q = alloc(t, torch.uint8)
            self.bf = alloc(t, torch.bfloat16)
            self.meta = alloc(t // 64, torch.bfloat16)
            self.scratch = alloc((2, 1024), torch.bfloat16)
        self.mem = sum(v.nbytes for v in vars(self).values() if torch.is_tensor(v))
        if self.mem + n * 69632 * 64 > 18 * 1024**3:
            raise RuntimeError("KV budget exceeded")
        print(
            "KVServe",
            ("P0+P1" if mix else "G128"),
            n,
            "scratch",
            self.mem,
            "total",
            self.mem + n * 69632 * 64,
            flush=True,
        )

    def call(self, op, kv, slots=None, bt=None, lens=None, m=0):
        s = torch.cuda.current_stream()
        batch = slots.numel() if slots is not None else len(lens)
        ptr = self.frame.data_ptr() + (16 if self.mix else 0)
        rc = ops(
            op,
            kv.data_ptr(),
            self.tmp.data_ptr(),
            self.n,
            slots.data_ptr() if slots is not None else None,
            batch,
            self.val.data_ptr(),
            ptr,
            self.meta.data_ptr() if self.mix else ptr + batch * 1024,
            self.w.data_ptr(),
            self.ids.data_ptr(),
            bt.data_ptr() if bt is not None else None,
            bt.stride(0) if bt is not None else 0,
            bt.shape[1] if bt is not None else 0,
            lens.data_ptr() if lens is not None else None,
            m,
            int(self.mix),
            s.cuda_stream,
        )
        if rc:
            raise RuntimeError(("page conversion", op, rc))

    def validate_slots(self, slots):
        if (
            slots.ndim != 1
            or not 0 < slots.numel() <= 8192
            or slots.dtype != torch.int64
            or not slots.is_contiguous()
            or slots.device != self.tmp.device
        ):
            raise ValueError(
                "expected 1..8192 contiguous int64 slots on the cache device"
            )

    def write(self, kv, slots):
        rows = slots.numel() * 16
        self.validate_slots(slots)
        self.call(0, kv, slots)
        if self.mix:

            def view(x):
                return x[: rows * 128].view(1, rows, 1, 128)

            t = view(self.bf)
            q = view(self.q)
            self.p0.kvserve_signed_hadamard_out(view(self.val), self.signs, t)
            for i in range(0, rows, 1024):
                j = min(rows, i + 1024)
                self.p0.mixhq_quantize_out(
                    t[:, i:j],
                    q[:, i:j],
                    self.meta[i:j],
                    self.meta[rows + i : rows + j],
                    self.scratch[0],
                    self.scratch[1],
                    False,
                    15,
                )
            run_pack(q, self.frame, rows * 128, torch.cuda.current_stream())
        else:
            # Four 128-element groups per program: 64 code bytes + FP32 scale each.
            _fused_encode[(rows // 4, 1)](
                self.bases,
                self.frame,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                rows,
                1,
                4,
                rows * 68,
                num_warps=1,
            )
        self.call(1, kv, slots)

    def read(self, kv, bt, lens):
        if (
            lens.dtype != torch.int32
            or bt.dtype != torch.int32
            or bt.ndim != 2
            or lens.ndim != 1
            or bt.stride(1) != 1
            or lens.stride(0) != 1
            or not 0 < len(lens) <= len(bt)
            or bt.shape[1] == 0
            or bt.device != self.tmp.device
            or lens.device != self.tmp.device
        ):
            raise ValueError(
                "expected int32 page table and lengths on the cache device"
            )
        m = min(self.n, len(lens) * bt.shape[1])
        rows = m * 1024
        self.call(2, kv, bt=bt, lens=lens, m=m)
        if self.mix:

            def view(x):
                return x[: rows * 128].view(1, rows, 1, 128)

            t = view(self.bf)
            q = view(self.q)
            # P1 header encodes the fixed upper bound used by this Graph.
            self.frame[:16].view(torch.int64)[0].fill_(0x040150424B)
            self.frame[:16].view(torch.int64)[1].fill_(rows * 128)
            run_unpack(self.frame, q, rows * 128, torch.cuda.current_stream())
            self.p0.mixhq_dequantize_out(
                q, self.meta[:rows], self.meta[rows : rows * 2], False, t
            )
            self.p0.kvserve_inverse_signed_hadamard_out(t, self.signs, view(self.val))
        else:
            _restore[(64, 1, m)](
                kv.view(-1),
                self.bases,
                self.ids,
                65536,
                69632,
                262144,
                TILE=1024,
                num_warps=4,
            )
        self.call(3, kv, bt=bt, lens=lens, m=m)
