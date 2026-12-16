# SPDX-License-Identifier: Apache-2.0
"""KVServe gfx936 codec for Qwen4's packed [head, token, K || V] page."""

import struct

import torch


def frames(tokens):
    # MixHQ accepts at most 1024 rows. Keep K and V in independent rows.
    offset = 0
    for start in range(0, tokens, 512):
        length = min(tokens - start, 512)
        count = length * 1024
        end = offset + 16 + count // 2
        yield start, length, offset, end
        offset = end + 8 * length  # BF16 minimum and step per row


class MixHQ:
    def __init__(self, tokens, device):
        from kvserve_v1.compression.runtime.dcu import native_operators as ops

        self.ops = ops
        self.p0 = ops.p0_ops()
        ops.p1_ops()
        self.parts = tuple(frames(tokens))
        self.size = self.parts[-1][-1] + 8 * self.parts[-1][1]
        self.signs = torch.ones((1, 1, 4, 128), dtype=torch.bfloat16, device=device)
        # P1 asserts on invalid headers on device. Check before unpacking.
        self.headers = torch.tensor(
            [
                list(struct.pack("<IIQ", 0x0150424B, 4, n * 1024))
                for _, n, _, _ in self.parts
            ],
            dtype=torch.uint8,
            device=device,
        )

    def encode(self, page, wire, stream):
        for start, n, offset, end in self.parts:
            kv = page[:, start : start + n].transpose(0, 1).split(256, dim=-1)
            x = torch.stack(kv).view(torch.float8_e5m2).to(torch.bfloat16)
            x = x.reshape(1, 2 * n, 4, 128)
            z = torch.empty_like(x)
            codes = torch.empty_like(x, dtype=torch.uint8)
            low, step = wire[end : end + 8 * n].view(torch.bfloat16).view(2, -1)
            self.p0.kvserve_signed_hadamard_out(x, self.signs, z)
            self.p0.mixhq_quantize_out(
                z,
                codes,
                low,
                step,
                torch.empty_like(low),
                torch.empty_like(low),
                False,
                15,
            )
            self.ops.run_pack(codes.flatten(), wire[offset:end], x.numel(), stream)

    def validate(self, wires):
        headers = torch.stack(
            [
                torch.stack([wire[off : off + 16] for _, _, off, _ in self.parts])
                for wire in wires
            ]
        )
        if not torch.equal(headers, self.headers.expand_as(headers)):
            raise ValueError("Invalid KVServe BitPack4 header")

    def decode(self, wire, page, stream):
        for start, n, offset, end in self.parts:
            codes = torch.empty(
                (1, 2 * n, 4, 128), device=page.device, dtype=torch.uint8
            )
            self.ops.run_unpack(
                wire[offset:end], codes.flatten(), codes.numel(), stream
            )
            low, step = wire[end : end + 8 * n].view(torch.bfloat16).view(2, -1)
            z = torch.empty_like(codes, dtype=torch.bfloat16)
            x = torch.empty_like(z)
            self.p0.mixhq_dequantize_out(codes, low, step, False, z)
            self.p0.kvserve_inverse_signed_hadamard_out(z, self.signs, x)
            kv = torch.cat(x.view(2, n, 2, 256).unbind(), dim=-1).transpose(0, 1)
            page[:, start : start + n].copy_(
                kv.clamp_(-57344, 57344).to(torch.float8_e5m2).view(torch.uint8)
            )
