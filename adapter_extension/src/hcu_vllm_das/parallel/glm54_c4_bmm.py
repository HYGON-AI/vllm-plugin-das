# SPDX-License-Identifier: Apache-2.0
"""Token-major BF16 value projection for the gfx938 PCP8 C4 suffix."""
import torch
import triton
import triton.language as tl


@triton.jit
def _value_bmm(X, W, Y):
    # Traverse 32 heads across eight 128-token blocks before switching
    # head groups. Every CTA writes all 256 channels of its head directly.
    pid = tl.program_id(0)
    head = pid % 32 + (pid // 256 % 2) * 32
    block = pid // 32 % 8 + (pid // 512) * 8
    rows = block * 128 + tl.arange(0, 128)
    cols = tl.arange(0, 256)
    inner = tl.arange(0, 32)
    x = X + (rows[:, None] * 64 + head) * 512 + inner[None, :]
    w = W + (head * 512 + inner[:, None]) * 256 + cols[None, :]
    acc = tl.zeros((128, 256), tl.float32)
    for j in range(16):
        acc = tl.dot(tl.load(x + j * 32), tl.load(w + j * 32 * 256), acc)
    tl.store(Y + (rows[:, None] * 64 + head) * 256 + cols[None, :], acc)


def prepare_value_bmm(device):
    """Compile once during C4 initialization, outside the first request."""
    if device.type != "cuda" or not torch.version.hip:
        return False
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(":")[0] != "gfx938":
        return False
    with torch.cuda.device(device):
        _value_bmm.warmup(torch.bfloat16, torch.bfloat16, torch.bfloat16,
                          grid=(512,), num_warps=8, num_stages=2)
    return True


def project_value(x, w, out, *, enabled):
    # No tails in the kernel. Preserve torch's strided path for other layouts.
    if (enabled and x.is_cuda and x.device == w.device == out.device
            and x.dtype == w.dtype == out.dtype == torch.bfloat16
            and x.shape in ((2048, 64, 512), (4096, 64, 512), (6144, 64, 512))
            and w.shape == (64, 512, 256) and out.shape == (len(x), 64, 256)
            and x.is_contiguous() and w.is_contiguous() and out.is_contiguous()):
        _value_bmm[(len(x) // 128 * 64,)](x, w, out, num_warps=8, num_stages=2)
    else:
        torch.bmm(x.transpose(0, 1), w, out=out.transpose(0, 1))
