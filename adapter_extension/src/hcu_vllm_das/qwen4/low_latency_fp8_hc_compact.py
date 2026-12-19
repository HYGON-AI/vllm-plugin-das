# SPDX-License-Identifier: Apache-2.0
"""Experimental M16384 BF16 compact upgate; NOT bitexact/model-supported.

Called only from the existing opaque projection_mix_raw opt-in branch.
The kernel definition below is byte-for-byte the measured pilot definition.
No request tensor, packed weight, LUT, output or compiled-kernel handle is cached.
"""
import os
import torch
from vllm.triton_utils import triton, tl

FLAG = "HCU_QWEN4_FP8_HC_UPGATE_COMPACT16384"
TESTED_KERNEL_FILE_SHA256 = "7505c254899ebffec28bb4c3b399f6f0bbd5b34006b8baacc4972d246a4be6f2"
KERNEL_DEFINITION_SHA256 = "40646962c07ad98f975c80a3bdf3057bbf4f8135db8cb55863fa289f23d2ab4d"
_compact16384_rows = {}


@triton.jit(do_not_specialize=['DEBUG_G'])
def _compact(A, W, X, Y, G, DEBUG_G, SA: tl.constexpr, SX: tl.constexpr):
    r = tl.program_id(0) * 64 + tl.arange(0, 64)
    c = tl.program_id(1) * 32 + tl.arange(0, 32)
    kk = tl.arange(0, 64)
    d0 = tl.zeros((64, 32), tl.float32)
    d1 = tl.zeros((64, 32), tl.float32)
    d2 = tl.zeros((64, 32), tl.float32)
    d3 = tl.zeros((64, 32), tl.float32)
    # K-block outer loop, four independent accumulators, original BF16 weights.
    for block in range(4):
        k = block * 64 + kk
        a = tl.load(A + r[:, None] * SA + k[None, :])
        b0 = tl.load(W + c[None, :] * 256 + k[:, None])
        d0 = tl.dot(a, b0, d0, input_precision='ieee')
        b1 = tl.load(W + (2048 + c[None, :]) * 256 + k[:, None])
        d1 = tl.dot(a, b1, d1, input_precision='ieee')
        b2 = tl.load(W + (4096 + c[None, :]) * 256 + k[:, None])
        d2 = tl.dot(a, b2, d2, input_precision='ieee')
        b3 = tl.load(W + (6144 + c[None, :]) * 256 + k[:, None])
        d3 = tl.dot(a, b3, d3, input_precision='ieee')
    g0 = d0.to(tl.bfloat16)
    g1 = d1.to(tl.bfloat16)
    g2 = d2.to(tl.bfloat16)
    g3 = d3.to(tl.bfloat16)
    # Runtime uniform diagnostic switch: SAME compiled binary/geometry for G audit.
    if DEBUG_G != 0:
        tl.store(G + r[:, None] * 8192 + c[None, :], g0)
        tl.store(G + r[:, None] * 8192 + 2048 + c[None, :], g1)
        tl.store(G + r[:, None] * 8192 + 4096 + c[None, :], g2)
        tl.store(G + r[:, None] * 8192 + 6144 + c[None, :], g3)
    x0 = tl.load(X + r[:, None] * SX + c[None, :]).to(tl.float32)
    x1 = tl.load(X + r[:, None] * SX + 2048 + c[None, :]).to(tl.float32)
    x2 = tl.load(X + r[:, None] * SX + 4096 + c[None, :]).to(tl.float32)
    x3 = tl.load(X + r[:, None] * SX + 6144 + c[None, :]).to(tl.float32)
    acc = tl.zeros((64, 32), tl.float32)
    acc = tl.fma(tl.sigmoid(g0.to(tl.float32)), x0, acc)
    acc = tl.fma(tl.sigmoid(g1.to(tl.float32)), x1, acc)
    acc = tl.fma(tl.sigmoid(g2.to(tl.float32)), x2, acc)
    acc = tl.fma(tl.sigmoid(g3.to(tl.float32)), x3, acc)
    tl.store(Y + r[:, None] * 2048 + c[None, :], acc * 0.25)



def _supported(low, weight, x):
    # Metadata only. In particular, no .item(), sync, allocation or GPU query.
    if not all(isinstance(t, torch.Tensor) for t in (low, weight, x)):
        return False
    if not all(t.layout == torch.strided and t.is_cuda
               and t.dtype == torch.bfloat16 for t in (low, weight, x)):
        return False
    if not (low.device == weight.device == x.device):
        return False
    if not (low.shape == (16384, 256) and weight.shape == (8192, 256)
            and x.shape == (16384, 8192)):
        return False
    # Original low may be the [256,4,12] split view before native SiLU.
    # Deliberately fail closed for other pitches, broadcasts and transposes.
    return (low.stride() in ((256, 1), (272, 1))
            and weight.stride() == (256, 1) and x.stride() == (8192, 1))


def try_projection_mix(low, weight, x, native_hc_silu):
    """Return None on unsupported metadata; caller keeps its untouched fallback.

    Flag gating lives inside the original opaque projection_mix_raw, not in a
    traced Python caller. Native SiLU errors/kernel errors are NOT swallowed.
    """
    if not _supported(low, weight, x):
        return None
    activated = native_hc_silu(low, 4)
    # Same native-SiLU output contract as the measured pilot buffers().
    assert activated.shape == (16384, 256) and activated.stride() == (256, 1)
    assert activated.dtype == torch.bfloat16 and activated.device == x.device
    output = x.new_empty((16384, 2048))
    # EXACT measured geometry and launch argument order; production DEBUG=0.
    # G aliases output only because the diagnostic branch is never taken.
    _compact[(256, 64)](
        activated, weight, x, output, output, 0,
        activated.stride(0), x.stride(0), num_warps=4, num_stages=1,
    )
    key = str(x.shape[0])
    _compact16384_rows[key] = _compact16384_rows.get(key, 0) + 1
    return output


def audit():
    """Python dispatch/capture counts, NOT graph replay counts or accuracy proof."""
    return dict(compact16384_enabled=os.getenv(FLAG, "0") == "1",
                compact16384_rows=dict(_compact16384_rows),
                geometry="BM64/BN32/BK64/w4s1", production_debug=0,
                persistent_request_cache_bytes=0,
                tested_kernel_file_sha256=TESTED_KERNEL_FILE_SHA256,
                kernel_definition_sha256=KERNEL_DEFINITION_SHA256,
                model_validated=False, promoted=False,
                counter_scope="Python launches including graph capture; excludes replay")
