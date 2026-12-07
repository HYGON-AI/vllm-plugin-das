import triton
import triton.language as tl
@triton.jit
def hc_up_mix_tiled(L, W, X, Y, M: tl.constexpr, SL: tl.constexpr, SX: tl.constexpr, BN: tl.constexpr):
    # Same BF16 projection boundary as BLAS -> gate-mix. Keep the upstream
    # stream sum order to avoid introducing a different reduction tree.
    m = tl.arange(0, 16)
    a = tl.arange(0, 4 * BN)
    n = a // BN * 2048 + tl.program_id(0) * BN + a % BN
    k = tl.arange(0, 128)
    acc = tl.zeros((16, 4 * BN), tl.float32)
    for base in range(0, 256, 128):
        low = tl.load(L + m[:, None] * SL + base + k[None, :], m[:, None] < M, other=0)
        w = tl.load(W + n[None, :] * 256 + base + k[:, None])
        acc += tl.dot(low, w)
    gate = acc.to(tl.bfloat16).to(tl.float32)
    x = tl.load(X + m[:, None] * SX + n[None, :], m[:, None] < M, other=0).to(tl.float32)
    terms = tl.reshape(tl.sigmoid(gate) * x, (16, 4, BN))
    stream = tl.arange(0, 4)
    val = tl.sum(tl.where(stream[None, :, None] == 0, terms, 0), axis=1)
    for h in tl.static_range(1, 4):
        val += tl.sum(tl.where(stream[None, :, None] == h, terms, 0), axis=1)
    inner = tl.program_id(0) * BN + tl.arange(0, BN)
    tl.store(Y + m[:, None] * 2048 + inner[None, :], val / 4.0, m[:, None] < M)
