# SPDX-License-Identifier: Apache-2.0
"""Run on a free gfx936 card. Only calls the public FA API. No vLLM or weights."""

import argparse
import hashlib
import os
from importlib.metadata import version

import torch
from flash_attn import flash_attn_varlen_func

BF = torch.bfloat16
E5 = torch.float8_e5m2
torch.set_num_threads(1)


def make_inputs(n, dtype):
    torch.manual_seed(1217 + n)
    q, k, v = [torch.randn(*s, dtype=BF) for s in ((32, 128), (n, 4, 128), (n, 4, 128))]
    return q, k.to(dtype).to(BF), v.to(dtype).to(BF)


def run(inputs, dtype, batch, mixed=False):
    q0, k0, v0 = inputs
    n = len(k0)
    pages = (n + 63) // 64
    table = torch.arange(batch * pages, dtype=torch.int32).reshape(batch, pages)
    # Physical HND pages, V interleaved with K, just like the service.
    cache = torch.zeros(batch * pages, 2, 4, 64, 128, dtype=BF)
    t = torch.arange(n)
    cache[table[:, t // 64], 0, :, t % 64, :] = k0
    cache[table[:, t // 64], 1, :, t % 64, :] = v0
    k, v = cache.to(dtype).cuda().unbind(1)
    assert k.shape[1:] == (4, 64, 128)
    qlens = [1] + [72 if mixed else 1] * (batch - 1)
    klens = [n] + [72 if mixed else n] * (batch - 1)
    q = q0.expand(sum(qlens), -1, -1).contiguous().cuda()
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    out = torch.full_like(q, float("nan"))
    flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        out=out,
        layout="bhsd",
        causal=True,
        cu_seqlens_q=torch.tensor([0] + qlens, device="cuda").cumsum(
            0, dtype=torch.int32
        ),
        max_seqlen_q=max(qlens),
        max_seqlen_k=n,
        softmax_scale=128**-0.5,
        seqused_k=torch.tensor(klens, dtype=torch.int32, device="cuda"),
        block_table=table.cuda(),
        window_size=(-1, -1),
        softcap=0.0,
        k_descale=scale,
        v_descale=scale,
        num_splits=0,
    )
    y = out[0].cpu()
    assert y.dtype == BF and y.isfinite().all()
    return y


def ordered(y):
    # Monotone BF16 index. Treat -0 and +0 as equal for ULP distance only.
    raw = y.view(torch.int16).int()
    return torch.where(raw < 0, -32768 - raw, raw)


def report(ref, y, mode, b):
    absdiff = (ref.float() - y.float()).abs()
    ulps = (ordered(y) - ordered(ref)).abs()
    print(
        mode,
        b,
        "diff",
        int((ref != y).sum()),
        "bits_different_elements",
        int((ref.view(torch.int16) != y.view(torch.int16)).sum()),
        "max_abs",
        absdiff.max().item(),
        "over_1ulp",
        int((ulps > 1).sum()),
        "sha256",
        hashlib.sha256(y.view(torch.uint8).numpy().tobytes()).hexdigest(),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument(
        "--check",
        action="store_true",
        help="Fail on any bit difference with BI enabled",
    )
    a = ap.parse_args()
    if a.check and os.environ.get("FA_BATCH_INVARIANCE_ENABLE") != "1":
        ap.error("Set FA_BATCH_INVARIANCE_ENABLE=1 before starting Python")
    failures = []
    print(version("flash-attn"), torch.__version__, torch.cuda.get_device_properties(0))
    lengths = (
        [128, 129, 256, 320, 512, 513, 1024, 1025, 2048, 4096]
        if a.sweep
        else [129, 513, 1024, 4096]
    )
    for dt in (BF, E5):
        for n in lengths:
            print("case", dt, n)
            inputs = make_inputs(n, dt)
            ref = run(inputs, dt, 1)
            cases = [("decode", b) for b in (1, 2, 4, 8, 10, 12, 16, 32, 64)]
            for mode, b in [*cases, ("mixed", 4), ("repeat", 1)]:
                y = run(inputs, dt, b, mixed=mode == "mixed")
                report(ref, y, mode, b)
                if not torch.equal(ref.view(torch.int16), y.view(torch.int16)):
                    failures.append((str(dt), n, mode, b))
    if a.check and failures:
        raise SystemExit(
            f"FA batch invariance failed on {len(failures)} cases: {failures[:5]}"
        )
    print("PUBLIC_DONE")
