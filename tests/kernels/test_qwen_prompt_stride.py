# SPDX-License-Identifier: Apache-2.0
"""Compare the two pure-prompt layouts with the same FlashAttention backend."""

import pytest
import torch


@pytest.mark.hcu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None,
                    reason="requires HCU runtime")
@pytest.mark.parametrize("lengths,queries", [
    ((8192,), (8192,)),
    ((4097, 4096), (4097, 4096)),
    ((6000, 6000, 5822), (2048, 4095, 1573)),
    ((5001, 7910, 6722, 8501), (4703, 7022, 5500, 6122)),
])
def test_prompt_stride_exact(monkeypatch, lengths, queries):
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    from vllm_hcu.gfx936_fusions.attention import compact_prefill as mod

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    rng = torch.Generator(device="cuda").manual_seed(544)
    n = len(lengths)
    cols = (max(lengths) + 63) // 64
    pages = torch.randn(n * cols, 2, 2, 64, 256, device="cuda",
                        dtype=torch.bfloat16, generator=rng)
    k, v = pages.to(torch.float8_e5m2).unbind(1)
    table = torch.randperm(n * cols, device="cuda", dtype=torch.int32, generator=rng)
    q = torch.randn(sum(queries), 16, 256, device="cuda",
                    dtype=torch.bfloat16, generator=rng)
    cu = torch.tensor([0, *queries], device="cuda").cumsum(0, dtype=torch.int32)
    params = dict(q=q, k=k, v=v, block_table=table.view(n, cols), cu_seqlens_q=cu,
                  seqused_k=torch.tensor(lengths, device="cuda", dtype=torch.int32),
                  max_seqlen_q=max(queries), softmax_scale=0.0625)
    strides = []
    original = mod._pack_kv

    def observe(p, kb, vb, *args):
        strides.append((kb.stride(0), vb.stride(0)))
        return original(p, kb, vb, *args)

    monkeypatch.setattr(mod, "_pack_kv", observe)

    def run(enabled):
        monkeypatch.setattr(mod, "_PAD_PROMPT", enabled)
        params["out"] = torch.full_like(q, float("nan"))
        return mod.compact(params, 0, 8, sum(lengths), max(lengths), False, None)

    reference = run(False)
    actual = run(True)
    assert strides == [(512, 512), (544, 544)]
    assert torch.isfinite(reference).all()
    assert torch.equal(reference.view(torch.int16), actual.view(torch.int16))
