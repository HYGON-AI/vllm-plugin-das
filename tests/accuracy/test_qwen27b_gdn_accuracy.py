# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import pytest
import torch


pytestmark = pytest.mark.hcu


@pytest.fixture
def bw1100():
    if not torch.cuda.is_available():
        pytest.skip("BW1100 is required")
    device = torch.device("cuda", torch.cuda.current_device())
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    if arch.split(":", 1)[0] != "gfx938":
        pytest.skip("BW1100 (gfx938) is required")
    return device


@torch.inference_mode()
def test_qwen27b_gdn_packed_update_reuses_state_slots(bw1100):
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update,
    )

    from vllm_hcu.ops.qwen27b_gdn_verify import try_packed_update

    rng = torch.Generator(device=bw1100).manual_seed(29)
    options = {"device": bw1100, "dtype": torch.bfloat16, "generator": rng}
    batch, rows = 4, 16
    packed = torch.randn((rows, 10240), **options)
    a = torch.randn((rows, 48), **options)
    b = torch.randn((rows, 48), **options)
    a_log = torch.randn((48,), device=bw1100, generator=rng)
    bias = torch.randn((48,), **options)
    indices = torch.arange(1, rows + 1, device=bw1100, dtype=torch.int32).view(batch, 4)
    positions = torch.arange(0, rows + 1, 4, device=bw1100, dtype=torch.int32)
    accepted = torch.arange(1, 5, device=bw1100, dtype=torch.int32)
    state = torch.randn((rows + 1, 48, 128, 128), device=bw1100, generator=rng)
    out = torch.empty((rows, 48, 128), device=bw1100, dtype=torch.bfloat16)
    q, k, v = packed.split((2048, 2048, 6144), dim=-1)

    reference_state = state.clone()
    for accepted_tokens in (accepted, accepted.flip(0)):
        expected, _ = fused_sigmoid_gating_delta_rule_update(
            a_log, a, b, bias, q.view(1, rows, 16, 128), k.view(1, rows, 16, 128),
            v.view(1, rows, 48, 128), initial_state=reference_state,
            cu_seqlens=positions, ssm_state_indices=indices,
            num_accepted_tokens=accepted_tokens, use_qk_l2norm_in_kernel=True,
        )
        assert try_packed_update(packed, a, b, a_log, bias, out, state,
                                 positions, indices, accepted_tokens)
        torch.testing.assert_close(out, expected[0], rtol=0.01, atol=0.004)
        torch.testing.assert_close(state, reference_state, rtol=1e-4, atol=5e-5)

    assert not try_packed_update(packed, a, b, a_log, bias, out, state,
                                 positions[:-1], indices, accepted)


@torch.inference_mode()
def test_qwen27b_gdn_chunk_o_strided_key_matches_contiguous(bw1100):
    from aiter.ops.fla import chunk_fwd_o_vllm_hip_blockdim64 as hip_chunk
    from aiter.ops.triton.fla.vllm.chunk_o import chunk_fwd_o as triton_chunk

    rng = torch.Generator(device=bw1100).manual_seed(941)
    options = {"device": bw1100, "dtype": torch.bfloat16, "generator": rng}
    q = torch.randn((1, 1024, 16, 128), **options).mul_(0.125)
    k = torch.randn((1, 1024, 16, 256), **options).mul_(0.125)[..., :128]
    assert k.stride(-1) == 1 and not k.is_contiguous()
    v = torch.randn((1, 1024, 48, 128), **options).mul_(0.125)
    state = torch.randn((1, 16, 48, 128, 128), **options).mul_(0.125)
    state = torch.cat((state, state[:, :1]), dim=1)
    lengths = torch.tensor([0, 433, 1024], dtype=torch.int32, device=bw1100)
    i = torch.arange(17, dtype=torch.int32, device=bw1100)
    indices = torch.stack(((i >= 7).int(), torch.where(i < 7, i, i - 7)), dim=-1)
    kwargs = dict(cu_seqlens=lengths, chunk_indices=indices, transpose_state_layout=True)

    expected = hip_chunk(q, k.contiguous(), v, state, **kwargs)
    torch.testing.assert_close(hip_chunk(q, k, v, state, **kwargs), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        triton_chunk(q, k.contiguous(), v, state, **kwargs), expected, rtol=0.02, atol=0.005,
    )
