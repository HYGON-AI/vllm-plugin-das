# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.
# Upstream reference: https://github.com/sgl-project/sglang/blob/c240169265af83800d0b901661c1075f9c5ed3ff/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["ssm_state_indices"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def fused_sigmoid_gating_delta_rule_update_kernel(
    A_log,
    a,
    b,
    dt_bias,
    beta,
    threshold,
    q,
    k,
    v,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: tl.int64,
    T: tl.int64,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    pitch: tl.constexpr,
    ba_pitch: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_FINAL_STATE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    IS_KDA: tl.constexpr,
    NULL_STATE_INDEX: tl.constexpr,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    if T == 0:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + bos * pitch + i_h * K + o_k
    p_k = k + bos * pitch + i_h * K + o_k
    p_v = v + bos * pitch + i_hv * V + o_v

    p_A_log = A_log + i_hv
    if not IS_KDA:
        p_a = a + bos * ba_pitch + i_hv
        p_dt_bias = dt_bias + i_hv
    else:
        p_a = a + (bos * HV + i_hv) * K + o_k
        p_dt_bias = dt_bias + i_hv * K + o_k

    p_b = b + bos * ba_pitch + i_hv
    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    b_A_log = tl.exp(tl.load(p_A_log).to(tl.float32))
    if not IS_KDA:
        b_dt_bias = tl.load(p_dt_bias).to(tl.float32)

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                accepted = tl.load(num_accepted_tokens + i_n).to(tl.int64)
                if accepted <= 0:
                    return
                i_t = accepted - 1
            else:
                i_t = 0
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(
                tl.int64
            )
            if state_idx <= NULL_STATE_INDEX:
                return
            p_h0 = h0 + state_idx * stride_init_state_token
        else:
            p_h0 = h0 + bos * HV * V * K
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in range(T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        if not IS_KDA:
            x = tl.load(p_a).to(tl.float32) + b_dt_bias
        else:
            x = tl.load(p_a).to(tl.float32) + tl.load(p_dt_bias).to(tl.float32)
        softplus_x = tl.where(
            beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
        )
        b_g = -b_A_log * softplus_x
        b_beta = tl.sigmoid(b_b)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * (tl.rsqrt(tl.sum(b_q * b_q) + 1e-6))
            b_k = b_k * (tl.rsqrt(tl.sum(b_k * b_k) + 1e-6))
        b_q = b_q * scale
        if not IS_KDA:
            b_h *= tl.exp(b_g)
        else:
            b_h *= tl.exp(b_g[None, :])
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if INPLACE_FINAL_STATE:
            final_state_idx = tl.load(
                ssm_state_indices + i_n * stride_indices_seq + i_t
            ).to(tl.int64)
            if final_state_idx > NULL_STATE_INDEX:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        p_q += pitch
        p_k += pitch
        p_o += HV * V
        p_v += pitch
        p_b += ba_pitch
        # KDA gate input is [B, T, HV, K]: the token pitch is HV*K, not HV.
        if IS_KDA:
            p_a += HV * K
        else:
            p_a += ba_pitch


def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
    null_state_index: int = 0,
    kernel_cfg: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid-gating + recurrent delta-rule update (decode).

    This is the vLLM-named decode operator; its default ABI matches vLLM.
    ``null_state_index`` selects the state-index ABI so both frameworks can
    call the same entry: ``0`` (the default, vLLM NULL_BLOCK_ID) treats
    indices ``<= 0`` as invalid and valid slots are 1-based; ``-1`` (SGLang)
    treats only negative ``ssm_state_indices`` values as invalid -- SGLang
    reserves slot 0 as the dummy write target for padded requests and never
    allocates it to a live request.
    """
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1

    assert (
        B == 1
        and H == 16
        and HV == 48
        and K == V == 128
        and T in [4, 8, 16, 32, 64, 128]
    )
    assert q.shape == k.shape and v.shape == (1, T, 48, 128)
    assert q.stride(1) == k.stride(1) == v.stride(1) and q.stride(1) in (10240, 16384)
    assert all(
        x.dtype == torch.bfloat16 and x.stride()[-2:] == (128, 1) for x in (q, k, v)
    )
    assert q.is_cuda and torch.cuda.get_device_properties(
        q.device
    ).gcnArchName.startswith("gfx946")
    assert (
        ssm_state_indices.shape == (N, 4)
        and ssm_state_indices.stride(1) == 1
        and not is_kda
    )
    assert (
        a.shape == b.shape == (T, 48)
        and a.stride() == b.stride()
        and a.stride() in ((96, 1), (48, 1))
    )
    assert (
        a.dtype == b.dtype == torch.bfloat16
        and inplace_final_state
        and use_qk_l2norm_in_kernel
    )
    assert (
        N * 4 == T and cu_seqlens.shape == (N + 1,) and num_accepted_tokens.numel() >= N
    )
    assert initial_state.dtype == torch.float32 and initial_state.shape[1:] == (
        48,
        128,
        128,
    )
    assert (
        initial_state.stride()[1:] == (16384, 128, 1)
        and initial_state.stride(0) >= 48 * 128 * 128
    )
    assert (
        dt_bias.numel() == A_log.numel() == 48
        and A_log.dtype == torch.float32
        and dt_bias.dtype == a.dtype
    )
    assert all(
        x.is_contiguous() for x in (dt_bias, A_log, num_accepted_tokens, cu_seqlens)
    )
    assert (
        ssm_state_indices.dtype
        == cu_seqlens.dtype
        == num_accepted_tokens.dtype
        == torch.int32
    )
    assert all(
        x.device == q.device
        for x in (
            a,
            b,
            k,
            v,
            A_log,
            dt_bias,
            initial_state,
            ssm_state_indices,
            cu_seqlens,
            num_accepted_tokens,
        )
    )
    BK = triton.next_power_of_2(K)
    cfg = kernel_cfg if kernel_cfg is not None else {"BV": 32, "num_warps": 1}
    BV = min(triton.next_power_of_2(V), int(cfg["BV"]))
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    num_warps = int(cfg["num_warps"])
    if NK != 1:
        raise ValueError(f"NK > 1 is not supported (K={K}, BK={BK}, NK={NK}).")

    if scale is None:
        scale = K**-0.5
    elif scale <= 0:
        raise ValueError("scale must be positive.")

    if initial_state is None:
        raise ValueError("initial_state must not be None.")
    if null_state_index not in (-1, 0):
        raise ValueError("null_state_index must be 0 (vLLM ABI) or -1 (SGLang ABI).")

    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"q.shape[0] must be 1 when using cu_seqlens, got {q.shape[0]}."
        )

    o = q.new_empty(NK, *v.shape)
    final_state = (
        initial_state
        if inplace_final_state
        else q.new_empty(T, HV, V, K, dtype=initial_state.dtype)
    )

    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    elif ssm_state_indices.ndim == 2:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()
    else:
        raise ValueError(
            f"ssm_state_indices must be 1D/2D when provided, got ndim={ssm_state_indices.ndim}."
        )

    grid = (NK, NV, N * HV)
    fused_sigmoid_gating_delta_rule_update_kernel[grid](
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        beta=beta,
        threshold=threshold,
        q=q,
        k=k,
        v=v,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        pitch=q.stride(1),
        ba_pitch=a.stride(0),
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        INPLACE_FINAL_STATE=inplace_final_state,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_KDA=is_kda,
        NULL_STATE_INDEX=null_state_index,
        num_warps=num_warps,
        num_stages=1,
    )
    return o.squeeze(0), final_state
