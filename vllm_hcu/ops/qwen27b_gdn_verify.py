"""Packed Q/K/V entry point for exact Qwen 27B speculative GDN."""

import os

import torch
import triton
import triton.language as tl


_BATCH_SWEEP = os.environ.get("VLLM_HCU_QWEN27B_BATCH_SWEEP") == "1"


@triton.jit
def _gdn_verify(packed, alpha, beta, a_log, dt_bias, output, state, positions, indices, accepted,
                qkv_stride: tl.constexpr, alpha_stride: tl.constexpr, beta_stride: tl.constexpr,
                alpha_head_stride: tl.constexpr, beta_head_stride: tl.constexpr,
                out_stride: tl.constexpr, state_stride: tl.constexpr,
                idx_row: tl.constexpr, idx_col: tl.constexpr, block_v: tl.constexpr,
                query_scale: tl.constexpr):
    request = tl.program_id(0) // 48
    head = tl.program_id(0) % 48
    key_head = head // 3
    vok = tl.program_id(1) * block_v + tl.arange(0, block_v)
    k = tl.arange(0, 128)
    count = tl.load(accepted + request)
    begin = tl.load(positions + request)
    end = tl.load(positions + request + 1)
    if (count > 0) & (begin < end):
        state0 = tl.load(indices + request * idx_row + (count - 1) * idx_col)
        if state0 > 0:
            state_tile = (head * 128 + vok[:, None]) * 128 + k[None, :]
            h = tl.load(state + state0.to(tl.int64) * state_stride + state_tile).to(tl.float32)
            a_head = tl.exp(tl.load(a_log + head).to(tl.float32))
            bias = tl.load(dt_bias + head).to(tl.float32)
            for token in range(begin, end):
                q = tl.load(packed + token * qkv_stride + key_head * 128 + k).to(tl.float32)
                key = tl.load(packed + token * qkv_stride + 2048 + key_head * 128 + k).to(tl.float32)
                val = tl.load(packed + token * qkv_stride + 4096 + head * 128 + vok).to(tl.float32)
                a = tl.load(alpha + token * alpha_stride + head * alpha_head_stride).to(tl.float32) + bias
                b = tl.load(beta + token * beta_stride + head * beta_head_stride).to(tl.float32)
                g = -a_head * tl.where(a <= 20.0, tl.log(1.0 + tl.exp(a)), a)
                b = tl.sigmoid(b)
                q = q * tl.rsqrt(tl.sum(q * q) + 1e-6)
                key = key * tl.rsqrt(tl.sum(key * key) + 1e-6)
                q *= query_scale
                h *= tl.exp(g)
                val -= tl.sum(h * key[None, :], 1)
                val *= b
                h += val[:, None] * key[None, :]
                result = tl.sum(h * q[None, :], 1)
                tl.store(output + token * out_stride + head * 128 + vok, result)
                dst = tl.load(indices + request * idx_row + (token - begin) * idx_col)
                if dst > 0:
                    tl.store(state + dst.to(tl.int64) * state_stride + state_tile, h)


def packed_update(qkv, a, b, a_log, dt_bias, out, state, positions, indices, accepted, *,
                  block_v=16, warps=4):
    _gdn_verify[(indices.shape[0] * 48, 128 // block_v)](
        qkv, a, b, a_log, dt_bias, out, state, positions, indices, accepted,
        qkv.stride(0), a.stride(0), b.stride(0), a.stride(1), b.stride(1),
        out.stride(0), state.stride(0), *indices.stride(), block_v, 128 ** -0.5,
        num_warps=warps, num_stages=1,
    )


def try_packed_update(qkv, a, b, a_log, dt_bias, out, state, positions, indices, accepted):
    if any(x is None for x in (a, b, positions, indices, accepted)):
        return False
    rows = qkv.shape[0]
    batch = indices.shape[0]
    if not (
        (1 <= batch <= 64 if _BATCH_SWEEP else batch in (4, 8))
        and rows == 4 * batch
        and qkv.shape == (rows, 10240) and qkv.stride(1) == 1
        and a.shape == b.shape == (rows, 48)
        and out.shape == (rows, 48, 128) and out.stride()[1:] == (128, 1)
        and qkv.dtype == a.dtype == b.dtype == out.dtype == torch.bfloat16
        and qkv.is_cuda
        and state.dtype == torch.float32 and state.shape[1:] == (48, 128, 128)
        and state.stride()[1:] == (16384, 128, 1)
        and indices.shape == (batch, 4) and positions.shape == (batch + 1,)
        and accepted.shape == (batch,)
        and indices.dtype == positions.dtype == accepted.dtype == torch.int32
        and positions.is_contiguous() and accepted.is_contiguous()
        and a_log.shape == dt_bias.shape == (48,)
        and a_log.is_contiguous() and dt_bias.is_contiguous()
    ):
        return False
    packed_update(qkv, a, b, a_log, dt_bias, out, state, positions, indices, accepted,
                  block_v=128, warps=4)
    return True
