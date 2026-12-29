# SPDX-License-Identifier: Apache-2.0
"""Single-launch Q-RoPE + fp8_ds_mla KV-RoPE-quant-insert on gfx938.

The gfx938 v0.36 binary leaves lanes 0, 13 and 15 in each 16-element
group unfused. Qualify Q and all KV bytes against the installed operator
before binding. An unknown rounding schedule stays on Core.
"""
from __future__ import annotations

from importlib import import_module
import logging
import os
from types import MethodType

import torch
from triton.errors import TritonError
from vllm.triton_utils import tl, triton
from vllm.models.deepseek_v41.attention import DeepseekV4Attention
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

from hcu_adapter.operator_contracts import supports_operator_contract
from .adapter_api import adapter_module
from .environment import fp8_fusions_enabled


_LOG = logging.getLogger('vllm.' + __name__)
_qualified_devices = set()
_declined_devices = set()
_NATIVE_QKV = DeepseekV4Attention._fused_qnorm_rope_kv_insert
_DRAFT_QKV = DeepseekV41ROCMAiterMLAAttention._fused_qnorm_rope_kv_insert
_op_disabled = adapter_module('kill_switch').op_disabled


def _fused_rope_enabled():
    return fp8_fusions_enabled() and not _op_disabled('vllm_qkv_rope')


def _clear_preflight():
    _qualified_devices.clear()
    _declined_devices.clear()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_clear_preflight)


def _has_qkv_contract():
    try:
        native = import_module('vllm._C_stable_libtorch')
        fused_qkv = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
    except (ImportError, OSError, AttributeError):
        return False
    return (callable(fused_qkv)
            and supports_operator_contract(native, 'dsv41_q_rope_and_padded_kv_insert', version=2))


# Provider declarations can be checked without a device in the coordinator.
_NATIVE_BUILD_MATCHES = _has_qkv_contract()


def _native_op():
    return torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert


def preflight_admitted():
    """Compile-cache factor for the result in the current worker process."""
    return _fused_rope_enabled() and (_NATIVE_BUILD_MATCHES or bool(_qualified_devices))


def supported(q, kv, cache, slots, positions, cos_sin):
    tensors = (q, kv, cache, slots, positions, cos_sin)
    if (not _fused_rope_enabled()
            or not all(isinstance(t, torch.Tensor) for t in tensors)
            or not (_NATIVE_BUILD_MATCHES or q.device in _qualified_devices)
            or q.ndim != 3 or q.shape[1:] != (64, 512)
            or not 0 < q.shape[0] <= 256
            or kv.shape != (q.shape[0], 512)
            or cache.ndim != 3 or cache.shape[0] <= 0
            or cache.shape[1] not in (32, 64) or cache.shape[2] != 584
            or cache.stride(2) != 1 or cache.stride(1) != 584
            or cache.stride(0) < cache.shape[1] * 584
            or cache.stride(0) % 2 != 0 or cache.data_ptr() % 2 != 0
            or slots.ndim != 1 or slots.shape[0] > q.shape[0]
            or positions.shape != (q.shape[0],)
            or cos_sin.ndim != 2 or cos_sin.shape[0] <= 0 or cos_sin.shape[1] != 64
            or q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16
            or cache.dtype != torch.uint8 or cos_sin.dtype != torch.float32
            or slots.dtype != torch.int64 or positions.dtype != torch.int64
            or not all(t.is_cuda and t.device == q.device and not t.is_neg() for t in tensors)
            or not all(t.is_contiguous() for t in (q, kv, slots, positions, cos_sin))):
        return False
    return getattr(torch.cuda.get_device_properties(q.device), 'gcnArchName', '').split(':')[0] == 'gfx938'


@triton.jit
def _q_kv_rope_fused_512(
    Q, KV, Positions, CosSin, Out, Cache, Slots,
    SLOTS_LEN, PAGE_STRIDE: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    """Single-launch Q-RoPE (pid1 in 0..15) + fp8_ds_mla KV-RoPE-quant-insert (pid1 == 16).

    Matches torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert bit-for-bit
    across Q BF16 output and every byte of the 584-byte fp8_ds_mla KV page cache.
    """
    token = tl.program_id(0).to(tl.int64)
    pid1 = tl.program_id(1)
    if pid1 < 16:
        head = pid1 * 4 + tl.arange(0, 4)[:, None]
        col = tl.arange(0, 512)[None, :]
        raw = tl.load(Q + token * 32768 + head * 512 + col).to(tl.float32)
        peer = tl.load(Q + token * 32768 + head * 512 + (col ^ 1), col >= 448, other=0).to(tl.float32)
        position = tl.load(Positions + token)
        index = (col - 448) // 2
        cosine = tl.load(CosSin + position * 64 + index, col >= 448, other=1.)
        sine = tl.load(CosSin + position * 64 + 32 + index, col >= 448, other=0.)
        even = col % 2 == 0
        ordinary = tl.where(even, tl.fma(raw, cosine, -peer * sine),
                            tl.fma(raw, cosine, peer * sine))
        unfused = raw * cosine + tl.where(even, -peer * sine, peer * sine)
        lane16 = col % 16
        plain = (lane16 == 0) | (lane16 == 13) | (lane16 == 15)
        value = tl.where(plain, unfused, ordinary)
        value = tl.where(col >= 448, value, raw)
        tl.store(Out + token * 32768 + head * 512 + col, value)
    else:
        if token < SLOTS_LEN:
            slot = tl.load(Slots + token).to(tl.int64)
            if slot >= 0:
                page = slot // BLOCK_SIZE
                t_in_page = slot % BLOCK_SIZE
                page_base = page * PAGE_STRIDE
                tok_base = page_base + t_in_page * 576
                scale_base = page_base + BLOCK_SIZE * 576 + t_in_page * 8

                # 7 groups x 64 NoPE elements -> UE8M0 scales + OCP FP8 E4M3FN.
                grp = tl.arange(0, 8)[:, None]
                lane = tl.arange(0, 64)[None, :]
                col_n = grp * 64 + lane
                valid_n = grp < 7
                v = tl.load(KV + token * 512 + col_n, mask=valid_n, other=0.0).to(tl.float32)
                amax = tl.max(tl.abs(v), axis=1)
                s_raw = tl.maximum(amax, 1e-4) / 448.0
                s_bits = s_raw.to(tl.uint32, bitcast=True)
                is_inf = (s_bits >> 23) >= 255
                has_mant = (s_bits & 0x007fffff) != 0
                exp_u32 = tl.where(is_inf, 255, ((s_bits >> 23) & 0xff) + has_mant.to(tl.uint32))
                exp_u32 = tl.minimum(tl.maximum(exp_u32, 1), 255)
                exp_u8 = tl.where(tl.arange(0, 8) < 7, exp_u32, 0).to(tl.uint8)
                tl.store(Cache + scale_base + tl.arange(0, 8), exp_u8)
                inv_scale = tl.where(
                    exp_u32 >= 255,
                    0.0,
                    ((254 - exp_u32) << 23).to(tl.float32, bitcast=True),
                )
                q_fp32 = tl.minimum(tl.maximum(v * inv_scale[:, None], -448.0), 448.0)
                q_u8 = q_fp32.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                tl.store(Cache + tok_base + col_n, q_u8, mask=valid_n)

                # 64 RoPE elements -> BF16 (128 bytes at tok_base + 448).
                r_col = tl.arange(0, 64)
                kv_r = tl.load(KV + token * 512 + 448 + r_col).to(tl.float32)
                kv_peer = tl.load(KV + token * 512 + 448 + (r_col ^ 1)).to(tl.float32)
                position = tl.load(Positions + token)
                r_idx = r_col // 2
                rcos = tl.load(CosSin + position * 64 + r_idx)
                rsin = tl.load(CosSin + position * 64 + 32 + r_idx)
                r_even = (r_col % 2) == 0
                r_ord = tl.where(r_even, tl.fma(kv_r, rcos, -kv_peer * rsin),
                                 tl.fma(kv_r, rcos, kv_peer * rsin))
                r_unf = kv_r * rcos + tl.where(r_even, -kv_peer * rsin, kv_peer * rsin)
                lane16 = r_col % 16
                plain = (lane16 == 0) | (lane16 == 13) | (lane16 == 15)
                r_val = tl.where(plain, r_unf, r_ord)
                tl.store(Cache.to(tl.pointer_type(tl.bfloat16)) + (tok_base + 448) // 2 + r_col,
                         r_val.to(tl.bfloat16))


@torch.inference_mode()
def qualify_qkv_split(device):
    """Compare Q RoPE and every KV cache byte with the installed fused op."""
    if not _fused_rope_enabled():
        return False
    device = torch.device(device)
    if device.type != 'cuda':
        return False
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    if getattr(torch.cuda.get_device_properties(device), 'gcnArchName', '').split(':')[0] != 'gfx938':
        return False
    if _NATIVE_BUILD_MATCHES or device in _qualified_devices:
        return True
    if device in _declined_devices:
        return False
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return False
        try:
            fused = _native_op()
            generator = torch.Generator(device=device).manual_seed(5924)
            angle = torch.randn((768, 32), device=device, dtype=torch.float32,
                                generator=generator)
            cos_sin = torch.cat((angle.cos(), angle.sin()), dim=1)
            for block_size in (32, 64):
                for rows in (1, 8, 48, 64, 192, 256):
                    q = torch.randn((rows, 64, 512), device=device, generator=generator).bfloat16()
                    kv = torch.randn((rows, 512), device=device, generator=generator).bfloat16()
                    positions = torch.arange(rows, device=device) * 3
                    slots = torch.arange(rows, device=device) * 2
                    slots[1::3] = -1
                    pages = max(4, (2 * rows + block_size - 1) // block_size)
                    for count, pitch in ((rows, 0), (rows // 2, 128)):
                        kv_case = kv
                        if rows == 64 and pitch == 0:
                            kv_case = kv.clone()
                            kv_case[0, 10] = float('inf')
                            kv_case[-1, 70] = float('-inf')
                        expected_backing = torch.full(
                            (pages, block_size * 584 + pitch), 17, dtype=torch.uint8, device=device)
                        actual_backing = expected_backing.clone()
                        expected_cache = expected_backing[:, :block_size * 584]
                        actual_cache = actual_backing[:, :block_size * 584].view(pages, block_size, 584)
                        expected_q = fused(q, kv_case, expected_cache, slots[:count], positions,
                                           cos_sin, 64, 1e-6, block_size, False, False, True, False)
                        actual_q = _split_qkv(q, kv_case, actual_cache, slots[:count], positions, cos_sin)
                        if (expected_q.shape != actual_q.shape or expected_q.dtype != actual_q.dtype
                                or not torch.equal(expected_q.view(torch.uint8), actual_q.view(torch.uint8))
                                or not torch.equal(expected_backing, actual_backing)):
                            _declined_devices.add(device)
                            _LOG.warning('HCU Q/KV split preflight differs from the installed fused op')
                            return False
        except torch.cuda.OutOfMemoryError:
            raise
        except (AttributeError, OSError, TypeError, ValueError, RuntimeError, TritonError) as error:
            _declined_devices.add(device)
            _LOG.warning('HCU Q/KV split preflight unavailable: %s', error)
            return False
    _qualified_devices.add(device)
    _LOG.info('HCU Q/KV split admitted after native preflight')
    return True


def split_qkv(q, kv, cache, slots, positions, cos_sin):
    if not supported(q, kv, cache, slots, positions, cos_sin):
        raise ValueError('Q/KV split is outside the verified gfx938 operator contract')
    return _split_qkv(q, kv, cache, slots, positions, cos_sin)


def _split_qkv(q, kv, cache, slots, positions, cos_sin):
    out = torch.empty_like(q)
    _q_kv_rope_fused_512[(q.shape[0], 17)](
        q, kv, positions, cos_sin, out, cache, slots,
        slots.shape[0], cache.stride(0), cache.shape[1],
        num_warps=4, enable_fp_fusion=False)
    return out


def try_attention_split(attention, q, kv, positions, attn_metadata):
    """Share the verified target schedule with eligible native draft layers."""
    if (isinstance(attn_metadata, dict) and not attention.use_pcp
            and not attention.kv_mxfp8 and not attention.accepts_unnormed_unroped_query
            and attention.n_local_heads == attention.padded_heads == 64):
        swa = attn_metadata.get(attention.swa_cache_layer.prefix)
        cache = attention.swa_cache_layer.kv_cache
        if (swa is not None and swa.block_size in (32, 64)
                and cache.dtype == torch.uint8 and cache.ndim > 0 and cache.shape[0] > 0
                and cache.numel() == cache.shape[0] * swa.block_size * 584):
            cache = cache.view(cache.shape[0], swa.block_size, 584)
            cos_sin = attention.rotary_emb.cos_sin_cache
            if supported(q, kv, cache, swa.slot_mapping, positions, cos_sin):
                return split_qkv(q, kv, cache, swa.slot_mapping, positions, cos_sin)
    return None


def _draft_qkv(self, q, kv, positions, attn_metadata):
    # Core 0.36 gives upstream kernels first refusal, including after rebinding.
    if self.akr is not None:
        return self._hcu_native_qkv(q, kv, positions, attn_metadata)
    value = try_attention_split(self, q, kv, positions, attn_metadata)
    if value is not None:
        return value
    return self._hcu_native_qkv(q, kv, positions, attn_metadata)


def bind_dspark_qkv(model):
    """Bind only unmodified native draft instances; context-KV stays native."""
    if (not torch.cuda.is_available()
            or DeepseekV4Attention._fused_qnorm_rope_kv_insert is not _NATIVE_QKV
            or not qualify_qkv_split(torch.device('cuda', torch.cuda.current_device()))):
        return 0
    count = 0
    for layer in model.layers:
        attention = layer.attn
        if (type(attention) is not DeepseekV41ROCMAiterMLAAttention
                or getattr(attention, "akr", None) is not None):
            continue
        method = attention._fused_qnorm_rope_kv_insert
        if getattr(method, '__func__', None) is _draft_qkv:
            count += 1
        elif getattr(method, '__func__', None) is _DRAFT_QKV:
            attention._hcu_native_qkv = method
            attention._fused_qnorm_rope_kv_insert = MethodType(_draft_qkv, attention)
            count += 1
    return count
