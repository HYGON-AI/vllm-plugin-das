# SPDX-License-Identifier: Apache-2.0
"""gfx938 launch profiles for upstream Qwen4 paged sparse attention kernels."""

import os
from functools import wraps
import torch
import triton
from vllm.models.qwen4_exp.amd.ops import qsa as upstream

_m3_launch_profiles = {}
_gfx938_fp8_f32_barrier = False
_fp8_f32_barrier_stats = {'calls': 0, 'max_query_rows': 0}

def qsa_launch_audit():
    from .low_latency_qsa_predecoded import audit as predecoded_audit
    from .low_latency_qsa_headpack_native import audit as indexer_audit
    from .low_latency_qsa_launch_fusion import audit as launch_fusion_audit
    return {'m3_splits': int(os.getenv('HCU_QWEN4_QSA_M3_SPLITS','16')),
            'scope':'Python eager/graph-capture launch profiles; graph replay does not rerun counters',
            'profiles':list(_m3_launch_profiles.values()),
            'headpack_native':indexer_audit(), 'launch_fusion':launch_fusion_audit(),
            'predecoded':predecoded_audit(),
            'fp8_f32_barrier': {
                'requested': os.getenv('HCU_QWEN4_QSA_FP8_F32_BARRIER', '1') == '1',
                'architecture_qualified': _gfx938_fp8_f32_barrier,
                'counts_scope': 'Python eager/capture calls; excludes graph replays',
                'extra_kv_workspace_bytes': 0,
                **_fp8_f32_barrier_stats,
            }}



def qsa_launch(q, k, v, idx, table, req, out=None, bn=32, ns=32, nw=4, bm=16, partial_kernel=None, gfx936_profile=False):
    if out is None:
        out = torch.empty_like(q)
    rows, heads, dim = q.shape
    use_fp8_f32_barrier = (
        not gfx936_profile and _gfx938_fp8_f32_barrier
        and k.dtype == torch.float8_e4m3fn
        and os.getenv('HCU_QWEN4_QSA_FP8_F32_BARRIER', '1') == '1'
    )
    if use_fp8_f32_barrier:
        _fp8_f32_barrier_stats['calls'] += 1
        _fp8_f32_barrier_stats['max_query_rows'] = max(
            _fp8_f32_barrier_stats['max_query_rows'], rows)
    # Apply inside the shared launcher so the fused merge/gate path uses
    # the same profiles as the ordinary launch. Keep native FP8 cache pages.
    # gfx936 has separately qualified split/precision profiles. Do not let
    # gfx938 launch retuning or its FP16-PV prefill override that dispatch.
    if (not gfx936_profile and k.dtype == torch.float8_e4m3fn and k.shape[1] == 2144
            and idx.shape[1] in (2050, 2051)):
        if rows == 3:
            bn, ns = 64, 32
        elif 32 < rows <= 64:
            bn, ns = 64, 4
    # Deterministic Qwen4 selection packs valid tokens before its -1 tail.
    # Use an independent large-prefill kernel; keep decode kernels and their
    # compiled artifacts unchanged (the qualified decode grid is <=512 rows).
    if (not gfx936_profile and rows > 512 and ns == 1 and idx.shape[1] == 2051
            and k.dtype == torch.float8_e4m3fn and k.shape[1] == 2144
            and os.getenv('HCU_QWEN4_QSA_DETERMINISTIC', '0') == '1'
            and os.getenv('HCU_QWEN4_QSA_PREFILL_SKIP_EMPTY_TAIL', '1') == '1'):
        from .low_latency_qsa_prefill import prefill_attention
        return prefill_attention(q, k, v, idx, table, req, out, use_fp8_f32_barrier)
    kv = k.shape[2]
    tiles = triton.cdiv(idx.shape[1], bn)
    ns = min(ns, 1 << (tiles.bit_length() - 1))
    partial = (
        torch.empty((ns, *q.shape), dtype=torch.float32, device=q.device)
        if ns > 1
        else out
    )
    lse = (
        torch.empty((ns, rows, heads), dtype=torch.float32, device=q.device)
        if ns > 1
        else out
    )
    kernel = (upstream._qsa_sparse_paged_gqa_splitk_kernel
              if partial_kernel is None else partial_kernel)
    # Only the upstream/new gfx938 kernel accepts this new constexpr.
    # Preserve the existing gfx936 custom-kernel ABI and arithmetic.
    kernel_options = (dict(USE_FP8_F32_BARRIER=use_fp8_f32_barrier)
                      if partial_kernel is None else {})
    kernel[(rows, kv, ns)](
        q,
        k,
        v,
        idx,
        table,
        req,
        partial,
        lse,
        out,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        idx.stride(0),
        table.stride(0),
        out.stride(0),
        out.stride(1),
        rows,
        k.shape[0],
        table.shape[0],
        TOPK=idx.shape[1],
        PAGE_SIZE=k.shape[1],
        PAGE_TABLE_WIDTH=table.shape[1],
        GROUP_SIZE=heads // kv,
        HEAD_DIM=dim,
        NUM_QUERY_HEADS=heads,
        NUM_SPLITS=ns,
        NUM_TILES=tiles,
        BLOCK_M=bm,
        BLOCK_N=bn,
        IS_FP8=k.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz),
        **kernel_options,
        num_warps=nw,
        num_stages=1,
    )
    if ns > 1:
        upstream._qsa_merge_splitk_kernel[(rows, heads)](
            partial,
            lse,
            out,
            out.stride(0),
            out.stride(1),
            rows,
            HEAD_DIM=dim,
            NUM_QUERY_HEADS=heads,
            NUM_SPLITS=ns,
            BLOCK_SPLITS=triton.next_power_of_2(ns),
            num_warps=2,
            num_stages=1,
        )
    return out


def enable_qwen4_qsa_profile():
    global _gfx938_fp8_f32_barrier
    from .low_latency_gfx936 import enable_qsa_profile
    enable_qsa_profile()
    from .low_latency_qsa_headpack_native import enable
    enable()
    from vllm import envs

    if envs.VLLM_BATCH_INVARIANT or os.getenv("HCU_QWEN4_QSA_PROFILE", "1") != "1":
        return
    if torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx938":
        return
    # Set before the fused launcher copies this module's globals.
    _gfx938_fp8_f32_barrier = True
    from .low_latency_qsa_launch_fusion import enable as enable_launch_fusion
    enable_launch_fusion()
    original = upstream.qsa_sparse_paged_attention
    if getattr(original, "_hcu_gfx938_profile", False):
        return

    @wraps(original)
    def profiled(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, out=None
    ):
        tensors = (q, k_cache, v_cache, logical_indices, block_table, token_to_req)
        supported = (
            all(t.is_cuda and t.device == q.device for t in tensors)
            and q.ndim == 3
            and q.shape[0] > 0
            and q.shape[1:] == (16, 256)
            and q.dtype == torch.bfloat16
            and q.stride(2) == 1
            and k_cache.ndim == 4
            and v_cache.shape == k_cache.shape
            and k_cache.shape[0] > 0
            and k_cache.shape[1] > 0
            and k_cache.shape[2:] == (2, 256)
            and ((k_cache.dtype == v_cache.dtype
                  and k_cache.dtype in (torch.bfloat16, torch.float8_e4m3fn))
                 or (os.getenv("HCU_QWEN4_QSA_PREDECODED", "0") == "1"
                     and k_cache.dtype == torch.bfloat16
                     and v_cache.dtype == torch.float16))
            and k_cache.stride(3) == v_cache.stride(3) == 1
            and logical_indices.ndim == 2
            and logical_indices.shape[0] == q.shape[0]
            and logical_indices.shape[1] > 0
            and logical_indices.stride(1) == 1
            and block_table.ndim == 2
            and all(block_table.shape)
            and block_table.stride(1) == 1
            and token_to_req.shape == (q.shape[0],)
            and token_to_req.stride(0) == 1
            and logical_indices.dtype
            == block_table.dtype
            == token_to_req.dtype
            == torch.int32
            and (
                out is None
                or (
                    out.shape == q.shape
                    and out.dtype == q.dtype
                    and out.device == q.device
                    and out.stride(2) == 1
                )
            )
        )
        if not supported:
            return original(
                q, k_cache, v_cache, logical_indices, block_table, token_to_req, out
            )
        # A padded head group enables matrix instructions. Four query rows
        # cover BS1 verification with three MTP draft tokens.
        if q.shape[0] == 1:
            bn, ns = 32, 32
        elif q.shape[0] <= 4:
            bn, ns = 64, 16
        elif q.shape[0] <= 8:
            bn, ns = 64, 8
        elif q.shape[0] <= 32:
            bn, ns = 64, 4
        else:
            bn, ns = 64, 1
        if (os.getenv('HCU_QWEN4_QSA_M3_SPLITS','16') == '32'
                and q.shape[0] == 3 and logical_indices.shape[1] in (2050,2051)
                and k_cache.shape[1] == 2176 and k_cache.dtype == torch.float8_e4m3fn):
            bn, ns = 64, 32
            key = (tuple(q.shape), tuple(q.stride()), logical_indices.shape[1], tuple(k_cache.stride()))
            if key not in _m3_launch_profiles:
                _m3_launch_profiles[key] = dict(q_shape=list(q.shape),q_stride=list(q.stride()),
                    index_width=logical_indices.shape[1], k_shape=list(k_cache.shape),
                    k_stride=list(k_cache.stride()),v_stride=list(v_cache.stride()),
                    bn=bn,ns=ns,warps=4,bm=16,eager_or_capture_calls=0)
            _m3_launch_profiles[key]['eager_or_capture_calls'] += 1
        launch = qsa_launch
        if (os.getenv('HCU_QWEN4_QSA_SHORT_TAIL','0') == '1'
                and q.shape[0] == 4 and logical_indices.shape[1] == 2051
                and k_cache.shape[1] == 2176 and k_cache.dtype == torch.float8_e4m3fn):
            from .low_latency_qsa_tail_candidate import qsa_launch as launch
        return launch(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            out=out,
            bn=bn,
            ns=ns,
            nw=4,
            bm=16,
        )

    profiled._hcu_gfx938_profile = True
    upstream.qsa_sparse_paged_attention = profiled
    from vllm.logger import init_logger

    init_logger("vllm.hcu_qwen4").info(
        "Enabled HCU Qwen4 gfx938 QSA matrix-tile profiles"
    )
