# SPDX-License-Identifier: Apache-2.0
"""Default-OFF, bounded Qwen4 FP8 prefill GEMM2-only BoltOps bridge.

First supported eager call prepares once, before graphs. Explicit prepare(device)
is also available. Graph-first without prior preparation is an error.
No sort/quant/activation/sum replacement; no packed weights or request cache.
"""
import os

import torch

FLAG = 'HCU_QWEN4_FP8_PREFILL_MOE_BOLT_GEMM2'
BACKEND_SHA256 = '2e502ab7ec0b8d28c618c92f58c8efe59963e27d12ead25fd73f519714ead53e'
NATIVE_CONFIG = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128,
                     GROUP_SIZE_M=1, SPLIT_K=1, num_warps=4, num_stages=1)
_prepared = {}
_calls = {}


def enabled():
    return os.getenv(FLAG, '0') == '1'


def prepare(device):
    """Import/validate only on opt-in; warm actual shapes eagerly before capture.

    No GPU allocation or JIT launch here. Existing rounded-LUT prepare is separate.
    Refuse unqualified backend source or architecture rather than silently drift.
    """
    if not enabled():
        return audit()
    from pathlib import Path
    import hashlib
    import importlib

    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('Bolt GEMM2 requires a CUDA/HIP device')
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Prepare Bolt GEMM2 before graph capture')
        props = torch.cuda.get_device_properties(device)
        if not getattr(props, 'gcnArchName', '').startswith('gfx938'):
            raise RuntimeError('Bolt GEMM2 qualified only on gfx938')
    backend = importlib.import_module('boltops.fused_moe.triton.moe_op')
    if hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest() != BACKEND_SHA256:
        raise RuntimeError('Bolt GEMM2 backend source differs from qualified pilot')
    if backend._USE_MOE_PERSISTENT_KERNEL:
        raise RuntimeError('Bolt GEMM2 requires non-persistent native-tile kernel')
    _prepared[device] = backend
    return audit()


def _supported(a, b, c, asc, bsc, weights, ids, sorted_ids, expert_ids,
               padded, config):
    # Metadata-only guards: no GPU reads, synchronization, packing, or launches.
    if ids.ndim != 2 or ids.shape[0] not in ((8192, 8195, 16384) if os.getenv('HCU_QWEN4_FP8_MIXED8195_MOE', '0') == '1' else (8192, 16384)):
        return False
    m = ids.shape[0]
    capacity = m * 8 + 256 * 127  # native sort upper bound, BM128
    return (
        config == NATIVE_CONFIG
        and ids.shape == weights.shape == (m, 8)
        and ids.dtype in (torch.int32, torch.int64)
        and weights.dtype == torch.float32
        and a.shape == (m * 8, 512) and b.shape == (256, 2048, 512)
        and a.dtype == b.dtype == torch.float8_e4m3fn
        and c.shape == (m, 8, 2048) and c.dtype == torch.bfloat16
        and asc.shape == (m * 8, 1) and bsc.shape == (256, 2048, 1)
        and asc.dtype == bsc.dtype == torch.float32
        and sorted_ids.shape == (capacity,) and sorted_ids.dtype == torch.int32
        and expert_ids.shape == ((capacity + 127) // 128,)
        and expert_ids.dtype == torch.int32
        and padded.shape == (1,) and padded.dtype == torch.int32
        and a.is_cuda
        and all(t.device == a.device and t.is_contiguous() for t in
                (a, b, c, asc, bsc, weights, ids, sorted_ids, expert_ids, padded))
    )


def try_gemm2(a, b, c, asc, bsc, weights, ids, sorted_ids, expert_ids,
              padded, config):
    """False => original native GEMM2, with no Bolt import/allocation/launch.

    Called only inside the existing TritonExperts/SILU prefill contract. Never
    catches runtime kernel errors or silently reruns a partially executed GEMM.
    """
    if not enabled():
        return False
    if not _supported(a, b, c, asc, bsc, weights, ids, sorted_ids,
                      expert_ids, padded, config):
        return False
    backend = _prepared.get(a.device)
    if backend is None:
        # Normal vLLM profile_run reaches M16384 eagerly before graph capture.
        # Never import/hash/prepare inside capture, even on first supported call.
        with torch.cuda.device(a.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Bolt GEMM2 graph-first requires eager warmup or cold-start prepare(device) before capture')
        prepare(a.device)
        backend = _prepared[a.device]
    if backend._USE_MOE_PERSISTENT_KERNEL:
        return False
    from vllm.triton_utils import tl

    backend.fused_moe(
        a, b, c, asc, bsc, None, weights, ids, sorted_ids, None, expert_ids,
        padded, True, 1, config=config,
        ck_sorting=False, c_sorted=False, a_sorted=False,
        bottom_a_use_mls_load=False, scale_bias_with_routed_weight=False,
        naive_block_assignment=False, compute_type=tl.bfloat16,
        use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
        use_int4_w4a16=False, per_channel_quant=True, block_shape=None,
        B_bias=None,
    )
    key = str(ids.shape[0])
    _calls[key] = _calls.get(key, 0) + 1
    return True


def audit():
    return dict(enabled=enabled(), default_off=True, expert_M=[8192, 16384],
                stage='GEMM2-only', config=dict(NATIVE_CONFIG),
                prepared_devices=[str(d) for d in _prepared], calls=dict(_calls),
                calls_scope='Python dispatch, not graph replay',
                backend_sha256=BACKEND_SHA256, extra_persistent_gpu_bytes=0,
                request_cache=False, decode_native=True,
                fp8_dtype='float8_e4m3fn', scales='FP32 token/channelwise',
                input_quant_activation_sort_sum_native=True)


def audit_mixed8195_candidate():
    return dict(flag="HCU_QWEN4_FP8_MIXED8195_MOE", enabled=os.getenv("HCU_QWEN4_FP8_MIXED8195_MOE", "0") == "1", candidate_rows=[8195], numeric_qualified=False, model_qualified=False, default_off=True)
