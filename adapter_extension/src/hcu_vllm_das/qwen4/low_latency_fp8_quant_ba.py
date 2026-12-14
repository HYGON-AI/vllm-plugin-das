"""Opt-in small-row FP8 input quantization and BF16 BA projection."""
import torch
import triton
import triton.language as tl


@triton.jit
def _quant_ba(X, W, Q, S, BA, M: tl.constexpr, N: tl.constexpr,
              SX: tl.constexpr, BN: tl.constexpr):
    group = tl.program_id(0)
    k = tl.arange(0, 2048)
    if group < M:
        x = tl.load(X + group * SX + k).to(tl.float32)
        maximum = tl.max(tl.abs(x), 0)
        scale = tl.maximum(tl.div_rn(maximum, 448.0), 4.359654017857143e-06)
        q = tl.minimum(tl.maximum(x * tl.div_rn(1.0, scale), -448.0), 448.0)
        tl.store(Q + group * 2048 + k, q)
        tl.store(S + group, scale)
    else:
        n = (group - M) * BN + tl.arange(0, BN)
        w = tl.load(W + n[:, None] * 2048 + k[None, :], n[:, None] < N, 0).to(tl.float32)
        for token in tl.static_range(M):
            x = tl.load(X + token * SX + k).to(tl.float32)
            value = tl.sum(w * x[None, :], 1)
            tl.store(BA + token * N + n, value, n < N)


def project(x, w, *, bn=2, warps=4, resources=None):
    m, k = x.shape
    assert 1 <= m <= 4 and k == 2048 and w.shape == (64, 2048)
    assert x.dtype == w.dtype == torch.bfloat16 and x.stride(1) == 1 and w.is_contiguous()
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    ba = x.new_empty((m, 64))
    compiled = _quant_ba[(m + triton.cdiv(64, bn),)](
        x, w, q, scale, ba, m, 64, x.stride(0), bn,
        num_warps=warps, enable_fp_fusion=False)
    if resources is not None:
        resources.update(registers=compiled.n_regs, spills=compiled.n_spills, shared=compiled.metadata.shared)
    return q, scale, ba


_selected = {}


def try_project(x, ba, quantizer):
    import os
    if os.getenv('HCU_QWEN4_FP8_QUANT_BA', '0') != '1':
        return None
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from .low_latency_fp8_quant import SmallQuantFP8
    if not (not envs.VLLM_BATCH_INVARIANT and x.ndim == 2
            and 2 <= x.shape[0] <= 4 and x.shape[1] == 2048
            and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
            and type(quantizer) is SmallQuantFP8
            and type(ba.quant_method) is UnquantizedLinearMethod
            and ba.bias is None and ba.weight.shape == (64, 2048)
            and ba.weight.dtype == torch.bfloat16 and ba.weight.is_contiguous()
            and ba.weight.device == x.device):
        return None
    value = project(x, ba.weight, bn=1, warps=4)
    key = str(x.shape[0])
    _selected[key] = _selected.get(key, 0) + 1
    return value


def audit():
    import os
    return dict(enabled=os.getenv('HCU_QWEN4_FP8_QUANT_BA','0') == '1',
                selected_m=dict(_selected), counts_scope='Python eager/capture calls',
                ba_accumulation='FP32 reduction; BF16 output; rounding can differ from native GEMM',
                quantization='Exact existing small FP8 per-token quantization',
                persistent_cache_bytes=0)
