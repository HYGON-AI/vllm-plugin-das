# SPDX-License-Identifier: Apache-2.0
"""Use verified small-width, per-row quantizers for Q-B and shared FFN only."""
import os
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _dense_int8_kernel(A, Q, S, ROWS, WIDTH:tl.constexpr, BLOCK:tl.constexpr,
                       TILE:tl.constexpr, SILU:tl.constexpr):
    r = tl.program_id(0) * TILE + tl.arange(0, TILE)
    i = tl.arange(0, BLOCK)
    valid = (r[:, None] < ROWS) & (i[None,:] < WIDTH)
    off = r[:,None] * WIDTH + i[None,:]
    if SILU:
        ix = r[:,None] * WIDTH * 2 + i[None,:]
        g = tl.load(A + ix, mask=valid, other=0.).to(tl.float32)
        u = tl.load(A + ix + WIDTH, mask=valid, other=0.).to(tl.float32)
        val = ((g / (libdevice.exp(-g) + 1.0)) * u).to(tl.bfloat16).to(tl.float32)
    else:
        val = tl.load(A + off, mask=valid, other=0.).to(tl.float32)
    amax = tl.max(tl.abs(val), axis=1)
    denom = tl.where(amax == 0.0, 1.0, amax)
    tl.store(Q + off, libdevice.nearbyint(val * (127.0 / denom)[:,None]).to(tl.int8), mask=valid)
    tl.store(S + r, amax / 127.0, mask=r < ROWS)



_ENABLED = os.getenv("HCU_HY4_FLASH_DENSE_V2") == "1"
_CHECK = os.getenv("HCU_HY4_FLASH_DENSE_V2_CHECK") == "1"
_HITS = set()


def enabled(config):
    if not _ENABLED:
        return False
    from vllm.config import CompilationMode
    t = config.kv_transfer_config
    p = config.parallel_config
    if not (
        (config.additional_config or {}).get("hy4_flash_pcp") is True
        and p.enable_expert_parallel and p.prefill_context_parallel_size == 4
        and p.tensor_parallel_size == p.pipeline_parallel_size == 1
        and p.data_parallel_size == p.decode_context_parallel_size == 1
        and not getattr(p, "enable_dbo", False) and not getattr(p, "use_ubatching", False)
        and config.compilation_config.mode == CompilationMode.VLLM_COMPILE
        and config.compilation_config.cudagraph_mode.has_piecewise_cudagraphs()
        and t is not None and t.kv_role == "kv_producer"
        and config.model_config.quantization == "compressed-tensors"
        and config.model_config.hf_text_config.model_type == "hy_v4_flash"
        and config.model_config.dtype == torch.bfloat16
        and config.cache_config.cache_dtype == "fp8_ds_mla"
        and config.speculative_config is None and config.lora_config is None
    ):
        raise ValueError("Dense V2 requires compiled PCP4 W4A8 HY4-Flash P producer")
    return True


def _dense_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q, s = _dense_fake(x)
    rows, width = x.shape
    if rows == 0:
        return q, s
    if rows < 1024 or rows > 65536 or width not in (1024,1536,3072):
        torch.ops._C.dynamic_scaled_int8_quant.default(q, x, s, None)
        return q, s
    tile = 1 if width == 3072 else 2
    _dense_int8_kernel[(triton.cdiv(rows, tile),)](
        x, q, s, rows, width, triton.next_power_of_2(width), tile, False,
        num_warps=tile, num_stages=1, enable_fp_fusion=True)
    if not torch.cuda.is_current_stream_capturing() and rows <= 16384 and width not in _HITS:
        if _CHECK:
            rq, rs = _dense_fake(x)
            torch.ops._C.dynamic_scaled_int8_quant.default(rq, x, rs, None)
            if not (torch.equal(q, rq) and torch.equal(s, rs)):
                raise RuntimeError("Dense V2 did not match native INT8")
        print("HY4_DENSE_V2_COMPILED_HIT rows=%d width=%d check=%s" %
              (rows, width, _CHECK), flush=True)
        _HITS.add(width)
    return q, s


def _dense_fake(x):
    return (torch.empty_like(x, dtype=torch.int8),
            x.new_empty((x.shape[0], 1), dtype=torch.float32))


direct_register_custom_op("hcu_hyv4_flash_dense_quant_v2", _dense_impl,
                          fake_impl=_dense_fake)


def _linear(layer, x):
    from vllm.model_executor.kernels.linear.scaled_mm.triton import (
        TritonInt8ScaledMMLinearKernel,
    )
    kernel = getattr(getattr(layer, "scheme", None), "kernel", None)
    if (type(kernel) is not TritonInt8ScaledMMLinearKernel or x.ndim != 2
            or x.shape[1] not in (1024,1536,3072)
            or not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or layer.tp_size != 1 or layer.bias is not None
            or "apply_weights" in kernel.__dict__
            or kernel.config.is_static_input_scheme or not kernel.config.input_symmetric
            or not kernel.config.is_channelwise):
        return layer(x)[0]
    w, ws, ins, inz, azp = kernel._get_layer_params(layer)
    if (ins is not None or inz is not None or azp is not None
            or w.dtype != torch.int8 or w.shape[0] != x.shape[1]
            or ws.dtype != torch.float32 or ws.numel() != w.shape[1]):
        return layer(x)[0]
    q, s = torch.ops.vllm.hcu_hyv4_flash_dense_quant_v2(x)
    return torch.ops.vllm.int8_scaled_mm_func(q, w, s, ws, torch.bfloat16, None)


def shared(experts, x):
    inter = _linear(experts.gate_up_proj, x)
    return _linear(experts.down_proj, experts.act_fn(inter))
