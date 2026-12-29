# SPDX-License-Identifier: Apache-2.0
"""Compiled-only sigmoid + dynamic INT8, after the original gate-attention leaf."""
import os
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _gate29_quantize(A, G, Q, S, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    offset = row * WIDTH + tl.arange(0, WIDTH)
    a = tl.load(A + offset).to(tl.float32)
    gate = tl.load(G + offset).to(tl.float32)
    value = (a * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(value), axis=0)
    denom = tl.where(amax == 0.0, 1.0, amax)
    tl.store(Q + offset, libdevice.nearbyint(value * (127.0 / denom)).to(tl.int8))
    tl.store(S + row, amax / 127.0)


@triton.jit
def _pointwise_ref29(A, G, OUT, BLOCK: tl.constexpr):
    # Generated Inductor graph rounds once to BF16 after the product.
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + offset).to(tl.float32)
    gate = tl.load(G + offset).to(tl.float32)
    tl.store(OUT + offset, a * tl.sigmoid(gate))


_ENABLED = os.getenv("HCU_HY4_FLASH_GATE29") == "1"
_CHECK = os.getenv("HCU_HY4_FLASH_GATE29_CHECK") == "1"
_HITS = set()


def enabled(config, overlap):
    if not _ENABLED:
        return False
    from vllm.config import CompilationMode
    p = config.parallel_config
    t = config.kv_transfer_config
    if not (overlap and p.prefill_context_parallel_size == 4
            and not getattr(p, "enable_dbo", False)
            and not getattr(p, "use_ubatching", False)
            and config.compilation_config.mode == CompilationMode.VLLM_COMPILE
            and t is not None and t.kv_role == "kv_producer"
            and config.model_config.quantization == "compressed-tensors"
            and config.model_config.hf_text_config.model_type == "hy_v4_flash"
            and config.model_config.dtype == torch.bfloat16
            and config.cache_config.cache_dtype == "fp8_ds_mla"
            and config.speculative_config is None and config.lora_config is None):
        raise ValueError("Gate29 requires compiled PCP4 W4A8 producer with gate overlap")
    return True


def _fake(x, gate):
    return torch.empty_like(x, dtype=torch.int8), x.new_empty((x.shape[0], 1), dtype=torch.float32)


def _ref(x, gate, codes, scales):
    values = torch.empty_like(x)
    _pointwise_ref29[(x.numel() // 4096,)](
        x, gate, values, 4096, num_warps=4, num_stages=1, enable_fp_fusion=True)
    if x.shape[1] == 8192:
        # Match the DSA compiled path, including the HCU bridge.
        torch.ops.hcu_adapter.vllm_lightop_compiled_int8_quant.default(codes, values, scales)
    else:
        torch.ops._C.dynamic_scaled_int8_quant.default(codes, values, scales, None)


def _verify(x, gate, codes, scales):
    # Bound temporary check memory even for the startup dummy batch.
    for lo in range(0, x.shape[0], 512):
        part = slice(lo, lo + 512)
        a, b = x[part], gate[part]
        q, s = _fake(a, b)
        _ref(a, b, q, s)
        if not (torch.equal(q, codes[part]) and torch.equal(
                s.view(torch.uint8), scales[part].view(torch.uint8))):
            raise RuntimeError(f"Gate29 INT8 or scale mismatch at row block {lo}")


def _impl(x: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = x.shape
    if not (k in (8192, 16384) and gate.shape == x.shape and x.is_cuda
            and x.device == gate.device and x.dtype == gate.dtype == torch.bfloat16
            and x.is_contiguous() and gate.is_contiguous()):
        raise ValueError("Unexpected Gate29 input")
    codes, scales = _fake(x, gate)
    if not n:
        return codes, scales
    props = torch.cuda.get_device_properties(x.device)
    if not (1024 <= n <= 16384 and getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"
            and props.multi_processor_count == 64):
        _ref(x, gate, codes, scales)
        return codes, scales
    _gate29_quantize[(n,)](x, gate, codes, scales, k,
                            num_warps=4, num_stages=1, enable_fp_fusion=True)
    if k not in _HITS and not torch.cuda.is_current_stream_capturing():
        if _CHECK:
            _verify(x, gate, codes, scales)
        print(f"HY4_GATE29_COMPILED_HIT pid={os.getpid()} rows={n} width={k} check={_CHECK}",
              flush=True)
        _HITS.add(k)
    return codes, scales


direct_register_custom_op("hcu_hyv4_flash_gate29", _impl, fake_impl=_fake)


def project(layer, x, gate):
    from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel
    kernel = getattr(getattr(layer, "scheme", None), "kernel", None)
    if (x.ndim != 2 or x.shape[1] not in (8192, 16384)
            or x.dtype != torch.bfloat16 or gate.dtype != x.dtype
            or not x.is_cuda or not x.is_contiguous() or not gate.is_contiguous()
            or type(kernel) is not TritonInt8ScaledMMLinearKernel
            or layer.tp_size != 1 or layer.bias is not None or not layer.input_is_parallel
            or "apply_weights" in kernel.__dict__ or kernel.config.is_static_input_scheme
            or not kernel.config.input_symmetric or not kernel.config.is_channelwise):
        return None
    w, ws, ins, inz, azp = kernel._get_layer_params(layer)
    if (ins is not None or inz is not None or azp is not None or w.dtype != torch.int8
            or w.shape != (x.shape[1], 3072) or ws.dtype != torch.float32 or ws.numel() != 3072):
        return None
    codes, scales = torch.ops.vllm.hcu_hyv4_flash_gate29(x, gate)
    return torch.ops.vllm.int8_scaled_mm_func(codes, w, scales, ws, torch.bfloat16, None)
