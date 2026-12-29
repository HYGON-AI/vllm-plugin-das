"""Exact gfx936 BF16 LayerNorm and dynamic symmetric INT8 operands."""
from functools import cache
import ctypes
import os
from pathlib import Path

import torch
from vllm.logger import init_logger

from vllm_hcu.patch.worker.op_opt._common import declared_forward, has_vision_call_override

logger = init_logger("vllm." + __name__)
_LAYER_NORM_FORWARD = declared_forward(torch.nn.LayerNorm)


@cache
def _gfx936(device):
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx936"


def supports(norm, x, projection):
    if os.environ.get("VLLM_HCU_VISION_NORM_QUANT", "0") != "1":
        return False
    if not (
        type(norm) is torch.nn.LayerNorm
        and torch.nn.LayerNorm.forward is _LAYER_NORM_FORWARD
        and not has_vision_call_override(norm)
        and norm.normalized_shape == (1152,)
        and norm.eps == 1e-6
        and not norm._forward_hooks
        and not norm._forward_pre_hooks
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not torch.is_grad_enabled()
        and x.ndim in (2, 3)
        and x.shape[-1] == 1152
        and 0 < x.numel() // 1152 <= 524280
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
    ):
        return False
    for parameter in [norm.weight, norm.bias]:
        if not (
            isinstance(parameter, torch.Tensor)
            and parameter.shape == (1152,)
            and parameter.dtype == x.dtype
            and parameter.device == x.device
            and parameter.is_contiguous()
        ):
            return False
    from vllm_hcu.platforms import envs as henvs
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import CompressedTensorsW8A8Int8

    method = getattr(projection, "quant_method", None)
    scheme = getattr(projection, "scheme", None)
    if not (
        henvs.custom_quantization_gemm_enabled()
        and (henvs.VLLM_HCU_USE_FUSED_SILU_MUL_QUANT or henvs.VLLM_HCU_USE_FUSED_RMS_QUANT)
        and getattr(projection, "tp_size", None) == 1
        and not projection._forward_hooks
        and not projection._forward_pre_hooks
        and type(method).__name__ == "SlimQuantW4A8Int8LinearMethod"
        and type(method).__module__ == "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8"
        and callable(getattr(method, "supports_quanted_inputs", None))
        and method.supports_quanted_inputs()
        and isinstance(scheme, CompressedTensorsW8A8Int8)
        and callable(getattr(scheme, "supports_quanted_inputs", None))
        and scheme.supports_quanted_inputs()
        and not getattr(scheme, "is_static_input_scheme", True)
        and getattr(scheme, "input_symmetric", False)
    ):
        return False
    return _gfx936(x.device) and _library_available()


@cache
@torch.compiler.assume_constant_result
def _library_available():
    """Optional process-static native capability, resolved outside the graph."""
    try:
        _library()
    except (OSError, RuntimeError, AttributeError) as exc:
        logger.warning_once("HCU vision LayerNorm fusion unavailable; using original LayerNorm: %s", exc)
        return False
    return True


@cache
def _library():
    path = Path(__file__).with_name("_vision_norm_quant_gfx936.so")
    if not path.is_file():
        raise RuntimeError(f"Build the qualified gfx936 vision norm library first: {path}")
    library = ctypes.CDLL(str(path))
    for name in ("launch_vision_norm_quant", "launch_vision_norm_quant_waves"):
        launch = getattr(library, name)
        launch.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_void_p]
        launch.restype = ctypes.c_int
    return library


@torch.library.custom_op("vllm_hcu::vision_layer_norm_quant", mutates_args=())
def vision_layer_norm_quant(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (x.dtype == weight.dtype == bias.dtype == torch.bfloat16 and x.is_cuda
            and x.shape[-1] == 1152 and x.is_contiguous()
            and weight.shape == bias.shape == (1152,) and weight.is_contiguous()
            and bias.is_contiguous() and x.device == weight.device == bias.device):
        raise ValueError("vision_layer_norm_quant requires contiguous gfx936 BF16 width1152")
    if not _gfx936(x.device):
        raise ValueError("vision_layer_norm_quant is qualified only on gfx936")
    output = torch.empty_like(x)
    quanted = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    rows = x.numel() // 1152
    single_wave = rows >= 1024 and os.environ.get("VLLM_HCU_VISION_NORM_WAVES", "0") == "1"
    if rows:
        mean, rstd = torch.empty_like(scale), torch.empty_like(scale)
        # Pack4 loads require 8-byte alignment even for contiguous views.
        # Keep address checks inside the real custom op, outside Dynamo.
        inputs = [x, weight, bias]
        pointers = [t.data_ptr() for t in inputs]
        for index, ptr in enumerate(pointers):
            if ptr % 8:
                inputs[index] = inputs[index].clone(memory_format=torch.contiguous_format)
                pointers[index] = inputs[index].data_ptr()
        pointers.extend(t.data_ptr() for t in (output, quanted, scale, mean, rstd))
        with torch.cuda.device(x.device):
            library = _library()
            launch = library.launch_vision_norm_quant_waves if single_wave else library.launch_vision_norm_quant
            status = launch(
                *pointers, rows, torch.cuda.current_stream(x.device).cuda_stream)
        if status:
            raise RuntimeError(f"vision_layer_norm_quant HIP launch failed: {status}")
    logger.info_once("HCU vision LayerNorm INT8 quant fusion selected")
    if single_wave:
        logger.info_once("HCU vision LayerNorm single wave reduction selected")
    if os.environ.get("VLLM_HCU_VISION_NORM_QUANT_AUDIT", "0") == "1":
        logger.info("HCU vision LayerNorm INT8 audit rows=%d waves=%d", rows, 1 if single_wave else 4)
    return output, quanted, scale


@vision_layer_norm_quant.register_fake
def _fake(x, weight, bias):
    return (torch.empty_like(x), torch.empty_like(x, dtype=torch.int8),
            torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32))


def apply_or_original(norm, x, projection):
    if supports(norm, x, projection):
        output, quanted, scale = vision_layer_norm_quant(x, norm.weight, norm.bias)
        return output, (quanted, scale)
    return norm(x), None
