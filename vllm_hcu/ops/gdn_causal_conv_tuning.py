"""Measured launch geometry for Qwen BF16 channel-last causal-conv on gfx936."""
import ast
import functools
import inspect
import os
import sys
from textwrap import dedent

import torch
from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)


@functools.lru_cache(maxsize=4)
def _gfx936(device):
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx936"


def _variant(original, tile, warps):
    # Qwen's imported alias may be a plain proxy, even with copied metadata.
    # Only rewrite the function defined in the upstream launcher's namespace.
    module = sys.modules.get("vllm.model_executor.layers.mamba.ops.causal_conv1d")
    if (
        getattr(module, "causal_conv1d_fn", None) is not original
        or original.__globals__ is not vars(module)
        or original.__code__.co_name != "causal_conv1d_fn"
        or hasattr(original, "__wrapped__")
        or original.__closure__
    ):
        return None
    return _compile_variant(original, original.__code__, tile, warps)


@functools.lru_cache(maxsize=8)
def _compile_variant(original, code, tile, warps):
    try:
        source = inspect.getsource(code)
    except (OSError, TypeError):
        return None
    tree = ast.parse(dedent(source))
    matches = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Subscript)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "_causal_conv1d_fwd_kernel"
    ]
    keywords = matches[0].keywords if len(matches) == 1 else []
    block = next((k for k in keywords if k.arg == "BLOCK_N"), None)
    if (
        block is None
        or not isinstance(block.value, ast.Constant)
        or block.value.value != 256
        or any(k.arg == "num_warps" for k in keywords)
    ):
        raise RuntimeError("The qualified causal-conv launch site changed")
    block.value = ast.Constant(tile)
    keywords.append(ast.keyword(arg="num_warps", value=ast.Constant(warps)))
    # Resolve kernel replacements at launch time without rebinding Core's function.
    namespace = {}
    exec(compile(ast.fix_missing_locations(tree), code.co_filename, "exec"),
         original.__globals__, namespace)
    return functools.update_wrapper(namespace[code.co_name], original)


def run(original, bound):
    arguments = bound.arguments
    x, weight, states = (arguments.get(k) for k in ("x", "weight", "conv_states"))
    if (not inspect.isfunction(original)
            or not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] != 8192
            or x.shape[1] < 8192 or x.dtype != torch.bfloat16 or not x.is_cuda
            or x.stride(0) != 1 or not isinstance(weight, torch.Tensor)
            or weight.shape != (8192, 4) or weight.dtype != x.dtype
            or not isinstance(states, torch.Tensor) or states.dtype != x.dtype
            or not _gfx936(x.device) or torch.is_grad_enabled()):
        return original(*bound.args, **bound.kwargs)
    tile = 2048 if x.shape[1] >= 16384 else 1024
    tuned = _variant(original, tile, 8)
    if tuned is None:
        return original(*bound.args, **bound.kwargs)
    audit = os.environ.get("VLLM_HCU_GDN_CONV_TILE_AUDIT", "0") == "1"
    if audit:
        logger.info_once("HCU GDN conv contract x=%s stride=%s dtype=%s weight=%s/%s state=%s/%s grad=%s",
                         tuple(x.shape), x.stride(), x.dtype, tuple(weight.shape), weight.dtype,
                         tuple(states.shape), states.dtype, torch.is_grad_enabled())
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Causal-conv shadow audit must run outside graph capture")
        indices = arguments.get("cache_indices")
        if indices is None:
            raise RuntimeError("Qwen causal-conv audit requires explicit cache indices")
        slots = torch.unique(indices[indices >= 0].to(torch.int64))
        before = states.index_select(0, slots)
        reference = original(*bound.args, **bound.kwargs)
        after = states.index_select(0, slots)
        states.index_copy_(0, slots, before)
    result = tuned(*bound.args, **bound.kwargs)
    if audit:
        # Unused cache slots can contain NaNs. Compare the actual BF16 bits,
        # including signed zero, even when the output is channel-last.
        if (not torch.equal(result.view(torch.int16), reference.view(torch.int16))
                or not torch.equal(states.index_select(0, slots).view(torch.int16),
                                   after.view(torch.int16))):
            raise RuntimeError("Causal-conv tuned output or cached state differs from the original")
        logger.info("HCU GDN causal-conv audit rows=%d tile=%d output_and_state=bitwise", x.shape[1], tile)
    logger.info_once("HCU GDN causal-conv channel tile selected (1024/2048, 8 warps)")
    return result
