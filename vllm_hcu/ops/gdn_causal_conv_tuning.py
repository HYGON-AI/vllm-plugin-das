"""Measured launch geometry for Qwen BF16 channel-last causal-conv on gfx936."""
import ast
import functools
import inspect
import os
from textwrap import dedent

import torch
from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)


@functools.lru_cache(maxsize=4)
def _gfx936(device):
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx936"


@functools.lru_cache(maxsize=8)
def _variant(original, tile, warps):
    tree = ast.parse(dedent(inspect.getsource(original)))
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and any(k.arg == "BLOCK_N" and isinstance(k.value, ast.Constant)
                       and k.value.value == 256 for k in n.keywords)]
    if len(matches) != 1 or any(k.arg == "num_warps" for k in matches[0].keywords):
        raise RuntimeError("The qualified causal-conv launch site changed")
    for keyword in matches[0].keywords:
        if keyword.arg == "BLOCK_N":
            keyword.value = ast.Constant(tile)
    matches[0].keywords.append(ast.keyword(arg="num_warps", value=ast.Constant(warps)))
    namespace = dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree), original.__code__.co_filename, "exec"), namespace)
    return functools.update_wrapper(namespace[original.__name__], original)


def run(original, bound):
    arguments = bound.arguments
    x, weight, states = (arguments.get(k) for k in ("x", "weight", "conv_states"))
    if os.environ.get("VLLM_HCU_GDN_CONV_TILE_AUDIT", "0") == "1":
        logger.info_once("HCU GDN conv contract x=%s stride=%s dtype=%s weight=%s/%s state=%s/%s grad=%s",
                         tuple(x.shape), x.stride(), x.dtype, tuple(weight.shape), weight.dtype,
                         tuple(states.shape), states.dtype, torch.is_grad_enabled())
    if (not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] != 8192
            or x.shape[1] < 8192 or x.dtype != torch.bfloat16 or not x.is_cuda
            or x.stride(0) != 1 or not isinstance(weight, torch.Tensor)
            or weight.shape != (8192, 4) or weight.dtype != x.dtype
            or not isinstance(states, torch.Tensor) or states.dtype != x.dtype
            or not _gfx936(x.device) or torch.is_grad_enabled()):
        return original(*bound.args, **bound.kwargs)
    tile = 2048 if x.shape[1] >= 16384 else 1024
    tuned = _variant(original, tile, 8)
    audit = os.environ.get("VLLM_HCU_GDN_CONV_TILE_AUDIT", "0") == "1"
    if audit:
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
        if not torch.equal(result, reference) or not torch.equal(states.index_select(0, slots), after):
            raise RuntimeError("Causal-conv tuned output or cached state differs from the original")
        logger.info("HCU GDN causal-conv audit rows=%d tile=%d output_and_state=bitwise", x.shape[1], tile)
    logger.info_once("HCU GDN causal-conv channel tile selected (1024/2048, 8 warps)")
    return result
