# SPDX-License-Identifier: Apache-2.0
"""Default-off, instance-only Flash Q-absorption output placement candidate.

The Core forward body is version-bound and only its ordinary BF16 BMM output
allocation is replaced. No class/global Torch function or installed file changes.
"""
import ast
import __future__
import hashlib
import inspect
import os
import textwrap
from types import MethodType
from weakref import ref

import torch


FLAG = "HCU_HY4_FLASH_EXPERIMENTAL_QUERY_WORKSPACE"
_CORE_BODY = "2bfcec9c2ab64c1d7459c53233400e19d2a68a372f189d53d177a546c930b4ca"
_OBSERVED = set()
_OLD = """
mqa_ql_nope = mqa_q_nope.new_empty((B, N, L))
torch.bmm(mqa_q_nope, W_UK_T, out=mqa_ql_nope.transpose(0, 1))
"""
_NEW = """
mqa_ql_nope = self._hcu_flash_query_workspace_bmm(mqa_q_nope, W_UK_T, mqa_q_pe)
if mqa_ql_nope is None:
    mqa_ql_nope = mqa_q_nope.new_empty((B, N, L))
    torch.bmm(mqa_q_nope, W_UK_T, out=mqa_ql_nope.transpose(0, 1))
"""


def _dump_body(nodes):
    return ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False)


def _rewrite_forward(function, *, expected_hash=_CORE_BODY):
    """Return a private function, or None if the reviewed Core no longer matches."""
    if function.__closure__:
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError):
        return None
    node = tree.body[0]
    if not isinstance(node, ast.FunctionDef) or node.decorator_list:
        return None
    digest = hashlib.sha256(_dump_body(node.body).encode()).hexdigest()
    if digest != expected_hash:
        return None
    target = _dump_body(ast.parse(_OLD).body)
    replacements = 0
    # Inspect only statement lists: no unrelated expression or signature edits.
    for parent in list(ast.walk(node)):
        for _, value in ast.iter_fields(parent):
            if not isinstance(value, list):
                continue
            for i in range(len(value) - 1):
                if (all(isinstance(x, ast.stmt) for x in value[i:i+2])
                        and _dump_body(value[i:i+2]) == target):
                    value[i:i+2] = ast.parse(_NEW).body
                    replacements += 1
                    break
    if replacements != 1:
        return None
    ast.fix_missing_locations(tree)
    namespace = dict(function.__globals__)
    exec(compile(tree, function.__code__.co_filename + ":flash-query-workspace", "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    result = namespace[node.name]
    result.__defaults__ = function.__defaults__
    result.__kwdefaults__ = function.__kwdefaults__
    result.__module__ = function.__module__
    result.__qualname__ = function.__qualname__
    return result


def _runtime_allowed():
    from vllm.forward_context import get_forward_context

    mode = get_forward_context().cudagraph_runtime_mode
    return (getattr(mode, "name", None) in ("NONE", "PIECEWISE")
            and not torch.cuda.is_current_stream_capturing())


def _workspace(impl, rows, heads, device):
    from vllm.v1.worker.workspace import current_workspace_manager

    # Same specs, order, ubatch and lane as the original sparse reader. Never
    # cache this view: another layer may grow the manager before it is locked.
    workspace, *_ = current_workspace_manager().get_simultaneous(*impl.workspace_specs)
    if (workspace.ndim != 3 or workspace.shape[0] < rows
            or workspace.shape[1:] != (heads, 576)
            or workspace.dtype != torch.bfloat16 or workspace.device != device
            or not workspace.is_contiguous()):
        return None
    return workspace[:rows]


def _try_bmm(layer, nope, weight, rope):
    if not _runtime_allowed():
        return None
    if (nope.ndim != 3 or nope.shape[0] not in (32, 64) or nope.shape[1] <= 0
            or nope.shape[2] != 192 or not nope.is_cuda
            or weight.shape != (nope.shape[0], 192, 512)
            or rope.shape != (nope.shape[1], nope.shape[0], 64)
            or any(x.dtype != torch.bfloat16 or x.device != nope.device
                   or x.is_neg() for x in (nope, weight, rope))
            or nope.stride(-1) != 1 or rope.stride(-1) != 1
            or any(s <= 0 for x in (nope, weight, rope) for s in x.stride())):
        return None
    output = _workspace(layer.impl, nope.shape[1], nope.shape[0], nope.device)
    if output is None or any(output.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
                             for x in (nope, weight, rope)):
        return None
    # All rejection precedes the write. BLAS errors propagate without retry.
    projected = output[..., :512]
    torch.bmm(nope, weight, out=projected.transpose(0, 1))
    return projected


def _finish_query(impl, q):
    if not _runtime_allowed() or not isinstance(q, tuple) or len(q) != 2:
        return q
    nope, rope = q
    if (nope.ndim != 3 or nope.shape[1] not in (32, 64) or nope.shape[2] != 512
            or not nope.is_cuda or nope.dtype != torch.bfloat16
            or rope.shape != (*nope.shape[:2], 64) or rope.dtype != nope.dtype
            or rope.device != nope.device or nope.is_neg() or rope.is_neg()):
        return q
    output = _workspace(impl, nope.shape[0], nope.shape[1], nope.device)
    if output is None:
        return q
    destination = output[..., :512]
    if (destination.data_ptr() != nope.data_ptr() or destination.stride() != nope.stride()
            or rope.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()):
        return q
    output[..., 512:].copy_(rope)
    key = (os.getpid(), nope.shape[1])
    if key not in _OBSERVED:
        # Evidence of the actual writer/reader pairing, rather than merely
        # having set the flag or bound the instance. No device synchronization.
        _OBSERVED.add(key)
        print("HY4 Flash Q workspace active pid=%d heads=%d" % key, flush=True)
    return output


def configure(owner, config):
    """Bind only this Flash instance; return False for a safe original fallback."""
    if os.getenv(FLAG, "0") != "1":
        return False
    layer = owner.mla_attn
    if getattr(layer, "_hcu_flash_query_workspace_bound", False):
        return True
    p = config.parallel_config
    if (type(owner).__name__ != "HYV4FlashAttention"
            or not type(owner).__module__.endswith(".hy_v4_flash.attention")
            or torch.version.hip is None
            or tuple(getattr(p, k, None) for k in (
                "tensor_parallel_size", "prefill_context_parallel_size", "data_parallel_size",
                "pipeline_parallel_size", "decode_context_parallel_size")) != (1, 4, 1, 1, 1)
            or p.enable_expert_parallel is not True
            or any(getattr(p, key, False) for key in ('use_ubatching', 'enable_dbo'))
            or config.kernel_config.moe_backend != "deep_gemm_mega_moe"
            or getattr(config.kv_transfer_config, "kv_role", None) != "kv_producer"
            or config.cache_config.cache_dtype != "fp8_ds_mla"
            or config.speculative_config is not None or config.lora_config is not None
            or config.attention_config.hisparse_config is not None
            or getattr(layer, "q_pad_num_heads", None) is not None
            or any(getattr(layer, k, False) for k in (
                "is_aiter_triton_fp4_bmm_enabled", "is_aiter_triton_fp8_bmm_enabled", "is_amx_bmm_enabled"))
            or layer.impl.dcp_world_size != 1
            or getattr(layer.impl, "supports_quant_query_input", False)
            or getattr(layer.impl, "_hcu_window_device", None) is None):
        return False
    original_forward = getattr(layer.forward_impl, "__func__", None)
    original_reader = getattr(layer.impl.forward_mqa, "__func__", None)
    if original_forward is None or original_reader is None:
        return False
    revised = _rewrite_forward(original_forward)
    if revised is None:
        return False
    weak_layer = ref(layer)

    def reader(impl, q, cache, metadata, attention_layer):
        if attention_layer is weak_layer():
            q = _finish_query(impl, q)
        return original_reader(impl, q, cache, metadata, attention_layer)

    layer._hcu_flash_query_workspace_bmm = MethodType(_try_bmm, layer)
    layer.forward_impl = MethodType(revised, layer)
    layer.impl.forward_mqa = MethodType(reader, layer.impl)
    layer._hcu_flash_query_workspace_bound = True
    return True
