# SPDX-License-Identifier: Apache-2.0
"""Opt-in destination reuse for the admitted Flash DeepGEMM prefix path.

Reuse the installed Core's exact score mapping and Top511 postprocessor. Only
the final int32 destination changes; the FP32 score scratch remains unchanged.
No installed module is patched and no source or device work happens when off.
"""
import ast
import hashlib
import inspect
import os
import textwrap

import torch


FLAG = "HCU_HY4_FLASH_EXPERIMENTAL_TOP511_INTO"
_reported = False
# Function *bodies* from the reviewed Core033 leaf. Dynamic IndexPool changes
# decorators/parameter specialization only, so it retains these fingerprints.
_BODIES = {
    "_topk_live_scores": "c64324002180b9cc43bbf3f1949e3df86f16fa65afd09d9f4da19a86a0d9cdb0",
    "_indexpool_top511_output": "02bd77f72ec4b1d49a488109564b16bb69dc795f832c8ba63097ca1347db77a0",
    "select_indexpool_groups": "5ea49e901f8eaa2c2610ec7ab729b1b498376fab25ccb17fef2a4c61f7ca34a1",
}
_ARGS = {
    "_topk_live_scores": ("X", "Ends", "Scores", "Offsets", "WIDTH", "PITCH", "XROW", "BLOCK"),
    "_indexpool_top511_output": ("X", "Indices", "Lengths", "Out", "WIDTH", "XROW"),
}


def _body_digest(function):
    function = getattr(function, "fn", function)
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    body = ast.Module(body=node.body, type_ignores=[])
    return hashlib.sha256(ast.dump(body, include_attributes=False).encode()).hexdigest()


def _core_matches(provider):
    try:
        for name, digest in _BODIES.items():
            function = getattr(provider, name)
            if _body_digest(function) != digest:
                return False
            if name in _ARGS and tuple(function.arg_names) != _ARGS[name]:
                return False
        return True
    except (AttributeError, OSError, TypeError, SyntaxError, StopIteration):
        return False


def _select_into(provider, native, logits, upper, budget, out):
    """Return False before any device work if the destination is inadmissible.

    Once launches start, errors propagate. Never hide a native failure by
    retrying the old selector. The score mapping and original logits stay
    separate, preserving NaN, signed-zero, tie and invalid-tail behavior.
    """
    from hcu_vllm_das.environment import fp8_fusions_enabled
    from hcu_adapter.infra.kill_switch import op_disabled

    if not fp8_fusions_enabled() or op_disabled("hy4_indexpool_topk"):
        return False
    if (budget != 511 or torch.version.hip is None or not logits.is_cuda
            or logits.ndim != 2 or logits.dtype != torch.float32
            or logits.stride(1) != 1 or logits.shape[0] <= 0
            or not 0 < logits.shape[1] < 2**31
            or logits.stride(0) < logits.shape[1]
            or upper.shape != logits.shape[:1]
            or upper.dtype not in (torch.int32, torch.int64)
            or upper.device != logits.device or not upper.is_contiguous()
            or out.shape != (logits.shape[0], 511) or out.dtype != torch.int32
            or out.device != logits.device or not out.is_contiguous()
            or any(t.is_neg() for t in (logits, upper, out))):
        return False
    if any(out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
           for t in (logits, upper)):
        return False
    if not provider._indexpool_supported_device(logits.device.index):
        return False
    rows, width = logits.shape
    pitch = max(512, provider.triton.cdiv(width, 4) * 4)
    if rows * pitch >= 2**31:
        return False
    lengths = upper.clamp(min=0, max=width).to(torch.int32)
    scores = torch.empty((rows, pitch), dtype=torch.float32, device=logits.device)
    offsets = torch.empty_like(lengths)
    indices = torch.empty((rows, 512), dtype=torch.int32, device=logits.device)
    sms = torch.cuda.get_device_properties(logits.device).multi_processor_count
    provider._topk_live_scores[(rows, min(provider.triton.cdiv(pitch, 4096),
                                        provider.triton.cdiv(sms, rows)))](
        logits, lengths, scores, offsets,
        width, pitch, logits.stride(0), 4096, num_warps=4)
    native(scores, lengths, out_offsets=offsets, out_indices=indices)
    provider._indexpool_top511_output[(rows,)](
        logits, indices, lengths, out, width, logits.stride(0), num_warps=4)
    global _reported
    if not _reported and torch.cuda.is_initialized():
        print(f'HY4 Top511 destination reuse active pid={os.getpid()} '
              f'rows={rows} width={width}', flush=True)
        _reported = True
    return True


def resolve_select_into():
    """Resolve once per indexer, only after its DeepGEMM admission succeeds."""
    if os.getenv(FLAG, "0") != "1":
        return None
    from hcu_vllm_das.adapter_api import optional_adapter_module

    provider = optional_adapter_module("hcu_adapter.kernels.indexer_topk_lightop")
    if not _core_matches(provider):
        return None
    try:
        from lightop.fuse_topk_transform import topk_transform_ragged_v2 as native
    except ImportError:
        return None
    if not callable(native):
        return None
    return lambda logits, upper, budget, out: _select_into(
        provider, native, logits, upper, budget, out)
