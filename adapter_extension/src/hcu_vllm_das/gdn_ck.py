"""``--gdn-prefill-backend hcu-ck``: gfx936 CK prefill over the scheduler-owned Qwen GDN cache.

Selected by the backend value alone; ``VLLM_HCU_GDN_CK_PREFILL=0`` vetoes it. The
patch itself is installed at activation so it stays inside the audited core that
the Mamba checkpoint provider wraps, and every dispatch re-checks the backend.
"""

import ctypes
import functools
import hashlib
import inspect
import os
import textwrap
from pathlib import Path

import torch
from vllm.logger import init_logger

from .environment import gdn_ck_prefill_enabled
from .gdn_aiter import HCU_CK, requested_prefill_backend
from .qwen4_aiter_ops import prebuilt

logger = init_logger("vllm.hcu.gdn_ck")
_CORE_SHA = "1c37fd8f806e6c01ee4d8aec92b33ad81a7ab87953669903831306ddba3f0700"
_PTR = ctypes.c_void_p
_INDEX = (torch.int32, torch.int64)


@functools.cache
def _kernel():
    path = Path(os.getenv("VLLM_HCU_GDN_CK_LIBRARY", "~/.local/lib/vllm-hcu/libgdn_ck_v1.so")).expanduser()
    try:
        native = ctypes.CDLL(str(path.resolve())).hcu_gdn_ck_prefill_v1
    except (OSError, AttributeError) as exc:
        logger.warning("GDN CK prefill unavailable (%s); retaining existing backend", exc)
        return None
    native.argtypes = [ctypes.POINTER(_PTR), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       _PTR, _PTR, _PTR, _PTR, ctypes.c_int64, ctypes.c_int]
    native.restype = ctypes.c_int
    return native


@functools.cache
def _log_dispatch(has_checkpoint):
    logger.info("GDN prefill dispatched to CK gfx936 (VTILE64, in-place FP32 slot, checkpoint=%s)", has_checkpoint)


def run(metadata, state, q, k, v, g, beta, checkpoint=None):
    """Return None only before launch. Indices come from vLLM's packed metadata builder."""
    if q.ndim != 4 or not q.is_cuda:
        return None
    device = q.device
    tokens = q.shape[1]
    if not (256 < tokens <= 10240) or not getattr(
        torch.cuda.get_device_properties(device), "gcnArchName", ""
    ).startswith("gfx936"):
        return None
    if any(tensor.device != device or not tensor.is_contiguous() or
           tensor.dtype != dtype or tuple(tensor.shape) != shape
           for tensor, dtype, shape in (
               (q, torch.bfloat16, (1, tokens, 16, 128)),
               (k, torch.bfloat16, (1, tokens, 16, 128)),
               (v, torch.bfloat16, (1, tokens, 32, 128)),
               (g, torch.float32, (1, tokens, 32)),
               (beta, torch.float32, (1, tokens, 32)))):
        return None
    if (state.device != device or state.dtype != torch.float32 or
            state.shape[1:] != (32, 128, 128) or state.stride()[1:] != (16384, 128, 1)
            or state.stride(0) < 32 * 128 * 128 or not 0 < len(state) < 2**31):
        return None
    seq = metadata.prefill_query_start_loc
    slots = metadata.prefill_state_indices
    history = metadata.prefill_has_initial_state
    indices = metadata.chunk_indices
    offsets = metadata.chunk_offsets
    if slots is None or slots.ndim != 1 or indices is None or indices.ndim != 2:
        return None
    batch, chunks = len(slots), len(indices)
    if not 0 < batch <= chunks <= tokens:
        return None
    fields = [(seq, (batch + 1,), _INDEX), (slots, (batch,), (torch.int32,)),
              (history, (batch,), (torch.bool,)), (offsets, (batch + 1,), _INDEX),
              (indices, (chunks, 2), _INDEX)]
    if checkpoint is not None:
        fields.extend([(checkpoint.checkpoint_offsets, (batch,), _INDEX),
                       (checkpoint.state_indices, (batch,), _INDEX)])
    if any(item is None or item.device != device or item.shape != shape or item.dtype not in types
           for item, shape, types in fields):
        return None
    slot = prebuilt(device, "ck_gdn", "ck_gdn_prefill_slot", "gdn_ck", "VLLM_HCU_GDN_CK_LIBRARY")
    if slot is not None:
        with torch.cuda.device(device):
            result = slot(
                q[0], k[0], v[0], g[0], beta[0], seq.long().contiguous(),
                indices.long().contiguous(), offsets.long().contiguous(), state,
                slots.contiguous(), history.contiguous(),
                checkpoint_offsets=checkpoint.checkpoint_offsets.long().contiguous() if checkpoint is not None else None,
                checkpoint_slots=checkpoint.state_indices.long().contiguous() if checkpoint is not None else None,
            )
        _log_dispatch(checkpoint is not None)
        return result.unsqueeze(0)
    kernel = _kernel()
    if kernel is None:
        return None
    with torch.cuda.device(device):
        tensors = (q, k, v, g, beta, seq.long().contiguous(), indices.long().contiguous(),
                   offsets.long().contiguous(), state, slots.contiguous(), torch.empty_like(g),
                   v.new_empty(1, tokens, 32, 64), torch.empty_like(v), torch.empty_like(v),
                   v.new_empty(chunks, 32, 128, 128), torch.empty_like(v), torch.empty_like(v))
        history = history.contiguous()
        cuts = checkpoint.checkpoint_offsets.long().contiguous() if checkpoint is not None else None
        dest = checkpoint.state_indices.long().contiguous() if checkpoint is not None else None
        buffers = (_PTR * len(tensors))(*(tensor.data_ptr() for tensor in tensors))
        status = kernel(buffers, batch, tokens, chunks, torch.cuda.current_stream().cuda_stream,
                        history.data_ptr(), cuts.data_ptr() if cuts is not None else None,
                        dest.data_ptr() if dest is not None else None, state.stride(0), len(state))
        if status:
            raise RuntimeError(f"CK GDN prefill launch failed ({status}); refusing to replay a stateful step")
    if os.getenv("DAS_QWEN4_PLAN2_RECEIPTS") == "1":
        _log_plan2(batch, tokens, checkpoint is not None, torch.cuda.is_current_stream_capturing())
    _log_dispatch(checkpoint is not None)
    return tensors[-1]


@functools.lru_cache(maxsize=256)
def _log_plan2(batch, tokens, checkpoint, capture):
    logger.info("Plan2 GDN library=%s batch=%d tokens=%d checkpoint=%s capture=%s",
                os.environ.get("VLLM_HCU_GDN_CK_LIBRARY"), batch, tokens, checkpoint, capture)


def _dispatch(layer, metadata, state, q, k, v, g, beta):
    if (layer.tp_size != 1 or layer.gdn_prefill_backend != "triton"
            or requested_prefill_backend() != HCU_CK or not gdn_ck_prefill_enabled()
            or metadata.flashinfer_checkpoint_plan is not None):
        return None
    checkpoint = metadata.checkpoint
    context = None
    if checkpoint is not None:
        from .mamba_prefill_checkpoint import _ACTIVE_GDN, _slice_prefill_checkpoint

        context = _ACTIVE_GDN.get()
        if (context is None or context.metadata is not metadata
                or os.getenv("VLLM_HCU_GDN_CHECKPOINT_BACKEND", "auto").strip().lower() not in ("", "auto")):
            return None
        checkpoint = _slice_prefill_checkpoint(checkpoint, len(metadata.prefill_state_indices))
    result = run(metadata, state, q, k, v, g, beta, checkpoint)
    if result is not None and context is not None:
        context.exported = True
    return result


def install():
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as module

    layer_cls = module.QwenGatedDeltaNetAttention
    original = layer_cls._forward_core
    if getattr(original, "_hcu_ck_prefill", False):
        return
    try:
        source = inspect.getsource(original)
    except (TypeError, OSError):
        logger.warning("Qwen GDN core source unavailable; leaving CK prefill disabled")
        return
    if (original.__module__ != module.__name__ or original.__closure__ or
            hashlib.sha256(source.encode()).hexdigest() != _CORE_SHA):
        logger.warning("Unreviewed Qwen GDN core (%s:%d, sha256=%s); leaving CK prefill disabled",
                       original.__code__.co_filename, original.__code__.co_firstlineno,
                       hashlib.sha256(source.encode()).hexdigest())
        return
    source = textwrap.dedent(source)
    first = source.index("        initial_state = ssm_state[prefill_state_indices]")
    last = source.index("        if split_non_spec:", first)
    route = """        core_attn_out_non_spec = _hcu_ck_prefill_dispatch(
            self, attn_metadata, ssm_state, query_non_spec, key_non_spec,
            value_non_spec, g_non_spec, beta_non_spec)
        if core_attn_out_non_spec is None:
"""
    source = source[:first] + route + textwrap.indent(source[first:last], "    ") + source[last:]
    namespace = {}
    module._hcu_ck_prefill_dispatch = _dispatch
    exec(compile(source, original.__code__.co_filename, "exec"), original.__globals__, namespace)
    patched = functools.update_wrapper(namespace[original.__name__], original)
    patched._hcu_ck_prefill = True
    layer_cls._forward_core = patched
