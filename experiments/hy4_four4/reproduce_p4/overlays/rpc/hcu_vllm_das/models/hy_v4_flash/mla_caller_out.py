# SPDX-License-Identifier: Apache-2.0
"""Route HY4 Value BMM into the graph-owned output of the existing attention op.

Only reviewed vLLM 0.33 MLAAttention.forward is supported. Do not change Core
files, module classes, custom op ABI, query workspace, or KV transfer calls.
"""
import __future__
from functools import lru_cache
from hashlib import sha256
import inspect
import os
import textwrap
from types import MethodType


FLAG = 'HCU_HY4_FLASH_MLA_CALLER_OUT'
_REVIEWED = 'a563be16e8be793edd3307036bb6af4fbca3c8e78ca26c7af1c573c72546b4ee'
_OLD = 'output = torch.empty(output_shape, dtype=q.dtype, device=q.device)'
_NEW = ('output = (_hcu_output if _hcu_output is not None else '
        'torch.empty(output_shape, dtype=q.dtype, device=q.device))')
_PARAMS = 'q_dcp_replicated: torch.Tensor | None = None,'
_SEEN = set()


@lru_cache(maxsize=2)
def _rewrite(original):
    # The two allocation sites correspond to direct/opaque calls. Only change
    # their destination. In particular, keep the dummy KV dependency, transfer
    # decorator, stream/event order, forward_impl and query patch unchanged.
    if original.__closure__:
        return None
    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        return None
    if (sha256(source.encode()).hexdigest() != _REVIEWED
            or source.count(_OLD) != 2 or source.count(_PARAMS) != 1):
        return None
    source = textwrap.dedent(source).replace(
        _PARAMS, _PARAMS + ' *, _hcu_output=None,'
    ).replace(_OLD, _NEW)
    namespace = {}
    exec(compile(source, original.__code__.co_filename + ':hy4-caller-out', 'exec',
                 flags=__future__.annotations.compiler_flag),
         original.__globals__, namespace)
    fn = namespace['forward']
    fn.__qualname__ = original.__qualname__
    return fn


def configure(owner, config):
    if os.getenv(FLAG, '0') != '1':
        return False
    import torch
    layer = owner.mla_attn
    p = config.parallel_config
    if (not torch.version.hip or type(owner).__name__ != 'HYV4FlashAttention'
            or not getattr(owner, '_gate_overlap', False)
            or getattr(owner, '_return_mla_output', False)
            or (p.tensor_parallel_size, p.prefill_context_parallel_size,
                p.data_parallel_size, p.pipeline_parallel_size,
                p.decode_context_parallel_size) != (1, 4, 1, 1, 1)
            or not p.enable_expert_parallel
            or any(getattr(p, k, False) for k in ('use_ubatching', 'enable_dbo'))
            or getattr(config.kv_transfer_config, 'kv_role', None) != 'kv_producer'
            or config.cache_config.cache_dtype != 'fp8_ds_mla'
            or config.speculative_config is not None or config.lora_config is not None
            or config.attention_config.hisparse_config is not None
            or layer.num_heads not in (32, 64) or layer.v_head_dim != 256
            or layer.impl.dcp_world_size != 1
            or getattr(layer, 'q_pad_num_heads', None) is not None
            or any(getattr(layer, k, False) for k in (
                'is_aiter_triton_fp4_bmm_enabled', 'is_aiter_triton_fp8_bmm_enabled',
                'is_amx_bmm_enabled'))):
        return False
    if getattr(layer, '_hcu_caller_out_bound', False):
        return True
    original = getattr(layer.forward, '__func__', None)
    patched = _rewrite(original) if original is not None else None
    if patched is None:
        raise RuntimeError(FLAG + ' requested but MLAAttention.forward differs from reviewed Core')
    layer.forward = MethodType(patched, layer)
    layer._hcu_caller_out_bound = True
    return True


def _eligible(layer, q, out, context, torch):
    # Metadata here is the same host descriptor Core uses. Never inspect a
    # device scalar, touch the workspace or allocate a replacement graph input.
    if (getattr(context.cudagraph_runtime_mode, 'name', None) not in ('NONE', 'PIECEWISE')
            or torch.cuda.is_current_stream_capturing()
            or not q.is_cuda or not out.is_cuda or out.device != q.device
            or out.dtype != q.dtype or q.dtype != torch.bfloat16
            or q.ndim != 3 or q.shape[0] < 1024 or q.shape[1] != layer.num_heads
            or out.shape != (q.shape[0], layer.num_heads * layer.v_head_dim)
            or not out.is_contiguous() or out.storage_offset() != 0
            or q.requires_grad or out.requires_grad):
        return False
    metadata = context.attn_metadata
    if isinstance(metadata, dict):
        metadata = metadata.get(layer.layer_name)
    if (metadata is None or type(getattr(metadata, 'num_actual_tokens', None)) is not int
            or getattr(metadata, 'num_decode_tokens', None) != 0):
        return False
    actual = metadata.num_actual_tokens
    if actual == q.shape[0]:
        return True
    # Reviewed Core body 2bfcec9c... is checked when query_workspace
    # binds forward_impl. It slices output[:actual], then for use_pcp=True
    # runs output_padded[actual:].zero_() before returning. Keep the original
    # argument shape and the whole graph-owned destination, not a tiny view.
    # The BMM and sparse attention still work only on the actual rows.
    return (getattr(layer, 'use_pcp', False) is True
            and getattr(layer, '_hcu_flash_query_workspace_bound', False) is True
            and getattr(layer.impl, 'is_sparse', False) is True
            and actual >= 1024 and 0 < q.shape[0] - actual <= 128)


def try_into(owner, hidden_states, q_c, positions, q, kv_c_normed, k_pe, out):
    import torch
    from vllm.forward_context import get_forward_context

    layer = owner.mla_attn
    if not _eligible(layer, q, out, get_forward_context(), torch):
        return False
    # out was created by torch.empty in this layer's caller and passed as the
    # opaque op's mutable destination. Keep __call__ and all module hooks.
    result = owner._compute_indexed_attention(
        hidden_states, q_c, positions, q, kv_c_normed, k_pe, out.shape, _hcu_output=out
    )
    if result is not out:
        # A forward hook may replace the result; preserve its value. Do not
        # execute indexer, cache update or attention a second time.
        out.copy_(result)
        return True
    meta = get_forward_context().attn_metadata
    if isinstance(meta, dict):
        meta = meta[layer.layer_name]
    actual = meta.num_actual_tokens
    key = (os.getpid(), layer.num_heads, q.shape[0] != actual)
    if key not in _SEEN:
        _SEEN.add(key)
        print('HY4_MLA_CALLER_OUT pid=%d heads=%d rows=%d actual=%d pad=%d' %
              (os.getpid(), layer.num_heads, q.shape[0], actual, q.shape[0] - actual),
              flush=True)
    return True
