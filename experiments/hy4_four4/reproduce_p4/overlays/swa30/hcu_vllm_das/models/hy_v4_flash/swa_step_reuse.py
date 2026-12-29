# SPDX-License-Identifier: Apache-2.0
"""Reuse only Core's per-step window-to-workspace offsets. Never memoize KV or attention."""
import ast
import os
import weakref

MODE = os.environ.get("HCU_HY4_FLASH_STEP_WINDOW", "0")
if MODE not in ("0", "sample", "verify"):
    raise ValueError("unrecognized STEP_WINDOW mode")
_seen = set()


class Window:
    def __init__(self):
        self.producer = None
        self.key = None
        self.value = None


def publish(meta, owner, target):
    state = getattr(getattr(meta, "fp8_extra_metadata", None), "_swa30", None)
    if state is not None:
        state.producer = (weakref.ref(owner), target)


def choose(state, key, compute, equal, verify):
    if state.key != key:
        result = compute()
        state.key, state.value = key, result
        return result, False
    if verify:
        fresh = compute()
        if len(fresh) != 2 or not all(equal(x,y) for x,y in zip(state.value, fresh)):
            raise RuntimeError("SWA per-step remap does not match Core")
    return state.value, True


def remap(fn, layer, meta, host, *args, **kw):
    import torch
    from .swa import FlashWindowIndexer
    from vllm.forward_context import get_forward_context
    extra = meta.fp8_extra_metadata
    state = getattr(extra, "_swa30", None)
    if state is None or state.producer is None:
        return fn(*args, **kw)
    producer, target = state.producer
    state.producer = None
    owner = getattr(layer, "_indexer", None)
    top = args[2]
    if (type(owner) is not FlashWindowIndexer or producer() is not owner
            or type(owner.window) is not int or owner.window != 512 or host
            or layer.num_heads != 64 or layer.pcp_dcp_kv_gather
            or not layer._hcu_pcp_swa_k512 or layer._hcu_swa_resident512 is None
            or extra.num_decodes or extra.num_decode_tokens
            or extra.num_prefill_tokens != meta.num_actual_tokens
            or not 1024 <= meta.num_actual_tokens <= 10240
            or top.shape != (meta.num_actual_tokens,2048) or not top.is_set_to(target)
            or not top.is_cuda or top.dtype != torch.int32 or not top.is_contiguous()
            or not kw['return_valid_counts'] or not kw['HAS_PREFILL_WORKSPACE']
            or kw['NUM_TOPK_TOKENS'] != 2048 or kw['BLOCK_SIZE'] != 256
            or kw['prefill_workspace_request_ids'] is not extra.prefill.request_ids
            or kw['prefill_workspace_starts'] is not extra.prefill.workspace_starts
            or len(extra.prefill.chunks) != 1 or torch.cuda.is_current_stream_capturing()):
        return fn(*args, **kw)
    context = get_forward_context()
    if (getattr(getattr(context,'cudagraph_runtime_mode',None),'name',None)
            not in ('NONE','PIECEWISE')):
        return fn(*args, **kw)
    # State was created by this build_window_pure_prefill call. Even with
    # recycled graph allocations, never consume across builds, streams or devices.
    key = (id(meta), id(context), top.device, top.shape[0], kw['BLOCK_STRIDE_ROWS'],
           torch.cuda.current_stream(top.device).cuda_stream, id(meta.seq_lens),
           id(meta.query_start_loc), id(meta.block_table), id(extra.hcu_swa_workspace_origins),
           id(extra.prefill.request_ids), id(extra.prefill.workspace_starts))
    bucket = (top.device, len(extra.prefill.workspace_starts), top.shape[0] >= 9000)
    check = MODE == 'verify' or (bucket not in _seen)
    result, hit = choose(state, key, lambda: fn(*args, **kw), torch.equal, check)
    if hit and bucket not in _seen:
        print('HY4_SWA30_EXACT',os.getpid(),bucket,top.shape[0],flush=True)
        _seen.add(bucket)
    return result


def wire(method, namespace, layer):
    if MODE == '0' or getattr(layer,'num_heads',None) != 64:
        return
    name='triton_convert_req_index_to_global_index'
    sites=[x for x in ast.walk(method) if isinstance(x, ast.Call)
           and isinstance(x.func,ast.Name) and x.func.id == name]
    if len(sites)!=1 or len(sites[0].args)!=3:
        raise RuntimeError('Unexpected remap in reviewed compact Core forward')
    site=sites[0]
    site.args[:0]=[site.func,ast.Name('self',ast.Load()),ast.Name('attn_metadata',ast.Load()),
                   ast.Name('uses_host_cache',ast.Load())]
    site.func=ast.Name('_hy4_reuse_remap',ast.Load())
    namespace['_hy4_reuse_remap']=remap
