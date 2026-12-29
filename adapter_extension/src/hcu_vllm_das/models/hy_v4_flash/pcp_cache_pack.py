# SPDX-License-Identifier: Apache-2.0
"""Opt-in512+64 MLA cache-input gather; preserve the owner's slot ordering.

Pure prefills only. Replicated MTP, decode/mixed batches, small requests and
capture keep the original helper. Cache writers already take both row strides.
"""
from functools import wraps
from importlib import import_module
from inspect import signature
import os

import torch

FLAG = 'HCU_HY4_FLASH_EXPERIMENTAL_PACKED_KV_GATHER'
MARKER = '_hy4_flash_packed_kv_original'
_reported = set()


def packed_gather(original, tensors, *args, **kwargs):
    """Delegate all ownership/slot logic to the original helper, exactly once."""
    combined = torch.cat(tensors, dim=1)
    (gathered,), slots = original((combined,), *args, **kwargs)
    # Return row-strided views, avoiding two additional global-sized copies.
    # The native FP8 ds_mla writer receives kv_c.stride(0)/k_pe.stride(0).
    return (gathered[:, :512], gathered[:, 512:]), slots


def pure_prefill(kind, args, kwargs):
    if kind == 'core':
        decode = args[1] if len(args) > 1 else kwargs.get('num_decode_tokens')
        return type(decode) is int and decode == 0
    metadata = args[1] if len(args) > 1 else kwargs.get('metadata')
    # MRV2 attaches an ownership mask even to all-prefill batches. The
    # original helper applies that mask and produces matching slots for the
    # packed tensor; rejecting every non-None mask would disable this path.
    return (metadata is not None and getattr(metadata, 'num_decode_tokens', None) == 0
            and getattr(metadata, 'pcp_has_global_prefill', None) is not False)


def _eligible(tensors, slots):
    if (len(tensors) != 2 or slots is None or slots.ndim != 1
            or any(x.ndim != 2 for x in tensors)):
        return False
    latent, rope = tensors
    return (latent.is_cuda and latent.dtype == torch.bfloat16
            and rope.dtype == latent.dtype and rope.device == latent.device
            and latent.shape[1] == 512 and rope.shape[1] == 64
            and latent.shape[0] == rope.shape[0] and latent.shape[0] >= 1024
            and slots.shape[0] == 4 * latent.shape[0]
            and latent.stride(1) == rope.stride(1) == 1)


def _wrap(original, kind):
    @wraps(original)
    def wrapper(tensors, *args, **kwargs):
        slots = args[0] if args else kwargs.get('slot_mapping')
        if (os.environ.get(FLAG) != '1' or not pure_prefill(kind, args, kwargs)
                or not _eligible(tensors, slots)
                or torch.cuda.is_current_stream_capturing()):
            return original(tensors, *args, **kwargs)
        result = packed_gather(original, tensors, *args, **kwargs)
        if kind not in _reported:
            print(f'HY4 packed KV gather active pid={os.getpid()} owner={kind} '
                  f'rows={tensors[0].shape[0]} widths=512+64', flush=True)
            _reported.add(kind)
        return result
    setattr(wrapper, MARKER, original)
    return wrapper


def configure(config):
    requested = os.environ.get(FLAG, '0')
    if requested not in ('0', '1'):
        raise ValueError(f'{FLAG} must be0 or1')
    if requested == '0':
        return
    p = config.parallel_config
    if (torch.version.hip is None
            or tuple(getattr(p, k, None) for k in ('tensor_parallel_size',
            'prefill_context_parallel_size', 'data_parallel_size',
            'pipeline_parallel_size', 'decode_context_parallel_size')) != (1,4,1,1,1)
            or p.enable_expert_parallel is not True
            or config.kernel_config.moe_backend != 'deep_gemm_mega_moe'
            or getattr(config.kv_transfer_config, 'kv_role', None) != 'kv_producer'
            or config.cache_config.cache_dtype != 'fp8_ds_mla'
            or config.speculative_config is not None or config.lora_config is not None
            or config.attention_config.hisparse_config is not None):
        raise ValueError('Packed KV gather requires the explicit PCP4/EP4 native P experiment')
    modules = [('core', 'vllm.v1.attention.ops.pcp'),
               ('owned', 'vllm_hcu.model_executor.layers.attention.pcp')]
    for kind, name in modules:
        module = import_module(name)
        original = module._gather_prefill_cache_inputs
        if not hasattr(original, MARKER):
            expected = (('tensors','slot_mapping','num_decode_tokens','shard_decode_requests')
                        if kind == 'core' else ('tensors','slot_mapping','metadata'))
            if tuple(signature(original).parameters) != expected:
                raise RuntimeError(f'Unqualified packed KV gather ABI: {name}')
            module._gather_prefill_cache_inputs = _wrap(original, kind)
