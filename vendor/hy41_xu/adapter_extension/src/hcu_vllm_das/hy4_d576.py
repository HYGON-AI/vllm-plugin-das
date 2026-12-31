# SPDX-License-Identifier: Apache-2.0
"""D576 MLS policy and native-sink normalization, without GPU count readback."""
import os
from contextvars import ContextVar

import torch

selected = ContextVar('hy4_d576_prefill', default=False)


def long_context_prefill(metadata, common, actual=None, *, prefix=None):
    extra = metadata.fp8_extra_metadata
    # 0.33 also feeds resident BF16 caches through this backend. In that case
    # the authoritative phase counts live on the common sparse metadata.
    phase = metadata if extra is None else extra
    if (metadata.fp8_use_mixed_batch or getattr(phase, 'num_decodes', -1) != 0
            or getattr(phase, 'num_prefills', -1) != metadata.num_reqs or metadata.num_reqs == 0
            or metadata.topk_tokens != 2048):
        return False
    if prefix is None:
        prefix = getattr(common, '_num_computed_tokens_cpu', None)
    if (prefix is None or prefix.device.type != 'cpu' or prefix.ndim != 1
            or prefix.numel() < metadata.num_reqs):
        return False
    prefix = prefix[:metadata.num_reqs]
    if actual is not None:
        if (actual.device.type != 'cpu' or actual.ndim != 1
                or actual.dtype not in (torch.int32, torch.int64)
                or actual.numel() != metadata.num_reqs or bool((actual < 0).any())):
            return False
        real = actual > 0
        if not bool(real.any()):
            return False
        prefix = prefix[real]
    return bool((prefix >= 2048).all())


def resident_geometry(q, kv, indices):
    return (
        q.shape[0] > 0 and q.shape[1:] == (64, 576)
        and kv.shape[1:] == (1, 576) and kv.shape[0] >= 2048
        and indices.shape[-1] == 2048
        and q.dtype == kv.dtype == torch.bfloat16 and indices.dtype == torch.int32
        and q.stride(-1) == kv.stride(-1) == indices.stride(-1) == 1
        and min(q.stride(0), q.stride(1), indices.stride(0)) > 0
        and 0 < kv.stride(0) < 8192
    )


def resident_d576_with_sink(q, kv, indices, scale, sink, lengths):
    from flash_mla import flash_mla_sparse_fwd

    if lengths is not None:
        columns = torch.arange(indices.shape[-1], device=q.device, dtype=torch.int32)
        indices = indices.masked_fill(columns >= lengths.view(-1, 1, 1), -1)
    # The native kernel already applies the sink denominator to output.
    output, maximum, lse = flash_mla_sparse_fwd(q, kv, indices, scale, 512, attn_sink=sink)
    lse = lse.masked_fill(torch.isneginf(maximum), -torch.inf)
    if sink is not None:
        lse = torch.logaddexp(lse, sink)
    return output, maximum, lse


def sparse_entry(fallback):
    def sparse(q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None, out=None):
        if not selected.get() or d_v != 512 or not resident_geometry(q, kv, indices):
            return fallback(q, kv, indices, sm_scale, d_v, attn_sink, topk_length, out)
        output, maximum, lse = resident_d576_with_sink(q, kv, indices, sm_scale, attn_sink, topk_length)
        if out is not None:
            out.copy_(output)
            output = out
        from vllm.logger import init_logger
        init_logger(f'vllm.{__name__}').info_once('HY4 D576 MLS consumed flat BF16 KV with native sink')
        return output, maximum, lse
    return sparse


class PCPMetadata:
    """Publish the partitioner's exact host prefix/occupancy via Core's seam."""

    def __init__(self, batch, delegate=None):
        self.prefix = torch.from_numpy(batch.num_computed_tokens_np.copy())
        self.actual = torch.from_numpy(batch.num_scheduled_tokens.copy())
        self.delegate = delegate

    def get_extra_common_attn_kwargs(self, group, num_reqs):
        values = {} if self.delegate is None else dict(self.delegate.get_extra_common_attn_kwargs(group, num_reqs))
        return values

    def get_extra_attn_kwargs(self, builder, num_reqs):
        values = {} if self.delegate is None else dict(self.delegate.get_extra_attn_kwargs(builder, num_reqs))
        if getattr(builder, 'supports_pcp_actual_tokens', False):
            values['pcp_actual_tokens_cpu'] = self.actual[:num_reqs]
        if getattr(builder, 'supports_pcp_num_computed_tokens', False):
            values['pcp_num_computed_tokens_cpu'] = self.prefix[:num_reqs]
        return values


def enabled():
    return os.getenv('VLLM_HCU_HYV4_D576_MLS', '1') == '1'
