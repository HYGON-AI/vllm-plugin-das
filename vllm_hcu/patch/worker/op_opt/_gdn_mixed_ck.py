# SPDX-License-Identifier: Apache-2.0
"""Optional framework dispatch for gfx936 Qwen mixed GDN steps."""
from __future__ import annotations

import functools
import inspect

import torch

from vllm_hcu.ops import gdn_layout

from ._gdn_ck_prefill import _resolve

_PLAN = "_hcu_mixed_ranges"


def tag(cu, cpu, indices):
    """Keep an immutable copy of boundaries before the CPU staging buffer is reused."""
    if torch.is_tensor(indices) and hasattr(indices, _PLAN):
        delattr(indices, _PLAN)
    if (
        not torch.is_tensor(cpu) or cpu.device.type != "cpu"
        or cpu.dtype not in (torch.int32, torch.int64) or cpu.ndim != 1
        or not 2 <= len(cpu) <= 5 or not torch.is_tensor(indices)
        or not torch.is_tensor(cu) or cu.shape != cpu.shape or cu.dtype != cpu.dtype
    ):
        return
    bounds = tuple(cpu.tolist())
    if (bounds[0] == 0 and 8192 <= bounds[-1] <= 30000
            and all(r - l >= 2 for l, r in zip(bounds, bounds[1:]))):
        setattr(indices, _PLAN, (cu, bounds))


def plan(layer, md, x, b, a, out):
    if (
        md is None or md.spec_sequence_masks is not None
        or md.num_decodes < 1 or md.num_decode_tokens != md.num_decodes
        or not 1 <= md.num_prefills <= 4 or md.num_spec_decodes != 0
        or md.num_spec_decode_tokens != 0
        or layer.tp_size != 1 or layer.gqa_interleaved_layout
        or (layer.num_k_heads, layer.num_v_heads,
            layer.head_k_dim, layer.head_v_dim) != (16, 32, 128, 128)
        or not x.is_cuda or torch.is_grad_enabled() or torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    tagged = getattr(md.chunk_indices, _PLAN, None)
    if tagged is None or tagged[0] is not md.prefill_query_start_loc:
        return None
    bounds = tagged[1]
    p, d, n = md.num_prefills, md.num_decodes, md.num_actual_tokens
    if len(bounds) != p + 1 or bounds[-1] + d != n or bounds[-1] != md.num_prefill_tokens:
        return None
    for t, shape, dt in (
        (x, (n, 8192), torch.bfloat16),
        (b, (n, 32), torch.bfloat16),
        (a, (n, 32), torch.bfloat16),
        (out, (n, 32, 128), torch.bfloat16),
        (md.prefill_has_initial_state, (p,), torch.bool),
        (md.has_initial_state, (p + d,), torch.bool),
    ):
        if (not torch.is_tensor(t) or t.shape != shape or t.device != x.device
                or t.dtype != dt or t.stride(-1) != 1):
            return None
    for t, size in (
        (md.prefill_state_indices, p),
        (md.non_spec_state_indices_tensor, p + d),
        (md.non_spec_query_start_loc, p + d + 1),
        (md.prefill_query_start_loc, p + 1),
    ):
        if (not torch.is_tensor(t) or t.shape != (size,) or t.device != x.device
                or t.dtype not in (torch.int32, torch.int64)):
            return None
    state = layer.kv_cache[1]
    if (not torch.is_tensor(state) or state.dtype != torch.float32 or state.device != x.device
            or state.ndim != 4 or state.shape[1:] != (32, 128, 128)
            or not out.is_contiguous() or not a.is_contiguous() or not b.is_contiguous()):
        return None
    return bounds


def write_prefills(backend, prepared, initial, bounds, target):
    # One CK invocation per sequence. No device lengths are read by the host.
    final = []
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        y, last = backend(
            *(x[lo:hi] for x in prepared),
            initial_state=initial[i:i + 1],
            output_final_state=True, use_exp2=False,
            transpose_state=True, scale=128**-0.5,
        )
        target[lo:hi].copy_(y)
        final.append(last)
    return final[0] if len(final) == 1 else torch.cat(final, dim=0)


def execute(qwen, layer, md, mixed_qkv, b, a, out, bounds, backend):
    # Keep the installed non-speculative vLLM convolution, normalized Q/K,
    # recurrent update, and state slot indexing. Never retry after a state write.
    conv, state = layer.kv_cache[:2]
    if not qwen.is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    w = layer.conv1d.weight
    slots = md.non_spec_state_indices_tensor
    cu = md.non_spec_query_start_loc
    d = md.num_decode_tokens
    y = None
    if gdn_layout.ENABLED and layer.conv1d.bias is None and layer.activation == "silu":
        y = gdn_layout.mixed_conv(md, mixed_qkv, w, conv, slots, cu, bounds)
    if y is None:
        y = qwen.causal_conv1d_fn(
            mixed_qkv.transpose(0, 1), w.view(w.size(0), w.size(2)), layer.conv1d.bias,
            activation=layer.activation, conv_states=conv,
            has_initial_state=md.has_initial_state,
            cache_indices=slots, query_start_loc=cu, metadata=md,
        ).transpose(0, 1)
    prepared = qwen.fused_post_conv_prep(
        conv_output=y[d:], a=a[d:], b=b[d:], A_log=layer.A_log,
        dt_bias=layer.dt_bias, num_k_heads=16, head_k_dim=128, head_v_dim=128,
        apply_l2norm=True, output_g_exp=False,
    )
    q, k, v = layer.rearrange_mixed_qkv(y[:d])
    decode, _ = qwen.fused_sigmoid_gating_delta_rule_update(
        A_log=layer.A_log, a=a[:d], b=b[:d], dt_bias=layer.dt_bias,
        q=q, k=k, v=v, initial_state=state, inplace_final_state=True,
        cu_seqlens=cu[:d + 1], ssm_state_indices=slots, use_qk_l2norm_in_kernel=True,
    )
    out[:d].copy_(decode.squeeze(0))
    indices = md.prefill_state_indices
    initial = state[indices]
    initial[~md.prefill_has_initial_state, ...] = 0
    state[indices] = write_prefills(backend, prepared, initial, bounds, out[d:])


def install(qwen):
    from ._gdn_backend import AITER, requested_backend

    cls = qwen.QwenGatedDeltaNetAttention
    original = cls._forward_core
    if tuple(inspect.signature(original).parameters) != (
        "self", "mixed_qkv", "b", "a", "core_attn_out",
    ):
        return

    @functools.wraps(original)
    def forward(self, mixed_qkv, b, a, core_attn_out):
        raw = qwen.get_forward_context().attn_metadata
        md = raw.get(self.prefix) if isinstance(raw, dict) else None
        if isinstance(md, qwen.GDNAttentionMetadata) and md.num_prefills > 0:
            bounds = plan(self, md, mixed_qkv, b, a, core_attn_out)
            if bounds is not None and requested_backend("prefill") == AITER:
                backend = _resolve(mixed_qkv.device.index)
                if backend is not None:
                    qwen.logger.info_once(
                        "Selected gfx936 CK mixed GDN prefill, sequences=%d",
                        len(bounds) - 1,
                    )
                    return execute(qwen, self, md, mixed_qkv, b, a, core_attn_out,
                                   bounds, backend)
        return original(self, mixed_qkv, b, a, core_attn_out)

    cls._forward_core = forward
    if gdn_layout.ENABLED:
        from vllm_hcu.ops.rms_norm_gated import install_grouped_projection

        install_grouped_projection(cls)
