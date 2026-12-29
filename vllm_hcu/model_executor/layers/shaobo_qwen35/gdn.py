# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Q4 recurrence and batched prefill state I/O inside the existing GDN custom op."""

import torch

from .tiles import GDN_Q4, Q4_ROWS


def _supported(x, b, a, alog, bias, state, indices, offsets, accepted, n):
    if n not in GDN_Q4 or any(t is None for t in (x, indices, offsets, accepted)):
        return False
    return (
        x.shape == (4 * n, 10240)
        and x.stride() in ((10240, 1), (16384, 1))
        and a.stride() == b.stride()
        and a.stride() in ((96, 1), (48, 1))
        and a.shape == b.shape == (4 * n, 48)
        and a.dtype == b.dtype == x.dtype == bias.dtype == torch.bfloat16
        and indices.shape == (n, 4)
        and indices.stride(1) == 1
        and offsets.ndim == 1
        and offsets.numel() >= n + 1
        and accepted.numel() >= n
        and accepted.dtype == indices.dtype == offsets.dtype == torch.int32
        and all(t.is_contiguous() for t in (accepted, offsets, alog, bias))
        and all(
            t.device == x.device
            for t in (a, b, alog, bias, state, indices, offsets, accepted)
        )
        and state.dtype == alog.dtype == torch.float32
        and alog.shape == bias.shape == (48,)
        and state.shape[1:] == (48, 128, 128)
        and state.stride()[1:] == (16384, 128, 1)
        and state.stride(0) >= 48 * 128 * 128
        and x.is_cuda
    )


def q4_impl(layer, stock, log, tuned=None):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    from .recurrent import fused_sigmoid_gating_delta_rule_update
    from .state import supported

    def core(mixed_qkv, b, a, core_attn_out):
        metadata = gdn.get_forward_context().attn_metadata
        meta = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
        if not isinstance(meta, gdn.GDNAttentionMetadata) or meta.num_decodes:
            return stock(mixed_qkv, b, a, core_attn_out)
        if meta.num_prefills:
            if (
                layer.tp_size == 1
                and mixed_qkv.dtype == torch.bfloat16
                and mixed_qkv.device == layer.kv_cache[1].device
                and supported(
                    layer.kv_cache[1],
                    meta.prefill_state_indices,
                    meta.prefill_has_initial_state,
                    meta.num_prefills,
                    tuned=tuned is not None,
                )
            ):
                log(f"prefill-state mixed={meta.spec_sequence_masks is not None}")
                return _prefill(layer, meta, mixed_qkv, b, a, core_attn_out, tuned)
            return stock(mixed_qkv, b, a, core_attn_out)
        if meta.spec_sequence_masks is None or meta.num_spec_decodes not in GDN_Q4:
            return stock(mixed_qkv, b, a, core_attn_out)
        n = meta.num_spec_decodes
        rows = meta.num_actual_tokens
        indices = meta.spec_state_indices_tensor
        offsets = meta.spec_query_start_loc
        accepted = meta.num_accepted_tokens
        state = layer.kv_cache[1]
        x = mixed_qkv[:rows]
        if rows != n * 4 or not _supported(
            x,
            b[:rows],
            a[:rows],
            layer.A_log,
            layer.dt_bias,
            state,
            indices,
            offsets,
            accepted,
            n,
        ):
            return stock(mixed_qkv, b.contiguous(), a.contiguous(), core_attn_out)
        # From here on, neither conv nor recurrent state may be updated again.
        conv = layer.kv_cache[0]
        if not gdn.is_conv_state_dim_first():
            conv = conv.transpose(-1, -2)
        w = layer.conv1d.weight
        x = gdn.causal_conv1d_update(
            x,
            conv,
            w.view(w.size(0), w.size(2)),
            layer.conv1d.bias,
            layer.activation,
            conv_state_indices=indices[:, 0][:n],
            num_accepted_tokens=accepted,
            query_start_loc=offsets,
            max_query_len=4,
            validate_data=False,
        )
        q, k, v = (
            part.view(1, rows, -1, 128) for part in x.split([2048, 2048, 6144], dim=-1)
        )
        if tuned is not None and tuned.update(
            n,
            q,
            k,
            v,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            indices,
            accepted,
            offsets,
            state,
            core_attn_out[:rows],
        ):
            log(f"vec4 {n}")
            return
        bv, warps = GDN_Q4[n]
        log(f"q4 {n} pitch={x.stride(0)} ba={a.stride(0)}")
        result, _ = fused_sigmoid_gating_delta_rule_update(
            layer.A_log,
            a[:rows],
            b[:rows],
            layer.dt_bias,
            q,
            k,
            v,
            initial_state=state,
            ssm_state_indices=indices,
            cu_seqlens=offsets[: n + 1],
            num_accepted_tokens=accepted,
            use_qk_l2norm_in_kernel=True,
            kernel_cfg={"BV": bv, "num_warps": warps},
        )
        core_attn_out[:rows] = result.squeeze(0)

    return core


def packed_forward(layer, stock, tuned=None):
    """Skip the two BA copies made by the generic frontend for pure Q4."""
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    if tuned is not None:
        from .tuned.ba import launch
        from .tuned.config import BA

    def forward(hidden_states):
        rows = hidden_states.size(0)
        if rows not in Q4_ROWS or hidden_states.dtype != torch.bfloat16:
            return stock(hidden_states)
        metadata = gdn.get_forward_context().attn_metadata
        meta = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
        if not (
            isinstance(meta, gdn.GDNAttentionMetadata)
            and meta.spec_sequence_masks is not None
            and not meta.num_prefills
            and not meta.num_decodes
            and meta.num_actual_tokens == rows == 4 * meta.num_spec_decodes
            and layer.tp_size == 1
            and layer.key_dim == 2048
            and layer.value_dim == 6144
            and layer.head_v_dim == 128
        ):
            return stock(hidden_states)
        packed, _ = layer.in_proj_qkvz(hidden_states)
        proj = layer.in_proj_ba
        weight = getattr(proj, "weight", None)
        if (
            tuned is not None
            and rows in BA
            and weight is not None
            and weight.is_cuda
            and weight.device == hidden_states.device
            and weight.shape == (96, 5120)
            and hidden_states.shape == (rows, 5120)
            and weight.is_contiguous()
            and hidden_states.is_contiguous()
            and weight.dtype == hidden_states.dtype == torch.bfloat16
            and proj.bias is None
            and proj.tp_size == 1
            and type(proj.quant_method).__name__ == "UnquantizedLinearMethod"
        ):
            ba = launch(hidden_states, weight, BA[rows])
        else:
            ba, _ = proj(hidden_states)
        qkv, z = packed.split([10240, 6144], dim=-1)
        b, a = ba.chunk(2, dim=-1)
        result = hidden_states.new_zeros((rows, 48, 128))
        torch.ops.vllm.qwen_gdn_attention_core(
            qkv, b, a, result, layer_name=gdn._encode_layer_name(layer.prefix)
        )
        if getattr(tuned, "INTEGRATED", False):
            from .binding import _hit
            from .tuned.fusions import project_gdn

            projected = project_gdn(layer, result, z)
            if projected is not None:
                _hit(f"strided-gdn {rows}")
                return projected
        return layer._output_projection(result, z.reshape(rows, 48, 128))

    return forward


def _prefill(layer, meta, x, b, a, out, tuned=None):
    """Use stock conv, spec recurrence and chunk math with indexed state I/O."""
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    from .state import gather, scatter

    conv, pool = layer.kv_cache[:2]
    if not gdn.is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    w = layer.conv1d.weight
    w = w.view(w.size(0), w.size(2))
    rows = meta.num_actual_tokens
    x, b, a = x[:rows], b[:rows], a[:rows]
    mixed = meta.spec_sequence_masks is not None
    if mixed:
        # Keep the original spec operator for mixed lengths. The spec and
        # prefill subsets own disjoint conv and recurrent state slots.
        idx = meta.spec_token_indx
        indices = meta.spec_state_indices_tensor
        n = meta.num_spec_decodes
        spec = gdn.causal_conv1d_update(
            x.index_select(0, idx),
            conv,
            w,
            layer.conv1d.bias,
            layer.activation,
            conv_state_indices=indices[:n, 0],
            num_accepted_tokens=meta.num_accepted_tokens,
            query_start_loc=meta.spec_query_start_loc,
            max_query_len=indices.size(-1),
            validate_data=False,
        )
        q, k, v = layer.rearrange_mixed_qkv(spec)
        result, _ = gdn.fused_sigmoid_gating_delta_rule_update(
            A_log=layer.A_log,
            a=a.index_select(0, idx),
            b=b.index_select(0, idx),
            dt_bias=layer.dt_bias,
            q=q,
            k=k,
            v=v,
            initial_state=pool,
            inplace_final_state=True,
            cu_seqlens=meta.spec_query_start_loc[: n + 1],
            ssm_state_indices=indices,
            num_accepted_tokens=meta.num_accepted_tokens,
            use_qk_l2norm_in_kernel=True,
        )
        out[:rows].index_copy_(0, idx, result.squeeze(0))
        x, a, b = (t.index_select(0, meta.non_spec_token_indx) for t in (x, a, b))

    conv_fn = gdn.causal_conv1d_fn
    if (
        tuned is not None
        and 4096 <= x.shape[0] <= 16384
        and x.shape[1] == 10240
        and x.stride(1) == 1
        and w.shape == (10240, 4)
        and layer.conv1d.bias is None
        and layer.activation in ("silu", "swish")
        and x.dtype == torch.bfloat16
    ):
        from .tuned.conv import causal_conv1d_fn as conv_fn
    x = conv_fn(
        x.T,
        w,
        layer.conv1d.bias,
        activation=layer.activation,
        conv_states=conv,
        has_initial_state=meta.has_initial_state,
        cache_indices=meta.non_spec_state_indices_tensor,
        query_start_loc=meta.non_spec_query_start_loc,
        metadata=meta,
    ).T
    q, k, v, g, beta = gdn.fused_post_conv_prep(
        conv_output=x,
        a=a,
        b=b,
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        num_k_heads=layer.num_k_heads // layer.tp_size,
        head_k_dim=layer.head_k_dim,
        head_v_dim=layer.head_v_dim,
        apply_l2norm=True,
        output_g_exp=False,
    )
    slots = meta.prefill_state_indices
    result, final = layer.chunk_gated_delta_rule(
        q=q.unsqueeze(0),
        k=k.unsqueeze(0),
        v=v.unsqueeze(0),
        g=g.unsqueeze(0),
        beta=beta.unsqueeze(0),
        initial_state=gather(pool, slots, meta.prefill_has_initial_state),
        output_final_state=True,
        cu_seqlens=meta.prefill_query_start_loc,
        chunk_indices=meta.chunk_indices,
        chunk_offsets=meta.chunk_offsets,
        use_qk_l2norm_in_kernel=False,
    )
    scatter(pool, slots, final)
    if mixed:
        out[:rows].index_copy_(0, meta.non_spec_token_indx, result.squeeze(0))
    else:
        out[:rows].copy_(result.squeeze(0))
