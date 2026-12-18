# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Q4-only recurrent path inside the existing GDN custom op."""

import torch

_CONFIG = {1: (8, 1), 2: (64, 4), 4: (16, 1), 8: (16, 1), 16: (16, 1), 32: (32, 1)}


def _supported(x, b, a, alog, bias, state, indices, offsets, accepted, n):
    if n not in _CONFIG or any(t is None for t in (x, indices, offsets, accepted)):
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


def q4_impl(layer, stock, log):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    from .recurrent import fused_sigmoid_gating_delta_rule_update

    def core(mixed_qkv, b, a, core_attn_out):
        metadata = gdn.get_forward_context().attn_metadata
        meta = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
        if (
            not isinstance(meta, gdn.GDNAttentionMetadata)
            or meta.spec_sequence_masks is None
            or meta.num_prefills
            or meta.num_decodes
            or meta.num_spec_decodes not in _CONFIG
        ):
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
        bv, warps = _CONFIG[n]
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


def packed_forward(layer, stock):
    """Skip the two BA copies made by the generic frontend for pure Q4."""
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    def forward(hidden_states):
        rows = hidden_states.size(0)
        if rows not in (4, 8, 16, 32, 64, 128) or hidden_states.dtype != torch.bfloat16:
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
        ba, _ = layer.in_proj_ba(hidden_states)
        qkv, z = packed.split([10240, 6144], dim=-1)
        b, a = ba.chunk(2, dim=-1)
        result = hidden_states.new_zeros((rows, 48, 128))
        torch.ops.vllm.qwen_gdn_attention_core(
            qkv, b, a, result, layer_name=gdn._encode_layer_name(layer.prefix)
        )
        return layer._output_projection(result, z.reshape(rows, 48, 128))

    return forward
