# SPDX-License-Identifier: Apache-2.0
"""Optional gfx936 GDN convolution for vLLM 0.33 request-major prefill."""

from functools import wraps

import torch


def _max_length(metadata, common):
    batch = getattr(metadata, "num_prefills", 0)
    if not (
        1 <= batch <= 8
        and metadata.num_decodes == metadata.num_spec_decodes == 0
        and 512 <= metadata.num_prefill_tokens <= 10240
        and metadata.num_actual_tokens == metadata.num_prefill_tokens
        and metadata.spec_sequence_masks is None
    ):
        return None
    offsets = getattr(common, "query_start_loc_cpu", None)
    if not isinstance(offsets, torch.Tensor) or offsets.device.type != "cpu":
        return None
    if offsets.shape != (batch + 1,):
        return None
    starts = offsets.tolist()
    if starts[0] != 0 or starts[-1] != metadata.num_prefill_tokens:
        return None
    lengths = [end - start for start, end in zip(starts, starts[1:])]
    return max(lengths) if min(lengths) >= 3 else None


def _eligible(x, weight, bias, kwargs):
    metadata = kwargs.get("metadata")
    if not getattr(metadata, "_hcu_conv_max_length", None):
        return False
    if kwargs.keys() - {
        "activation", "metadata", "conv_states", "query_start_loc",
        "cache_indices", "has_initial_state",
    }:
        return False
    if kwargs.get("activation", "silu") not in ("silu", "swish"):
        return False
    state = kwargs.get("conv_states")
    batch = metadata.num_prefills
    if not (
        x.is_cuda and x.dtype == torch.bfloat16
        and x.shape == (8192, metadata.num_prefill_tokens)
        and x.stride(0) == 1 and x.stride(1) >= 8192 and x.stride(1) % 4 == 0
        and x.data_ptr() % 8 == 0
        and isinstance(state, torch.Tensor) and state.device == x.device
        and state.dtype == x.dtype and state.ndim == 3 and state.size(0) > 1
        and state.size(1) == 8192 and state.size(2) >= 3
        and state.stride(0) >= 8192 * state.size(2)
        and state.stride()[1:] in ((1, 8192), (state.size(2), 1))
    ):
        return False

    def dense(tensor, shape, dtype):
        return (isinstance(tensor, torch.Tensor) and tensor.device == x.device
                and tensor.shape == shape and tensor.dtype == dtype and tensor.is_contiguous())

    slots = kwargs.get("cache_indices")
    return (
        dense(weight, (8192, 4), x.dtype)
        and (bias is None or dense(bias, (8192,), x.dtype))
        and dense(kwargs.get("query_start_loc"), (batch + 1,), torch.int32)
        and isinstance(slots, torch.Tensor) and slots.device == x.device
        and slots.shape == (batch,) and slots.dtype == torch.int32 and slots.stride(0) > 0
        and dense(kwargs.get("has_initial_state"), (batch,), torch.bool)
        and getattr(torch.cuda.get_device_properties(x.device), "gcnArchName", "").startswith("gfx936")
    )


def _install(module, builder, kernel):
    original = module.causal_conv1d_fn
    if getattr(original, "_hcu_gdn_conv_prefill", False) is True:
        return
    build = builder.build

    @wraps(build)
    def with_lengths(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        result = build(self, common_prefix_len, common_attn_metadata, *args, **kwargs)
        # Cache one host hint per batch, never read device offsets in a layer.
        result._hcu_conv_max_length = _max_length(result, common_attn_metadata)
        return result

    @wraps(original)
    def conv(x, weight, bias, *args, **kwargs):
        if args or not _eligible(x, weight, bias, kwargs):
            return original(x, weight, bias, *args, **kwargs)
        # Do not retry after launch. The convolution mutates the live slots.
        return kernel(
            x.T, weight, kwargs["conv_states"], kwargs["query_start_loc"],
            kwargs["cache_indices"], kwargs["has_initial_state"], bias,
            kwargs["metadata"]._hcu_conv_max_length,
        ).T

    conv._hcu_gdn_conv_prefill = True
    builder.build = with_lengths
    module.causal_conv1d_fn = conv


def install():
    from .environment import gdn_conv1d_prefill_enabled

    if not gdn_conv1d_prefill_enabled():
        return
    try:
        from aiter.ops.fla import gdn_conv1d_prefill_mixed
    except (ImportError, OSError):
        return
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

    _install(qwen_gdn_linear_attn, GDNAttentionMetadataBuilder, gdn_conv1d_prefill_mixed)
