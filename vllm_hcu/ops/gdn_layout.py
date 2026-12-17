# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen GDN layout and launch selection for long gfx936 prefill."""

import functools
import logging
import os

import torch

_LOG = logging.getLogger("vllm.hcu.gdn_layout")
_logged = set()
ENABLED = os.environ.get("VLLM_HCU_GDN_PREFILL_LAYOUT", "0") == "1"


def _once(key, n):
    if key not in _logged:
        _logged.add(key)
        _LOG.info("Selected GDN %s for long prefill, tokens=%d", key, n)


@functools.lru_cache(maxsize=8)
def _device(index):
    return torch.cuda.get_device_properties(index).gcnArchName.startswith("gfx936")


def _blocks(decodes, bounds):
    ids, offsets = list(range(decodes)), [0] * decodes
    for i, (left, right) in enumerate(zip(bounds, bounds[1:])):
        count = (right - left + 31) // 32
        ids.extend([decodes + i] * count)
        offsets.extend(range(count))
    return ids, offsets


def _plan(md, bounds, device):
    # tag() supplies host lengths. Only the scheduling plan is cached. Its
    # values depend on lengths, never on the identity of requests or slots.
    key = md.num_decode_tokens, bounds, device, torch.cuda.current_stream(device).cuda_stream
    previous = getattr(md.chunk_indices, "_hcu_conv_plan", None)
    if previous is not None and previous[0] == key:
        return previous[1]
    host = torch.tensor(_blocks(key[0], bounds), dtype=torch.int32,
                        device="cpu", pin_memory=True)
    data = host.to(device, non_blocking=True)
    md.chunk_indices._hcu_conv_plan = (key, data)
    return data


def _conv_weight(weight):
    # Match patch_gdn_causal_conv1d, including output-last NN parameters.
    if weight.shape == (8192, 1, 4) and weight.is_contiguous():
        return weight
    if weight.shape != (4, 1, 8192) or not weight.is_contiguous():
        return None

    from vllm_hcu.patch.worker.op_opt._gdn_common import (
        normalize_nn_conv_weight,
        use_nn_layout,
    )

    if not use_nn_layout():
        return None
    canonical = normalize_nn_conv_weight(weight.view(4, 8192), 8192, "mixed GDN")
    return canonical.view(8192, 1, 4)


def _trace_layout(w, state, slots, x):
    if "geometry" not in _logged:
        _logged.add("geometry")
        _LOG.info(
            "GDN layout input weight=%s state=%s strides=%s slots=%d "
            "dtypes=%s/%s/%s",
            tuple(w.shape), tuple(state.shape), state.stride(), slots.stride(0),
            w.dtype, state.dtype, x.dtype,
        )


def mixed_conv(md, x, w, state, slots, cu, bounds):
    # Called only after _gdn_mixed_ck.plan has approved the complete batch.
    # No API retry is safe after a convolution modifies persistent state.
    if x.is_cuda:
        _trace_layout(w, state, slots, x)
    if not (
        x.is_cuda and 8192 <= len(x) <= 30100 and x.stride(1) == 1
        and x.dtype == state.dtype == w.dtype == torch.bfloat16
        and state.device == x.device == w.device
        and state.ndim == 3 and state.shape[1:] == (8192, 3)
        and state.stride(1) == 1 and state.stride(2) >= 8192
        and slots.is_contiguous() and cu.is_contiguous()
        and md.has_initial_state.is_contiguous()
        and _device(x.device.index) and not torch.cuda.is_current_stream_capturing()
    ):
        return None
    from vllm.model_executor.layers.mamba.ops import causal_conv1d as op

    launch = getattr(op, "_causal_conv1d_fwd_kernel", None)
    if launch is None or not _compatible(launch):
        return None
    w = _conv_weight(w)
    if w is None:
        return None
    blocks = _plan(md, bounds, x.device)
    out = torch.empty((len(x), 8192), dtype=x.dtype, device=x.device)
    # Use the installed vLLM convolution, including its original slot guards.
    launch[(blocks.shape[1], 32)](
        x.T, w.view(8192, 4), None, state, slots, md.has_initial_state,
        cu, blocks[0], blocks[1], None, None, None, None, out.T,
        8192, state.shape[0], 1, x.stride(0), 4, 1,
        *state.stride(), 1, 1, 8192, 0, op.PAD_SLOT_ID, op.NULL_BLOCK_ID,
        HAS_BIAS=False, KERNEL_WIDTH=4, SILU_ACTIVATION=True,
        IS_APC_ENABLED=False, HAS_NULL_BLOCK=op.NULL_BLOCK_ID is not None,
        NP2_STATELEN=4, BLOCK_M=32, BLOCK_N=256, num_warps=1, num_stages=2,
        launch_pdl=False,
    )
    _once("conv32", len(x))
    return out


_EXPECTED_ARGS = tuple("""
x_ptr w_ptr bias_ptr initial_states_ptr cache_indices_ptr has_initial_states_ptr
query_start_loc_ptr batch_ptr token_chunk_offset_ptr block_idx_first_scheduled_token
block_idx_last_scheduled_token initial_state_idx num_computed_tokens o_ptr dim
num_cache_lines stride_x_dim stride_x_token stride_w_dim stride_w_width
stride_istate_seq stride_istate_dim stride_istate_token stride_cache_indices
stride_o_dim stride_o_token stride_block_m pad_slot_id null_block_id HAS_BIAS
KERNEL_WIDTH SILU_ACTIVATION IS_APC_ENABLED HAS_NULL_BLOCK NP2_STATELEN BLOCK_M
BLOCK_N launch_pdl
""".split())


def _compatible(launch):
    return tuple(getattr(launch, "arg_names", ())) == _EXPECTED_ARGS


def grouped_norm(x, z, weight, eps, fallback):
    # One group per 128-wide head. Only the (small) weight is repeated.
    if (
        8192 <= x.shape[0] <= 30100 and x.is_cuda
        and x.is_contiguous() and z.stride() == (12288, 128, 1)
        and weight.is_contiguous() and x.device == z.device == weight.device
        and x.dtype == z.dtype == weight.dtype == torch.bfloat16
        and _device(x.device.index) and not torch.is_grad_enabled()
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
            layer_norm_fwd,
        )

        result = layer_norm_fwd(
            x.view(-1, 4096), weight.repeat(32), None, eps, z=z.view(-1, 4096),
            group_size=128, norm_before_gate=True, is_rms_norm=True,
            activation="silu",
        )[0]
        _once("grouped gate", len(x))
        return result.view_as(x)
    return fallback(
        x.reshape(-1, 128), z.reshape(-1, 128), weight, eps,
    ).view_as(x)
