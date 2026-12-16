# SPDX-License-Identifier: Apache-2.0
"""Opt-in dispatch for an unpadded, single-sequence Qwen GDN prefill."""

from __future__ import annotations

import functools

import torch

_CERT = "_hcu_gdn_single_prefill"


def _tag_single(cu, cpu, indices):
    # Keep the CPU lengths from the normal builder. The CK varlen interface
    # otherwise copies cu_seqlens to CPU for every layer.
    if (
        torch.is_tensor(cpu)
        and cpu.device.type == "cpu"
        and cpu.shape == (2,)
        and torch.is_tensor(cu)
        and cu.shape == (2,)
        and torch.is_tensor(indices)
    ):
        start, end = cpu.tolist()
        if start == 0 and 512 <= end <= 30000:
            setattr(indices, _CERT, (cu, end))


@functools.lru_cache(maxsize=8)
def _resolve(index):
    props = torch.cuda.get_device_properties(index)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        return None
    try:
        from aiter.ops.ck_gdn import ck_gdn_prefill
    except ImportError:
        return None
    return ck_gdn_prefill


def _try_ck(p):
    if (
        p.get("output_final_state") is not True
        or p.get("use_qk_l2norm_in_kernel") is not False
        or p.get("core_attn_out") is not None
        or p.get("scale") is not None
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
    ):
        return None
    tag = getattr(p.get("chunk_indices"), _CERT, None)
    if tag is None or tag[0] is not p.get("cu_seqlens"):
        return None
    t = tag[1]
    q = p["q"]
    if not torch.is_tensor(q) or not q.is_cuda or torch.cuda.is_current_stream_capturing():
        return None
    # Q/K have already been normalized by fused_post_conv_prep. The recurrent
    # cache uses [V,K] and g is natural log decay, not log2 decay.
    for name, shape, dtype in (
        ("q", (1, t, 16, 128), torch.bfloat16),
        ("k", (1, t, 16, 128), torch.bfloat16),
        ("v", (1, t, 32, 128), torch.bfloat16),
        ("g", (1, t, 32), torch.float32),
        ("beta", (1, t, 32), torch.float32),
        ("initial_state", (1, 32, 128, 128), torch.float32),
    ):
        x = p.get(name)
        if (
            not torch.is_tensor(x)
            or x.device != q.device
            or x.shape != shape
            or x.dtype != dtype
            or not x.is_contiguous()
        ):
            return None
    backend = _resolve(q.device.index)
    if backend is None:
        return None
    # The installed adapter sizes and allocates workspace on the current stream.
    out, state = backend(
        q[0],
        p["k"][0],
        p["v"][0],
        p["g"][0],
        p["beta"][0],
        initial_state=p["initial_state"],
        output_final_state=True,
        use_exp2=False,
        transpose_state=True,
        scale=128**-0.5,
    )
    return out.unsqueeze(0), state


def install(qwen):
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

    from vllm_hcu.platforms import envs as henvs

    mixed_ck = getattr(henvs, "VLLM_HCU_GDN_MIXED_CK", False)
    if mixed_ck:
        from . import _gdn_mixed_ck
        _gdn_mixed_ck.install(qwen)

    builder = GDNAttentionMetadataBuilder
    build = builder._build_chunk_metadata
    original = qwen.fla_chunk_gated_delta_rule
    if not getattr(build, _CERT, False):
        @functools.wraps(build)
        def metadata(self, prefill_query_start_loc, prefill_query_start_loc_cpu, device):
            result = build(self, prefill_query_start_loc, prefill_query_start_loc_cpu, device)
            if mixed_ck:
                _gdn_mixed_ck.tag(prefill_query_start_loc, prefill_query_start_loc_cpu, result[0])
            _tag_single(prefill_query_start_loc, prefill_query_start_loc_cpu, result[0])
            return result

        setattr(metadata, _CERT, True)
        builder._build_chunk_metadata = metadata

    @functools.wraps(original)
    def dispatch(*args, **kwargs):
        if not args and getattr(kwargs.get("chunk_indices"), _CERT, None) is not None:
            from ._gdn_backend import AITER, requested_backend

            if requested_backend("prefill") == AITER:
                result = _try_ck(kwargs)
                if result is not None:
                    qwen.logger.info_once("Selected gfx936 CK single GDN prefill")
                    return result
        return original(*args, **kwargs)

    qwen.fla_chunk_gated_delta_rule = dispatch
