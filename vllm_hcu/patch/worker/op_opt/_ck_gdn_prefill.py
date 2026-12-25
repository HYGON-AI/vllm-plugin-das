# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Opt-in CK whole-prefill for the qualified Qwen post-conv contract."""

from __future__ import annotations

import functools
import importlib
import os

import torch

from ._common import require_exact_signature

_HOST_BOUNDS = '_hcu_ck_prefill_host_bounds'


def _valid_bounds(bounds, count, tokens):
    """CK cannot consume empty/padded rows; let the original path own them."""
    return (count >= 2 and isinstance(bounds, (tuple, list)) and len(bounds) == count
            and all(type(value) is int for value in bounds)
            and bounds[0] == 0 and bounds[-1] == tokens
            and all(0 <= lo < hi <= tokens
                    for lo, hi in zip(bounds, bounds[1:])))


def _load_ck_kernels():
    """Resolve optional CK only after the call's effective backend is known."""
    name = 'aiter.ops.ck_gdn'
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name is None or not (name == exc.name or name.startswith(exc.name + '.')):
            raise
        return None
    kernels = (getattr(module, 'ck_gdn_prefill', None),
               getattr(module, 'ck_gdn_prefill_alloc_workspace', None))
    return kernels if all(callable(kernel) for kernel in kernels) else None


def _install_cpu_metadata(builder, ck_enabled):
    """Keep the builder's canonical CPU bounds on its exact GPU tensor."""
    original = builder._build_chunk_metadata
    if getattr(original, '_hcu_ck_cpu_metadata', False):
        return False
    require_exact_signature(original, 'GDNBuilder._build_chunk_metadata',
        positional=('self', 'prefill_query_start_loc', 'prefill_query_start_loc_cpu', 'device'))

    @functools.wraps(original)
    def build(self, prefill_query_start_loc, prefill_query_start_loc_cpu, device):
        # Snapshot values, not a view of the reused pinned scheduler buffer.
        bounds = (tuple(prefill_query_start_loc_cpu.tolist())
                  if ck_enabled() and prefill_query_start_loc_cpu.device.type == 'cpu'
                  and prefill_query_start_loc_cpu.dtype in (torch.int32, torch.int64)
                  else None)
        result = original(self, prefill_query_start_loc, prefill_query_start_loc_cpu, device)
        if bounds is not None:
            setattr(prefill_query_start_loc, _HOST_BOUNDS, bounds)
        elif hasattr(prefill_query_start_loc, _HOST_BOUNDS):
            delattr(prefill_query_start_loc, _HOST_BOUNDS)
        return result

    build._hcu_ck_cpu_metadata = True
    builder._build_chunk_metadata = build
    return True


def _capture_failure(field, q, k, v, g, beta, state, cu, reference, result):
    """Freeze the worst head/sequence for an independent FP32 investigation."""
    folder = os.environ.get('VLLM_HCU_QWEN_CK_GDN_AUDIT_CAPTURE')
    if not folder:
        return
    import bisect
    from pathlib import Path
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    boundaries = cu.cpu().tolist()
    if field == 'state':
        # The final state is indexed by sequence, with no token dimension.
        error = (result[1].float() - reference[1].to(q.device).float()).abs()
        sequence, head = divmod(int(error.argmax()) // (128 * 128), 32)
        token = None
    else:
        expected = reference[0].to(q.device).float()
        margin = (result[0].float() - expected).abs() - .002 - .03 * expected.abs()
        token, head = divmod(int(margin.argmax()) // 128, 32)
        sequence = bisect.bisect_right(boundaries, token) - 1
    start, end = boundaries[sequence:sequence + 2]
    sample = dict(q=q[0, start:end, head // 2], k=k[0, start:end, head // 2],
                  v=v[0, start:end, head], g=g[0, start:end, head], beta=beta[0, start:end, head],
                  initial_state=state[sequence, head] if state is not None else None,
                  native_output=reference[0][0, start:end, head], ck_output=result[0][0, start:end, head],
                  native_state=reference[1][sequence, head] if reference[1] is not None else None,
                  ck_state=result[1][sequence, head] if result[1] is not None else None)
    sample = {name: value.detach().to("cpu", copy=True, memory_format=torch.contiguous_format) if value is not None else None for name, value in sample.items()}
    sample['metadata'] = dict(field=field, tokens=q.shape[1], sequence=sequence, start=start, end=end,
                              head=head, token=token, scale=128 ** -.5,
                              scope='one complete real sequence/head; FP32 oracle investigation, no performance result')
    torch.save(sample, path / 'failed_head_sequence.pt')


def _raise_audit_failure(field, shape, maximum, relative, *sample):
    failure = AssertionError((field, shape, maximum, relative))
    try:
        _capture_failure(field, *sample)
    except Exception as exc:
        # A diagnostic I/O failure must not replace the numerical error.
        raise failure from exc
    raise failure


def _supported(q, k, v, g, beta, state, cu, normalize, output, max_tokens=65535):
    if normalize or output is not None:
        return False
    if q.ndim != 4 or q.shape[0] != 1 or not 8192 <= q.shape[1] <= max_tokens:
        return False
    tokens = q.shape[1]
    if q.shape != (1, tokens, 16, 128) or k.shape != q.shape:
        return False
    if v.shape != (1, tokens, 32, 128):
        return False
    if g is None or beta is None or g.shape != (1, tokens, 32) or beta.shape != g.shape:
        return False
    tensors = (q, k, v, g, beta)
    if any(not x.is_cuda or x.device != q.device or not x.is_contiguous() for x in tensors):
        return False
    if any(x.dtype != torch.bfloat16 for x in (q, k, v)):
        return False
    if g.dtype != torch.float32 or beta.dtype != torch.float32:
        return False
    if cu is None or cu.ndim != 1 or cu.numel() < 2 or not cu.is_contiguous():
        return False
    if cu.device != q.device or cu.dtype not in (torch.int32, torch.int64):
        return False
    if state is not None and (
        state.shape != (cu.numel() - 1, 32, 128, 128)
        or state.device != q.device or state.dtype != torch.float32
        or not state.is_contiguous()
    ):
        return False
    return torch.cuda.get_device_properties(q.device).gcnArchName.startswith('gfx936')


def install(qwen):
    """Patch only Qwen's method; default-off and no shared FLA symbol changes."""
    from vllm_hcu.platforms import envs as henvs

    if (not henvs.custom_ops_enabled()
            or os.environ.get('VLLM_HCU_QWEN_CK_GDN_PREFILL', '0') != '1'):
        return False
    cls = qwen.ChunkGatedDeltaRule
    original = cls.forward_native
    if getattr(original, '_hcu_ck_gdn_prefill', False):
        return False
    require_exact_signature(original, 'Qwen.ChunkGatedDeltaRule.forward_native',
        positional=('self', 'q', 'k', 'v', 'g', 'beta', 'initial_state',
                    'output_final_state', 'cu_seqlens', 'chunk_indices',
                    'chunk_offsets', 'use_qk_l2norm_in_kernel', 'core_attn_out'),
        defaults={'cu_seqlens': None, 'chunk_indices': None, 'chunk_offsets': None,
                  'use_qk_l2norm_in_kernel': True, 'core_attn_out': None})
    from vllm.logger import init_logger
    from ._gdn_backend import AITER, requested_backend
    logger = init_logger('vllm.' + __name__)
    audit = os.environ.get('VLLM_HCU_QWEN_CK_GDN_AUDIT', '0') == '1'
    cpu_metadata = os.environ.get('VLLM_HCU_QWEN_CK_GDN_CPU_METADATA', '0') == '1'
    grouped = os.environ.get('VLLM_HCU_QWEN_CK_GDN_GROUPED', '0') == '1'
    group_tokens = int(os.environ.get('VLLM_HCU_QWEN_CK_GDN_GROUP_TOKENS', '32768'))
    if group_tokens not in (32768, 49152, 65536):
        raise ValueError('Unsupported CK GDN group-token limit')
    max_tokens = int(os.environ.get('VLLM_HCU_QWEN_CK_GDN_MAX_TOKENS', '65535'))
    if max_tokens not in (65535, 98304, 131070):
        raise ValueError('Unsupported CK GDN max-token limit')
    unresolved = object()
    kernels = unresolved

    def ck_enabled():
        # The builder runs before the first lazy CK lookup. Once absence is
        # confirmed, skip both snapshot creation and device metadata copies.
        return (kernels is not None and henvs.custom_ops_enabled()
                and requested_backend('prefill') == AITER)

    if cpu_metadata:
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
        _install_cpu_metadata(GDNAttentionMetadataBuilder, ck_enabled)

    @functools.wraps(original)
    @torch.compiler.disable
    def forward(self, q, k, v, g, beta, initial_state, output_final_state,
                cu_seqlens=None, chunk_indices=None, chunk_offsets=None,
                use_qk_l2norm_in_kernel=True, core_attn_out=None):
        nonlocal kernels
        # Read the recorded model/CLI choice at execution, never at import or
        # callback installation, and keep the process master dynamically live.
        if (not ck_enabled()
                or not _supported(q, k, v, g, beta, initial_state, cu_seqlens,
                                  use_qk_l2norm_in_kernel, core_attn_out, max_tokens)
                # D2H is unsafe during capture. Even a CPU snapshot would
                # freeze this batch's CK grouping into subsequent replays.
                or torch.cuda.is_current_stream_capturing()):
            return original(self, q, k, v, g, beta, initial_state, output_final_state,
                            cu_seqlens, chunk_indices, chunk_offsets,
                            use_qk_l2norm_in_kernel, core_attn_out)
        host_bounds = getattr(cu_seqlens, _HOST_BOUNDS, None) if cpu_metadata else None
        boundaries = host_bounds if host_bounds is not None else cu_seqlens.cpu().tolist()
        if not _valid_bounds(boundaries, cu_seqlens.numel(), q.shape[1]):
            return original(self, q, k, v, g, beta, initial_state, output_final_state,
                            cu_seqlens, chunk_indices, chunk_offsets,
                            use_qk_l2norm_in_kernel, core_attn_out)
        if kernels is unresolved:
            kernels = _load_ck_kernels()
        if kernels is None:
            logger.warning_once('Optional CK GDN prefill unavailable; retaining original prefill')
            return original(self, q, k, v, g, beta, initial_state, output_final_state,
                            cu_seqlens, chunk_indices, chunk_offsets,
                            use_qk_l2norm_in_kernel, core_attn_out)
        ck_gdn_prefill, ck_gdn_prefill_alloc_workspace = kernels
        # APC dense-state gather/masking and pool scatter remain owned by Qwen.
        # A fresh allocator-managed workspace avoids retaining ~3 GB across
        # vision/KV peaks. The native output tensors retain their own storage.
        if audit:
            state_before = initial_state.clone() if initial_state is not None else None
            reference = original(self, q, k, v, g, beta, initial_state,
                                 output_final_state, cu_seqlens, chunk_indices,
                                 chunk_offsets, use_qk_l2norm_in_kernel, core_attn_out)
            # Audit needs both results, unlike inference. Offload its native
            # reference and release audit-only allocator fragmentation before
            # launching CK; this path is never used for performance timing.
            reference = tuple(x.cpu() if x is not None else None for x in reference)
            torch.cuda.empty_cache()
        # The existing CK varlen wrapper itself copies cu to CPU. Read those
        # boundaries once here, then call its fixed-sequence entry without
        # repeated native D2H copies. Never pass CK zero-length rows.
        if host_bounds is not None:
            if audit:
                if tuple(host_bounds) != tuple(cu_seqlens.cpu().tolist()):
                    raise RuntimeError('CPU/GPU prefill metadata disagree')
                logger.info('HCU CK GDN cpu_metadata_match tokens=%s sequences=%s', q.shape[1], len(host_bounds) - 1)
            logger.info_once('HCU CK GDN CPU metadata selected: canonical builder snapshot; no per-layer D2H')
        else:
            if cpu_metadata:
                logger.warning_once('HCU CK GDN CPU metadata missing; retaining validated GPU-to-CPU path')
        flags = dict(use_exp2=False, transpose_state=True, qk_l2norm=False,
                     output_final_state=True)
        block = 32768
        if grouped:
            from ._ck_gdn_grouped import grouped_prefill, plan_groups
            out, final = grouped_prefill(q, k, v, g, beta, initial_state,
                                        boundaries, ck_gdn_prefill, flags, group_tokens)
            if audit:
                # The worker owns peak accounting across the entire profile run.
                logger.info(
                    'HCU CK GDN grouped_call tokens=%s sequences=%s groups=%s limit=%s '
                    'allocated_bytes=%s process_peak_bytes=%s',
                    q.shape[1], len(boundaries) - 1,
                    len(plan_groups(boundaries, group_tokens)), group_tokens,
                    torch.cuda.memory_allocated(q.device),
                    torch.cuda.max_memory_allocated(q.device),
                )
            logger.info_once('HCU CK GDN grouped prefill selected: bounded%s packed groups; original native library', group_tokens)
        elif len(boundaries) == 2 and q.shape[1] <= block:
            out, final = ck_gdn_prefill(q[0], k[0], v[0], g[0], beta[0], None,
                initial_state=initial_state, cu_seqlens=None, scale=128 ** -.5, **flags)
        else:
            limit = min(block, max(b - a for a, b in zip(boundaries, boundaries[1:])))
            scratch = ck_gdn_prefill_alloc_workspace(q[0, :limit], v[0, :limit], None, **flags)
            out = torch.empty_like(v[0])
            final = torch.empty((len(boundaries) - 1, 32, 128, 128), dtype=torch.float32, device=q.device)
            for sequence, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])):
                carry = initial_state[sequence:sequence + 1] if initial_state is not None else None
                for start in range(lo, hi, block):
                    end = min(start + block, hi)
                    part, carry = ck_gdn_prefill(q[0, start:end], k[0, start:end], v[0, start:end],
                        g[0, start:end], beta[0, start:end], scratch,
                        initial_state=carry, cu_seqlens=None, scale=128 ** -.5, **flags)
                    out[start:end].copy_(part)
                    del part
                final[sequence].copy_(carry[0])
        if not output_final_state:
            final = None
        result = (out.unsqueeze(0), final)
        if audit:
            if state_before is not None:
                assert torch.equal(initial_state.view(torch.int32), state_before.view(torch.int32)), 'CK prefill mutated input state'
            errors = []
            for field, actual, expected in zip(('output', 'state'), result, reference):
                if expected is None:
                    assert actual is None
                    continue
                expected = expected.to(device=q.device)
                assert actual.shape == expected.shape and actual.dtype == expected.dtype
                assert torch.isfinite(actual).all(), 'Nonfinite CK prefill result'
                delta = actual.float() - expected.float()
                relative = (delta.square().mean() / expected.float().square().mean().clamp_min(1e-12)).sqrt().item()
                maximum = delta.abs().max().item()
                elementwise = torch.allclose(actual, expected, atol=.002, rtol=.03)
                # Long ragged FP32-oracle qualification finds both native
                # pipelines have ~0.003 relative RMS state error. Isolated
                # near-zero entries can exceed an absolute .002 comparison
                # between two BF16-intermediate algorithms. Check state RMS
                # and the tensor-scale maximum as well as logging allclose;
                # output retains the stricter per-element check.
                acceptable = elementwise if field == 'output' else maximum <= .002 + .03 * expected.abs().max().item()
                if not acceptable or relative > .02:
                    _raise_audit_failure(field, actual.shape, maximum, relative, q, k, v, g, beta,
                                         initial_state, cu_seqlens, reference, result)
                errors.append((field, maximum, relative, elementwise))
            logger.info('HCU CK GDN shadow_pass tokens=%s sequences=%s errors=%s input_state=bitwise',
                        q.shape[1], cu_seqlens.numel() - 1, errors)
        logger.info_once('HCU CK GDN prefill active: normalized contiguous BF16, natural g, VK state, streaming32768 workspace')
        return result

    forward._hcu_ck_gdn_prefill = True
    cls.forward_native = forward
    return True
