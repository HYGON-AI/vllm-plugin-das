# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""vLLM 0.33 prefill runtime backports for HCU."""

from __future__ import annotations

import functools
import inspect
import os
import textwrap
from dataclasses import replace

INDEXER_REUSE_ENV = "VLLM_HCU_PREFILL_INDEXER_METADATA_REUSE"
UVA_WRITE_ENV = "VLLM_HCU_PREFILL_UVA_TOKEN_IDS"
COMPRESSOR_GEMM_ENV = "VLLM_HCU_PREFILL_COMPRESSOR_GEMM"


def _rewrite_method(method, *edits):
    """Replace only the audited statements, preserving the module globals."""
    if inspect.unwrap(method) is not method:
        raise RuntimeError(f"vLLM prefill target is already wrapped: {method.__qualname__}")
    try:
        lines, first_line = inspect.getsourcelines(method)
        source = textwrap.dedent("".join(lines))
    except (OSError, TypeError) as exc:
        raise RuntimeError(
            f"cannot inspect vLLM 0.33 prefill target {method.__qualname__}"
        ) from exc
    for old, new in edits:
        if source.count(old) != 1:
            raise RuntimeError(
                f"incompatible vLLM 0.33 prefill target {method.__qualname__}"
            )
        source = source.replace(old, new, 1)
    namespace = {}
    source = "\n" * (first_line - 1) + source
    code = compile(source, method.__code__.co_filename, "exec")
    exec(code, method.__globals__, namespace)
    return functools.update_wrapper(namespace[method.__name__], method)


def slice_prefill_chunk_query(chunk, query_slice):
    if chunk is None:
        return None
    num_rows = chunk.token_end - chunk.token_start
    start = min(query_slice.start, num_rows)
    stop = min(query_slice.stop, num_rows)
    return replace(
        chunk,
        cu_seqlen_ks=chunk.cu_seqlen_ks[start:stop],
        cu_seqlen_ke=chunk.cu_seqlen_ke[start:stop],
        token_start=chunk.token_start + start,
        token_end=chunk.token_start + stop,
        skip_kv_gather=chunk.skip_kv_gather or query_slice.start > 0,
    )


def _build_indexer_metadata_with_reuse(build):
    # Keep the original PCP/DCP planning and all non-prefill code in the
    # installed builder. The cache belongs to one build and one request range.
    edits = (
        (_INDEXER_LOOP, _INDEXER_REUSE_LOOP),
        (_INDEXER_BUILD, _INDEXER_REUSE_BUILD),
    )
    if "_build_pcp_prefill_chunks" in build.__code__.co_names:
        # Core handles PCP chunks directly. Patch only its nested fallback.
        edits = tuple((textwrap.indent(old, "    "), textwrap.indent(new, "    "))
                      for old, new in edits)
    return _rewrite_method(build, *edits)


_INDEXER_LOOP = """\
        chunks = []
        for req_slice, query_slice in chunk_specs:
"""
_INDEXER_REUSE_LOOP = """\
        from collections import Counter
        from hcu_vllm_das.dsv41.prefill_runtime import slice_prefill_chunk_query

        chunks = []
        num_subchunks = Counter((r.start, r.stop) for r, _ in chunk_specs)
        whole = {}
        for req_slice, query_slice in chunk_specs:
"""
_INDEXER_BUILD = """\
            metadata = build_prefill_chunk_metadata(
                req_slice.start,
                req_slice.stop,
                query_start_loc,
                query_start_loc_cpu,
                seq_lens,
                compressed_seq_lens,
                compressed_seq_lens_cpu,
                block_table,
                self.compress_ratio,
                query_slice=query_slice,
                skip_kv_gather=query_slice.start > 0,
                dcp_rank=self.dcp_rank,
                dcp_world_size=self.dcp_world_size,
                cp_kv_cache_interleave_size=self.compressed_cp_interleave_size,
                pcp_plan=pcp_plan,
            )
"""
_INDEXER_REUSE_BUILD = """\
            key = (req_slice.start, req_slice.stop)
            shared = pcp_plan is None and num_subchunks[key] > 1
            if shared and key in whole:
                metadata = slice_prefill_chunk_query(whole[key], query_slice)
            else:
                metadata = build_prefill_chunk_metadata(
                    req_slice.start,
                    req_slice.stop,
                    query_start_loc,
                    query_start_loc_cpu,
                    seq_lens,
                    compressed_seq_lens,
                    compressed_seq_lens_cpu,
                    block_table,
                    self.compress_ratio,
                    query_slice=None if shared else query_slice,
                    skip_kv_gather=not shared and query_slice.start > 0,
                    dcp_rank=self.dcp_rank,
                    dcp_world_size=self.dcp_world_size,
                    cp_kv_cache_interleave_size=self.compressed_cp_interleave_size,
                    pcp_plan=pcp_plan,
                )
                if shared:
                    whole[key] = metadata
                    metadata = slice_prefill_chunk_query(metadata, query_slice)
"""


def _wrap_new_request_token_ids(original):
    if inspect.unwrap(original) is not original:
        raise RuntimeError(f"vLLM prefill target is already wrapped: {original.__qualname__}")
    import numpy as np

    @functools.wraps(original)
    def from_request(cls, *args, **kwargs):
        data = original(cls, *args, **kwargs)
        token_ids = data.prefill_token_ids
        if isinstance(token_ids, list) and len(token_ids) >= 8192:
            data.prefill_token_ids_int32 = np.fromiter(
                token_ids, dtype=np.int32, count=len(token_ids)
            )
        return data

    return classmethod(from_request)


def _use_staged_token_ids(add_requests):
    return _rewrite_method(
        add_requests,
        (
            "all_token_ids=new_req_data.prefill_token_ids,",
            'all_token_ids=getattr(new_req_data, "prefill_token_ids_int32", '
            "new_req_data.prefill_token_ids),",
        ),
    )


_TYPED_STAGE_GUARD = """\
    from array import array

    typed_contents = (
        self.write_contents is not None
        and self.dtype == torch.int32
        and isinstance(x, np.ndarray)
        and x.dtype == np.int32
        and x.ndim == 1
        and x.flags.c_contiguous
    )
    if (x.size == 0 if isinstance(x, np.ndarray) else not x):
"""
_TYPED_STAGE_EXTEND = """\
    if typed_contents:
        if not isinstance(self._staged_write_contents, array):
            self._staged_write_contents = array("i", self._staged_write_contents)
        self._staged_write_contents.frombytes(memoryview(x).cast("B"))
    else:
        self._staged_write_contents.extend(x)
"""
_UVA_WRITE_CONTENTS = """\
        write_contents = self.write_contents.copy_to_uva(
            self._staged_write_contents
        )
"""
_TYPED_UVA_WRITE_CONTENTS = """\
        from array import array

        contents = self._staged_write_contents
        if isinstance(contents, array):
            contents = np.frombuffer(contents, dtype=np.int32)
        write_contents = self.write_contents.copy_to_uva(contents)
        del contents
"""

_COMPRESSOR_KV_SCORE_OLD = """\
        def compressor_kv_score() -> torch.Tensor:
            return torch.mm(
                hidden_states,
                compressor.fused_wkv_wgate.weight.T,
                out_dtype=torch.float32,
            )
"""
_COMPRESSOR_KV_SCORE_NEW = """\
        def compressor_kv_score() -> torch.Tensor:
            from hcu_vllm_das.dsv41.compressor_gemm import compressor_kv_score_mm

            return compressor_kv_score_mm(
                hidden_states,
                compressor.fused_wkv_wgate.weight,
            )
"""


def _use_fast_compressor_gemm(run_parallel_input_projections):
    return _rewrite_method(
        run_parallel_input_projections,
        (_COMPRESSOR_KV_SCORE_OLD, _COMPRESSOR_KV_SCORE_NEW),
    )


_UVA_STAGE_EDITS = {
    "stage_write": (
        ("    if not x:\n", _TYPED_STAGE_GUARD),
        ("    self._staged_write_contents.extend(x)\n", _TYPED_STAGE_EXTEND),
    ),
    "apply_write": ((_UVA_WRITE_CONTENTS, _TYPED_UVA_WRITE_CONTENTS),),
    "clear_staged_writes": (
        (
            "    self._staged_write_contents.clear()\n",
            "    del self._staged_write_contents[:]\n",
        ),
    ),
}


_installed_methods = {}


def _needs_install(targets):
    # Compare raw descriptors, including classmethod, against the exact objects
    # we published. A third-party wrapper may copy the original's attributes.
    owned = [
        inspect.getattr_static(owner, name) is _installed_methods.get((owner, name))
        for owner, name in targets
    ]
    if all(owned):
        return False
    if any(owned):
        raise RuntimeError("vLLM prefill patch group is only partially installed")
    return True


def install(*, defer_projection=False):
    """Prepare all enabled patches before publishing into the loaded Core."""
    patches = []
    if os.getenv(INDEXER_REUSE_ENV, "1") == "1":
        from vllm.v1.attention.backends.mla.indexer import (
            DeepseekV32IndexerMetadataBuilder,
        )

        builder = DeepseekV32IndexerMetadataBuilder
        if _needs_install(((builder, "build"),)):
            build = _build_indexer_metadata_with_reuse(builder.build)
            patches.append((builder, "build", build))
    if os.getenv(UVA_WRITE_ENV, "1") == "1":
        from vllm.v1.core.sched.output import NewRequestData
        from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        targets = (
            (NewRequestData, "from_request"),
            (GPUModelRunner, "add_requests"),
        ) + tuple((StagedWriteTensor, name) for name in _UVA_STAGE_EDITS)
        if _needs_install(targets):
            from_request = _wrap_new_request_token_ids(NewRequestData.from_request.__func__)
            add_requests = _use_staged_token_ids(GPUModelRunner.add_requests)
            for name, edits in _UVA_STAGE_EDITS.items():
                method = _rewrite_method(getattr(StagedWriteTensor, name), *edits)
                patches.append((StagedWriteTensor, name, method))
            patches.append((NewRequestData, "from_request", from_request))
            patches.append((GPUModelRunner, "add_requests", add_requests))
    if os.getenv(COMPRESSOR_GEMM_ENV, "1") == "1":
        from vllm.models.deepseek_v41.attention import DeepseekV4Attention

        # The ROCm override delegates to the base method. The audited GEMM
        # closure belongs to this descriptor on the deployed vLLM wheel.
        name = "_run_parallel_input_projections"
        if _needs_install(((DeepseekV4Attention, name),)):
            base_projection = vars(DeepseekV4Attention)[name]
            patches.append((
                DeepseekV4Attention, name, _use_fast_compressor_gemm(base_projection)
            ))
    for owner, name, method in patches:
        setattr(owner, name, method)
        _installed_methods[owner, name] = method

    from .prefill_sample_rpc import install as install_sample_rpc

    install_sample_rpc(defer_projection=defer_projection)
