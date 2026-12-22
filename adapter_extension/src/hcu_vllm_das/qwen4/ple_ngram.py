# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 PLE execution shared by the normal and pinned embedding paths."""

import re

import torch

# Upstream operator names are part of the dispatcher ABI.
_IDS = "qwen4_exp_amd_ple_ngram_ids"
_PINNED = "qwen4_exp_amd_ple_ngram_embedding_pinned"
_EMBEDDING = "qwen4_exp_amd_ple_ngram_embedding"
_BACKEND = re.compile(r"(?<![a-z0-9])(?:lib)?amd(?:hip64|smi|gpu)?(?![a-z0-9])", re.IGNORECASE)


def _call_op(name, *args):
    try:
        getattr(torch.ops.vllm, name)(*args)
    except Exception as exc:
        # The extension also runs without the legacy plugin installed.
        detail = str(exc)
        message = _BACKEND.sub("<backend>", detail)
        if (
            message == detail
            and exc.__cause__ is None
            and exc.__context__ is None
            and not getattr(exc, "__notes__", None)
        ):
            frame = exc.__traceback__
            while frame and not _BACKEND.search(frame.tb_frame.f_code.co_filename):
                frame = frame.tb_next
            if frame is None:
                raise
        if isinstance(exc, torch.OutOfMemoryError):
            raise torch.OutOfMemoryError(message) from None
        if isinstance(exc, OSError) and exc.errno is not None:
            raise OSError(exc.errno, _BACKEND.sub("<backend>", str(exc.strerror))) from None
        if type(exc) in (AttributeError, ValueError, TypeError, NotImplementedError, AssertionError):
            raise type(exc)(message) from None
        raise RuntimeError(message) from None


def forward(
    self,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
) -> torch.Tensor:
    """Return full embeddings or a token shard after combining vocabulary owners."""
    input_ids = input_ids.reshape(-1)
    ngram_ids = input_ids.new_empty(
        (input_ids.shape[0], self.ngram_heads), dtype=torch.int64
    )
    _call_op(
        _IDS,
        input_ids,
        query_start_loc,
        ngram_context,
        ngram_ids,
        self.layer_name,
    )
    embedding = self.ngram_embedding
    if embedding.supports_prefetch:
        output = ngram_ids.new_empty(
            (ngram_ids.shape[0], self.embedding_dim),
            dtype=embedding.embedding_method.lookup_dtype(embedding),
        )
        _call_op(
            _PINNED,
            ngram_ids,
            output,
            self.layer_name,
        )
    else:
        output = ngram_ids.new_empty(
            (ngram_ids.shape[0], self.embedding_dim),
            dtype=embedding.params_dtype,
        )
        _call_op(
            _EMBEDDING,
            ngram_ids,
            output,
            self.layer_name,
        )
    if not self.use_sequence_parallel:
        return output
    return self._sp_shard_embeddings(output)
