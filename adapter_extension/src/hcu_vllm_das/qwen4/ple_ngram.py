# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 PLE execution shared by the normal and pinned embedding paths."""

import builtins
import re

import torch

# Upstream operator names are part of the dispatcher ABI.
_IDS = "qwen4_exp_amd_ple_ngram_ids"
_PINNED = "qwen4_exp_amd_ple_ngram_embedding_pinned"
_EMBEDDING = "qwen4_exp_amd_ple_ngram_embedding"
_BACKEND = re.compile(r"(?<![a-z0-9])(?:lib)?amd(?:hip64|smi|gpu)?(?![a-z0-9])", re.IGNORECASE)


def _visible_backend(error):
    """Inspect the rendered exception chain without touching clean failures."""
    pending = [error]
    seen = set()
    while pending:
        exc = pending.pop()
        if id(exc) in seen:
            continue
        seen.add(id(exc))
        if _BACKEND.search(str(exc)) or any(
            _BACKEND.search(str(note)) for note in getattr(exc, "__notes__", ())
        ):
            return True
        if isinstance(exc, SyntaxError) and any(
            _BACKEND.search(field) for field in (exc.filename, exc.text) if field
        ):
            return True
        frame = exc.__traceback__
        while frame:
            if _BACKEND.search(frame.tb_frame.f_code.co_filename):
                return True
            frame = frame.tb_next
        if isinstance(exc, getattr(builtins, "ExceptionGroup", ())):
            pending.extend(exc.exceptions)
        if exc.__cause__ is not None:
            pending.append(exc.__cause__)
        elif not exc.__suppress_context__ and exc.__context__ is not None:
            pending.append(exc.__context__)
    return False


def _safe_error(exc):
    if not _visible_backend(exc):
        return exc
    if isinstance(exc, getattr(builtins, "ExceptionGroup", ())):
        return builtins.ExceptionGroup(
            _BACKEND.sub("<backend>", exc.message),
            [_safe_error(child) for child in exc.exceptions],
        )
    message = _BACKEND.sub("<backend>", str(exc))
    if isinstance(exc, torch.OutOfMemoryError):
        return torch.OutOfMemoryError(message)
    if isinstance(exc, OSError) and exc.errno is not None:
        return OSError(exc.errno, _BACKEND.sub("<backend>", str(exc.strerror)))
    if isinstance(exc, (AttributeError, ValueError, TypeError, RuntimeError,
                        AssertionError, LookupError, ImportError)):
        try:
            return type(exc)(message)
        except (TypeError, ValueError):
            pass
    return RuntimeError(message)


def _dispatch(name, *args):
    try:
        getattr(torch.ops.vllm, name)(*args)
    except Exception as exc:
        error = _safe_error(exc)
        if error is exc:
            raise
        raise error from None


# FX must capture the wrapper, not inline the dispatcher and lose its handler.
@torch.library.custom_op("hcu_vllm_das::ple_ids", mutates_args={"output"})
def _graph_ids(
    inputs: torch.Tensor, starts: torch.Tensor, context: torch.Tensor,
    output: torch.Tensor, layer: str,
) -> None:
    _dispatch(_IDS, inputs, starts, context, output, layer)


@torch.library.custom_op("hcu_vllm_das::ple_embedding", mutates_args={"output"})
def _graph_embedding(
    ids: torch.Tensor, output: torch.Tensor, layer: str, pinned: bool,
) -> None:
    _dispatch(_PINNED if pinned else _EMBEDDING, ids, output, layer)


def _call_op(name, *args):
    if not torch.compiler.is_compiling():
        _dispatch(name, *args)
    elif name == _IDS:
        _graph_ids(*args)
    else:
        _graph_embedding(*args, name == _PINNED)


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
