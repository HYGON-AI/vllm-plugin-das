# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 PLE execution shared by the normal and pinned embedding paths."""

from functools import wraps

import torch

from ._diagnostics import check_failure

# Upstream operator names are part of the dispatcher ABI.
_IDS = "qwen4_exp_amd_ple_ngram_ids"
_PINNED = "qwen4_exp_amd_ple_ngram_embedding_pinned"
_EMBEDDING = "qwen4_exp_amd_ple_ngram_embedding"


def log_ple_init(prefix, config, method, weight):
    # Log here so both the filename and logger name are backend-neutral.
    from vllm.logger import init_logger

    init_logger(__name__).info(
        "Initialized PLE embedding %s: "
        "quantization_config=%s, quantization_method=%s, "
        "weight_dtype=%s, weight_device=%s, pinned=%s",
        prefix,
        type(config).__name__,
        type(method).__name__,
        weight.dtype,
        weight.device,
        weight.is_pinned(),
    )


def guard_ple_init(init):
    """Handle construction failures outside the backend-specific module."""
    @wraps(init)
    def guarded(self, *args, **kwargs):
        try:
            return init(self, *args, **kwargs)
        except Exception as exc:
            check_failure(exc)
            raise

    return guarded


def _dispatch(name, *args):
    try:
        return getattr(torch.ops.vllm, name)(*args)
    except Exception as exc:
        check_failure(exc)
        raise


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
    if getattr(self, "_lookahead", False):
        ids, self._pending_ids = self._pending_ids, None
        mlp, self._previous_mlp = self._previous_mlp, None
        if ids is None or mlp is None or ids.shape[0] != input_ids.shape[0]:
            raise RuntimeError("Missing or mismatched Qwen4Exp PLE lookahead")
        table = self.ngram_embedding
        dtype = table.embedding_method.lookup_dtype(table)
        # During replay the registered kernel handles failures inside the graph.
        if torch.compiler.is_compiling():
            output = torch.ops.vllm.hcu_ple_finish(
                ids, mlp, self.layer_name, self.embedding_dim, dtype
            )
        else:
            output = _dispatch(
                "hcu_ple_finish", ids, mlp, self.layer_name, self.embedding_dim, dtype
            )
        return self._sp_shard_embeddings(output) if self.use_sequence_parallel else output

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
