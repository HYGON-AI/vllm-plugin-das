# SPDX-License-Identifier: Apache-2.0
"""One decoder layer of lookahead for the AMD Qwen4Exp pinned PLE table."""

from functools import partial

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.qwen4_exp.amd import ple_layer
from vllm.utils.torch_utils import direct_register_custom_op

from .ple_amd import HcuQwen4NGramEmbedding

logger = init_logger("vllm.hcu_ple_prefetch")


def _allow_overlap(ctx):
    # A side stream cannot span two independently captured attention segments.
    return ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE


def _start(input_ids: torch.Tensor, starts: torch.Tensor, context: torch.Tensor,
           ids: torch.Tensor, name: str) -> None:
    ple_layer.qwen4_exp_amd_ple_ngram_ids(input_ids, starts, context, ids, name)
    ctx = get_forward_context()
    if _allow_overlap(ctx):
        table = ctx.no_compile_layers[name].ple_embedding.ngram_embedding
        table.start_prefetch(ids)
        logger.info_once("HCU Qwen4Exp Core pinned PLE prefetch started: %s", name)


def _finish(
    ids: torch.Tensor, previous_mlp: torch.Tensor, output: torch.Tensor, name: str
) -> None:
    # Keep the join after the preceding decoder even if Inductor would
    # otherwise sink its independent computation past the lookup.
    del previous_mlp
    ctx = get_forward_context()
    table = ctx.no_compile_layers[name].ple_embedding.ngram_embedding
    if _allow_overlap(ctx):
        result = table.finalize_prefetch(total_tokens=ids.shape[0])
    else:
        result = table.sync_lookup(ids).flatten(-2)
    output.copy_(result)


# Keep Core's stream and ETP handling opaque to Inductor. The ID tensor is a
# graph edge, not a sentinel: it must remain live until the UVA read is joined.
direct_register_custom_op("hcu_ple_start", _start, mutates_args=["ids"])
direct_register_custom_op("hcu_ple_finish", _finish, mutates_args=["output"])


def _lookahead(ngram, module, args, kwargs):
    ngram._previous_mlp = None
    inputs = kwargs["input_ids"].reshape(-1)
    ids = inputs.new_empty((inputs.shape[0], ngram.ngram_heads), dtype=torch.int64)
    torch.ops.vllm.hcu_ple_start(
        inputs, kwargs["query_start_loc"], kwargs["ngram_context"], ids, ngram.layer_name
    )
    ngram._pending_ids = ids


def _after_decoder(ngram, module, args, output):
    # AMD decoder returns (hidden_states, mlp_out, injection).
    ngram._previous_mlp = output[1]


def configure(backbone, config):
    """Only target decoders have a fixed predecessor; never hook draft layers."""
    parallel = config.parallel_config
    if (
        not config.engram_config or not config.engram_config.cpu_offload
        or parallel.enable_dbo or parallel.ubatch_size > 1
    ):
        return
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if device.gcnArchName.split(":")[0] != "gfx936":
        return
    for i in range(backbone.start_layer + 1, backbone.end_layer):
        ple = getattr(backbone.layers[i], "ple", None)
        ngram = getattr(ple, "ple_embedding", None)
        if not isinstance(ngram, HcuQwen4NGramEmbedding) or ngram._lookahead:
            continue
        table = ngram.ngram_embedding
        if not table.supports_prefetch:
            continue
        methods = ("start_prefetch", "finalize_prefetch")
        if not all(callable(getattr(table, f, None)) for f in methods):
            raise RuntimeError("Qwen4Exp PLE lookahead needs Core pinned-host prefetch")
        backbone.layers[i - 1].register_forward_pre_hook(
            partial(_lookahead, ngram), with_kwargs=True
        )
        backbone.layers[i - 1].register_forward_hook(partial(_after_decoder, ngram))
        ngram._lookahead = True
        logger.info("HCU Qwen4Exp pinned PLE lookahead enabled: %s", ngram.layer_name)
