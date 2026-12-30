# SPDX-License-Identifier: Apache-2.0
"""One decoder layer of lookahead for the HCU Qwen4Exp pinned PLE table."""

from functools import partial

import torch
from vllm.config import CUDAGraphMode
from vllm.distributed import get_etp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.qwen4_exp.amd import ple_layer
from vllm.utils.torch_utils import direct_register_custom_op

from ..environment import ple_prefetch_enabled
from .ple_loader import HcuQwen4NGramEmbedding

logger = init_logger("vllm.hcu_ple_prefetch")


def _allow_overlap(ctx):
    # A side stream cannot span two independently captured attention segments.
    return ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE


def _start(input_ids: torch.Tensor, starts: torch.Tensor, context: torch.Tensor,
           ids: torch.Tensor, name: str) -> None:
    ctx = get_forward_context()
    layer = ctx.no_compile_layers[name].ple_embedding
    ids.copy_(ple_layer.ple_ngram_ids(
        input_ids=input_ids.reshape(-1), query_start_loc=starts,
        ngram_context=context, layer_multipliers=layer.layer_multipliers,
        ngram_heads_vocab_sizes=layer.ngram_heads_vocab_sizes,
        ngram_heads_offsets=layer.ngram_heads_offsets,
        eos_token_id=layer.eos_token_id, heads_per_ngram=layer.heads_per_ngram,
    ))
    if _allow_overlap(ctx):
        table = layer.ngram_embedding
        table.start_prefetch(ids)
        logger.info_once("HCU Qwen4Exp Core pinned PLE prefetch started: %s", name)


def _finish(
    ids: torch.Tensor, previous_mlp: torch.Tensor, name: str, width: int, dtype: torch.dtype
) -> torch.Tensor:
    # Keep the join after the preceding decoder even if Inductor would
    # otherwise sink its independent computation past the lookup.
    del previous_mlp
    ctx = get_forward_context()
    table = ctx.no_compile_layers[name].ple_embedding.ngram_embedding
    if _allow_overlap(ctx):
        # Core returns fresh storage, not a view of the reusable prefetch buffer.
        return table.finalize_prefetch(total_tokens=ids.shape[0])
    return table.sync_lookup(ids).flatten(-2)


def _finish_fake(ids, previous_mlp, name, width, dtype):
    return ids.new_empty((ids.shape[0], width), dtype=dtype)


# Keep Core's stream and ETP handling opaque to Inductor. The ID tensor is a
# graph edge, not a sentinel: it must remain live until the UVA read is joined.
direct_register_custom_op("hcu_ple_start", _start, mutates_args=["ids"])
direct_register_custom_op("hcu_ple_finish", _finish, fake_impl=_finish_fake)


def _lookahead(ngram, module, args, kwargs):
    ngram._previous_mlp = None
    inputs = kwargs["input_ids"].reshape(-1)
    ids = inputs.new_empty((inputs.shape[0], ngram.ngram_heads), dtype=torch.int64)
    torch.ops.vllm.hcu_ple_start(
        inputs, kwargs["query_start_loc"], kwargs["ngram_context"], ids, ngram.layer_name
    )
    ngram._pending_ids = ids


def _after_decoder(ngram, module, args, output):
    # HCU decoder returns (hidden_states, mlp_out, injection).
    ngram._previous_mlp = output[1]


def _local_plan(backbone, config):
    parallel = config.parallel_config
    if (
        not ple_prefetch_enabled()
        or not config.engram_config or not config.engram_config.cpu_offload
        or parallel.enable_dbo or parallel.ubatch_size > 1
    ):
        return ()
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if device.gcnArchName.split(":")[0] != "gfx936":
        return ()
    layers = []
    for i in range(backbone.start_layer + 1, backbone.end_layer):
        ple = getattr(backbone.layers[i], "ple", None)
        ngram = getattr(ple, "ple_embedding", None)
        if not isinstance(ngram, HcuQwen4NGramEmbedding):
            continue
        table = ngram.ngram_embedding
        supported = getattr(table, "supports_prefetch", None)
        if supported is False:
            continue
        if supported is not True:
            raise RuntimeError(f"PLE layer {i} needs a boolean supports_prefetch")
        # A compiled model can also run PIECEWISE, which uses sync_lookup.
        for method in ("start_prefetch", "finalize_prefetch", "sync_lookup"):
            if not callable(getattr(table, method, None)):
                raise RuntimeError(f"PLE layer {i} needs callable {method}")
        layers.append(i)
    return tuple(layers)


def _agreed_plan(backbone, config):
    # ETP may span DP ranks. Even disabled workers must join this one-time
    # handshake before any rank can move a gather ahead of the decoder.
    group = get_etp_group()
    if group.world_size == 1:
        return _local_plan(backbone, config)
    try:
        plan = _local_plan(backbone, config)
    except Exception as exc:
        # Capability properties may raise arbitrary exceptions. Report them
        # to peers before failing; never catch errors from the collective.
        plan = f"{type(exc).__name__}: {exc}"
    plans = [None] * group.world_size
    torch.distributed.all_gather_object(plans, plan, group=group.cpu_group)
    if isinstance(plan, str) or any(peer != plan for peer in plans):
        raise RuntimeError(f"Inconsistent or invalid ETP PLE prefetch plans: {plans}")
    return plan


def configure(backbone, config):
    """Only target decoders have a fixed predecessor; never hook draft layers."""
    for i in _agreed_plan(backbone, config):
        ngram = backbone.layers[i].ple.ple_embedding
        if ngram._lookahead:
            continue
        backbone.layers[i - 1].register_forward_pre_hook(
            partial(_lookahead, ngram), with_kwargs=True
        )
        backbone.layers[i - 1].register_forward_hook(partial(_after_decoder, ngram))
        ngram._lookahead = True
        logger.info("HCU Qwen4Exp pinned PLE lookahead enabled: %s", ngram.layer_name)
