# SPDX-License-Identifier: Apache-2.0
"""Share immutable IndexPool inputs within one PCP forward."""

import torch
from vllm.config import CUDAGraphMode

from .indexpool_prepare import prepare_query_metadata
from .pcp_global_write import pcp_causal_gather


def _view(tensor):
    # Separate wrappers of the same input slice can reach different layers.
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype


def prepare_pcp_inputs(context, metadata, keys, positions, ratio):
    mapping = metadata.pcp
    # Keys are layer-specific. Even ranks without local queries participate.
    cache_keys = pcp_causal_gather(keys, mapping)
    stream = torch.cuda.current_stream(positions.device)
    # FULL must record fresh producers. PIECEWISE excludes the attention op.
    cache = {} if context.cudagraph_runtime_mode == CUDAGraphMode.FULL else (
        context.additional_kwargs.setdefault("hcu_hyv4_pcp_indexpool", {})
    )
    # attach_writes shares one mapping across all layers of this forward and
    # the model passes the same coordinates to each layer. Never let a local
    # pointer, stream or token count decide whether a rank joins a collective.
    key = id(mapping)
    if key not in cache:
        gathered = pcp_causal_gather(positions.movedim(-1, 0), mapping)
        cache[key] = (mapping, stream, gathered.movedim(0, -1))
    _, producer, coordinates = cache[key]
    if stream != producer:
        stream.wait_stream(producer)
        coordinates.record_stream(stream)

    query = None
    tokens = metadata.num_actual_tokens
    if tokens:
        starts, lengths = metadata.query_start_loc, metadata.seq_lens
        query_key = (key, stream.cuda_stream, _view(starts), _view(lengths), tokens, ratio)
        if query_key not in cache:
            # Keep the sources alive for the lifetime of the local view keys.
            cache[query_key] = (
                starts, lengths, prepare_query_metadata(starts, lengths, tokens, ratio)
            )
        query = cache[query_key][-1]
    return cache_keys, coordinates, query
