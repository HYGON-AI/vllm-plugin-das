# SPDX-License-Identifier: Apache-2.0
"""Reuse identical activation codes across HY4 projections."""

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym

logger = init_logger("vllm.hy4.shared_query_int8")


class SharedQueryInt8:
    def __init__(self, attention_projection, indexer_projection, width, consumer):
        self.width = width
        self.consumer = consumer
        self._attention = attention_projection.forward
        self._indexer = indexer_projection.forward
        self.cached = None
        attention_projection.forward = self._project_attention
        indexer_projection.forward = self._project_indexer

    @staticmethod
    def supports(attention_projection, indexer_projection):
        return all(
            get_input_quant_key(layer) == kInt8DynamicTokenSym and layer.bias is None
            for layer in (attention_projection, indexer_projection)
        )

    def _project_attention(self, query):
        if (query.ndim != 2 or query.shape[1] != self.width or not query.numel()
                or query.dtype != torch.bfloat16 or not query.is_cuda
                or not query.is_contiguous()):
            return self._attention(query)
        from lightop.quant import per_token_quant_int8

        codes, scales = per_token_quant_int8(query)
        quantized = QuantizedActivation(
            codes, scales, query.dtype, query.shape, kInt8DynamicTokenSym
        )
        self.cached = (query, quantized)
        return self._attention(quantized)

    def _project_indexer(self, query):
        cached = self.cached
        if cached is not None and cached[0] is query:
            self.cached = None
            if self.consumer == "gate":
                stream = torch.cuda.current_stream(query.device)
                cached[1].data.record_stream(stream)
                cached[1].scale.record_stream(stream)
            logger.info_once("HY4 reuses token INT8 input for %s", self.consumer)
            return self._indexer(cached[1])
        return self._indexer(query)
