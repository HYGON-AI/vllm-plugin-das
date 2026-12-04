# SPDX-License-Identifier: Apache-2.0
"""Load upstream Qwen4 models after publishing plugin PLE overrides."""

from vllm.models.qwen4_exp.common import ngram_embedding
from vllm.platforms import current_platform

from . import ple

ngram_embedding.Qwen4ExpPLEEmbeddingMethod.from_quant_config = staticmethod(
    ple.from_quant_config
)
if current_platform.is_rocm():
    from vllm.models.qwen4_exp.amd import ple_layer

    from .ple_amd import HcuQwen4NGramEmbedding

    ple_layer.Qwen4ExpNGramEmbedding = HcuQwen4NGramEmbedding
else:
    from vllm.models.qwen4_exp.nvidia import ngram_embedding as nvidia_ngram

    from .ple_nvidia import HcuQwen4NGramEmbedding

    nvidia_ngram.Qwen4ExpNGramEmbedding = HcuQwen4NGramEmbedding

from vllm.models.qwen4_exp import (  # noqa: E402, F401
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpMTP,
)
