from types import SimpleNamespace

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs

from hcu_vllm_das.qwen4 import ple


def select(schemes):
    config = SimpleNamespace(get_scheme_dict=lambda linear, layer_name: schemes.pop(0))
    return ple._compressed_tensors_embedding_method(config, "test", len(schemes))


def test_channel_int8_requires_consistent_shards():
    weights = QuantizationArgs(num_bits=8, type="int", strategy="channel", symmetric=True)
    scheme = {"weights": weights, "format": "int-quantized"}
    method = select([scheme, scheme])
    assert type(method) is ple.Qwen4ExpPLEPerRowEmbeddingMethod
    assert method.storage_dtype == torch.int8
    assert select([{**scheme, "format": "pack-quantized"}]) is None
    with pytest.raises(ValueError, match="same weight scheme"):
        select([scheme, None])
    for field, value in (("num_bits", 4), ("dynamic", True), ("symmetric", False),
                         ("strategy", "tensor")):
        assert select([{**scheme, "weights": weights.model_copy(update={field: value})}]) is None
    floating = weights.model_copy(update={"type": "float"})
    method = select([{"weights": floating, "format": "float-quantized"}])
    assert type(method) is ple.Qwen4ExpPLEChannelFp8EmbeddingMethod
