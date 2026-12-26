# SPDX-License-Identifier: Apache-2.0
"""Real v0.36 configuration owners; no capture, weights or device execution."""

from hcu_vllm_das.adapter_api import adapter_module as _adapter_module

import inspect

import pytest
import torch

from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode, VllmConfig
from vllm.config.device import DeviceConfig


@pytest.mark.parametrize("query_len,requests,expected", [
    (1, [1, 2, 4, 8, 16], [1, 2, 4, 8, 16]),
    (3, [1, 2, 3], [3, 6, 9]),
    (4, [1, 2, 4], [4, 8, 16]),
    (3, [], []),
])
def test_official_decode_graph_sizes(query_len, requests, expected):
    config = VllmConfig(device_config=DeviceConfig("cpu"))
    config.compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_cudagraph_capture_request_sizes=requests,
        prefill_cudagraph_capture_token_sizes=[7],
    )
    config._split_cudagraph_capture_sizes(False, {query_len: 16})
    c = config.compilation_config
    assert c.decode_cudagraph_capture_request_sizes == requests
    assert c.prefill_cudagraph_capture_token_sizes == [7]
    assert c.cudagraph_capture_sizes == expected
    assert c.max_cudagraph_capture_size == max(expected, default=0)
    assert not torch.cuda.is_initialized()


def test_official_size_rounding_rejects_an_impossible_capture_limit():
    config = VllmConfig(device_config=DeviceConfig("cpu"))
    config.compilation_config = CompilationConfig(
        prefill_cudagraph_capture_token_sizes=[1],
        decode_cudagraph_capture_request_sizes=[1, 3],
        max_decode_cudagraph_capture_requests=2,
    )
    with pytest.raises(ValueError, match="above max_decode_cudagraph_capture_requests"):
        config._split_cudagraph_capture_sizes(False, {3: 16})


@pytest.mark.parametrize(
    "backend,dp_size,expected",
    [
        ("deepep_high_throughput", 2, CUDAGraphMode.NONE),
        ("deepep_high_throughput", 1, CUDAGraphMode.FULL_DECODE_ONLY),
        ("deepep_low_latency", 2, CUDAGraphMode.FULL_DECODE_ONLY),
    ],
)
def test_official_deepep_graph_policy(backend, dp_size, expected):
    config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        use_inductor_graph_partition=False,
    )
    config.set_splitting_ops_for_v1(backend, dp_size)
    assert config.cudagraph_mode is expected
    assert not torch.cuda.is_initialized()


def _config(mode, graph_mode, inductor_partition):
    compilation = CompilationConfig(
        mode=mode,
        cudagraph_mode=graph_mode,
        use_inductor_graph_partition=inductor_partition,
    )
    config = VllmConfig(device_config=DeviceConfig("cpu"), compilation_config=compilation)
    compilation.set_splitting_ops_for_v1("naive", 1)
    return config


def test_adapter_split_registration_keeps_the_official_configuration_methods():
    methods = {
        (VllmConfig, "_split_cudagraph_capture_sizes"): VllmConfig._split_cudagraph_capture_sizes,
        (CompilationConfig, "set_splitting_ops_for_v1"): CompilationConfig.set_splitting_ops_for_v1,
    }
    owner = _adapter_module('v41_fp8_indexer')

    stock = tuple(CompilationConfig._attention_ops)
    config = _config(CompilationMode.VLLM_COMPILE, CUDAGraphMode.PIECEWISE, False)
    compilation = config.compilation_config
    original = tuple(compilation.splitting_ops)
    assert owner.OP_NAME not in original
    assert owner.register_splitting_op(config)
    assert compilation.splitting_ops == [*original, owner.OP_NAME]
    assert owner.register_splitting_op(config)
    assert compilation.splitting_ops.count(owner.OP_NAME) == 1
    assert tuple(CompilationConfig._attention_ops) == stock
    for (cls, name), method in methods.items():
        assert vars(cls)[name] is method
        assert method.__code__.co_filename == inspect.getsourcefile(cls)
    other = _config(CompilationMode.VLLM_COMPILE, CUDAGraphMode.PIECEWISE, False)
    assert owner.OP_NAME not in other.compilation_config.splitting_ops
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize(
    "mode,graph_mode,inductor_partition",
    [
        (CompilationMode.NONE, CUDAGraphMode.NONE, False),
        (CompilationMode.VLLM_COMPILE, CUDAGraphMode.NONE, False),
        (CompilationMode.VLLM_COMPILE, CUDAGraphMode.FULL, False),
        (CompilationMode.VLLM_COMPILE, CUDAGraphMode.PIECEWISE, True),
    ],
)
def test_adapter_does_not_append_a_dynamo_split_outside_piecewise(mode, graph_mode, inductor_partition):
    owner = _adapter_module('v41_fp8_indexer')

    config = _config(mode, graph_mode, inductor_partition)
    before = list(config.compilation_config.splitting_ops)
    assert owner.register_splitting_op(config) is False
    assert config.compilation_config.splitting_ops == before
    assert owner.OP_NAME not in before
    assert not torch.cuda.is_initialized()
