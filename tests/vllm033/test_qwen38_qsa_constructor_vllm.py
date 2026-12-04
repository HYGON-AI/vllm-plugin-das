# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Real Core constructor/cache specs with CPU native-leaf metadata doubles.

These tests qualify construction, genuine dtype propagation and fusion policy.
They do not execute model math, initialize a TP group or qualify device kernels.
"""

from types import FunctionType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm.models.qwen4_exp.amd.model")

from hcu_vllm_das import qwen38_qsa as provider  # noqa: E402


def construct(cache_dtype):
    from vllm.config import CacheConfig
    from vllm.models.qwen4_exp.amd import model

    text = model.Qwen4ExpTextConfig()
    cache = CacheConfig(block_size=64, cache_dtype=cache_dtype)
    cfg = SimpleNamespace(
        cache_config=cache,
        model_config=SimpleNamespace(dtype=torch.bfloat16, multimodal_config=None),
        compilation_config=SimpleNamespace(static_forward_context={}),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    seen = []

    def observe():
        seen.append(cache.cache_dtype)
        assert cache.cache_dtype == cache_dtype

    def linear(*args, **kwargs):
        observe()
        return torch.nn.Identity()

    def indexer(*args, **kwargs):
        observe()
        return SimpleNamespace(output_width=64, use_fused_pre_indexer=True)

    class Impl:
        def __init__(self, *args, **kwargs):
            observe()
            self.kv_cache_dtype = args[6]
            self.octave_fmt = None

    fn = provider.Qwen38QSAAttention.__init__
    namespace = dict(fn.__globals__)
    leaves = dict(
        QKVParallelLinear=linear,
        RowParallelLinear=linear,
        QSAIndexer=indexer,
        GemmaRMSNorm=linear,
        get_rope=lambda **kwargs: SimpleNamespace(is_neox_style=True),
        mrope_positions_factor=lambda config: 1,
        get_tensor_model_parallel_world_size=lambda: 1,
        Qwen4ExpQSAFlashAttentionImpl=Impl,
    )
    assert set(leaves) <= namespace.keys(), (
        "Core constructor native-leaf contract drift"
    )
    namespace.update(leaves)
    constructor = FunctionType(
        fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__
    )
    constructor.__kwdefaults__ = fn.__kwdefaults__
    layer = provider.Qwen38QSAAttention.__new__(provider.Qwen38QSAAttention)
    constructor(layer, vllm_config=cfg, config=text, layer_id=0, prefix="layers.0")
    assert cache is cfg.cache_config and cache.cache_dtype == cache_dtype
    assert seen and all(value == cache_dtype for value in seen)
    return layer, cfg


@pytest.mark.parametrize("dtype,fused", [("auto", True), ("fp8_e5m2", False)])
def test_real_dtype_reaches_every_constructor_leaf_and_cache_spec(dtype, fused):
    layer, cfg = construct(dtype)
    spec = layer.get_kv_cache_spec(cfg)
    assert layer.kv_cache_dtype == dtype and layer.impl.kv_cache_dtype == dtype
    assert layer.get_attn_backend() is provider.Qwen38QSABackend
    assert layer.use_fused_qsa_prepare is fused
    assert spec.dtype == layer.kv_cache_torch_dtype
    from vllm.v1.kv_cache_interface import KVQuantMode

    expected = KVQuantMode.FP8_PER_TENSOR if dtype == "fp8_e5m2" else KVQuantMode.NONE
    assert spec.kv_quant_mode == expected


def test_unimplemented_storage_is_rejected_by_original_admission():
    with pytest.raises(NotImplementedError, match="main KV cache"):
        construct("fp8_e4m3")


def test_e5m2_impl_initializes_the_real_hcu_owner(monkeypatch):
    # Keep the actual HCU constructor and its dtype/head/parallel admission.
    # Only the final native reader is doubled. Core keeps __new__ initialization.
    def reader(*args, **kwargs):
        return None

    monkeypatch.setattr(provider, "load_fp8_reader", lambda: reader)
    impl = provider.Qwen38QSAImpl(8, 256, 0.0625, 2, None, None, "fp8_e5m2")
    assert impl.kv_cache_dtype == "fp8_e5m2"
    assert impl.head_size == 256 and impl.num_kv_heads == 2
    assert impl.sliding_window == (-1, -1) and impl.sinks is None
    assert impl.octave_fmt is None and impl._fp8_reader is reader
    assert impl.supports_quant_query_input is False
    impl.pcp_world_size = 2
    with pytest.raises(NotImplementedError, match="context parallelism"):
        provider.Qwen38QSAImpl.__init__(impl, 8, 256, 0.0625, 2, None, None, "fp8_e5m2")
