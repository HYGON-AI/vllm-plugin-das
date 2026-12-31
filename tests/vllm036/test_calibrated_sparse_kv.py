# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for calibrated sparse KV scales loaded by Core."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm", reason="requires Core's AutoWeightsLoader")
from vllm.model_executor.models.utils import AutoWeightsLoader

from hcu_vllm_das.quantization.calibrated_sparse_kv import attach_scales


@pytest.fixture
def scheme():
    return dict(type="float", num_bits=8, strategy="tensor", symmetric=True,
                dynamic=False, dtype="float8_e4m3fn", require_checkpoint_scales=True)


@pytest.fixture
def layer():
    with torch.device("cpu"):
        module = torch.nn.Module()
        module.kv_cache_dtype = "fp8_e4m3"
        module.kv_cache = torch.tensor([])
        for name in ("_k_scale", "_v_scale"):
            module.register_buffer(name, torch.ones((), dtype=torch.float32))
            setattr(module, name + "_cpu", torch.ones((), dtype=torch.float32))
            setattr(module, name + "_float", 1.0)
        yield module


def _load(layer, k=None, v=None):
    loader = AutoWeightsLoader(layer)
    for key, value in (("attn.k_scale", k), ("attn.v_scale", v)):
        if value is not None:
            assert loader.load_weights(iter([(key, torch.tensor(value))])) == {key}


def _reload(layer, k=None, v=None):
    _load(layer, k, v)
    layer.attn.quant_method.process_weights_after_loading(layer.attn)


def _check(layer, k, v):
    for name, value in (("_k_scale", k), ("_v_scale", v)):
        assert layer.get_buffer(name).item() == value
        cpu = getattr(layer, name + "_cpu")
        assert cpu.device.type == "cpu" and cpu.item() == value
        assert getattr(layer, name + "_float") == value


@pytest.mark.parametrize("dtype,expected", [
    ("fp8_e4m3", (0.125, 0.375)), ("bfloat16", (1.0, 1.0)),
])
def test_load_separate_checkpoint_shards(layer, scheme, dtype, expected):
    layer.kv_cache_dtype = dtype
    buffers = (layer._k_scale, layer._v_scale)
    attach_scales(layer, scheme)
    assert getattr(layer, "quant_method", None) is None
    for key in ("attn.k_scale", "attn.v_scale"):
        param = layer.get_parameter(key)
        assert param.dtype == torch.float32 and param.numel() == 1
    _reload(layer, 0.125, [0.375])
    assert layer._k_scale is buffers[0] and layer._v_scale is buffers[1]
    _check(layer, *expected)


@pytest.mark.parametrize("order", ["kv", "vk"])
def test_partial_rounds_cannot_complete_each_other(layer, scheme, order):
    attach_scales(layer, scheme)
    _reload(layer, 0.125, 0.375)
    for key in order:
        with pytest.raises(ValueError, match="scale pair"):
            _reload(layer, **{key: 0.25})
        _check(layer, 0.125, 0.375)
    _reload(layer, 0.5, 0.75)
    _check(layer, 0.5, 0.75)


def test_bound_cache_rejects_changes_until_unbound(layer, scheme):
    attach_scales(layer, scheme)
    _reload(layer, 0.125, 0.375)
    layer.kv_cache = torch.zeros(1)
    _reload(layer, 0.125, 0.375)
    with pytest.raises(ValueError, match="bound"):
        _reload(layer, 0.125, 0.75)
    _check(layer, 0.125, 0.375)
    layer.kv_cache = torch.tensor([])
    with pytest.raises(ValueError, match="scale pair"):
        _reload(layer, k=0.5)
    _reload(layer, 0.5, 0.75)
    _check(layer, 0.5, 0.75)


@pytest.mark.parametrize("defer", [False, True])
def test_core_layerwise_reload_preserves_live_storage(layer, scheme, defer):
    from vllm.model_executor.model_loader.reload import layerwise

    attach_scales(layer, scheme)
    buffers = (layer._k_scale, layer._v_scale)
    layerwise.record_metadata_for_reloading(layer)
    _reload(layer, 0.125, 0.375)
    for k, v in ((0.5, 0.75), (0.25, 0.625)):
        layerwise.initialize_layerwise_reload(layer, defer_processing=defer)
        _load(layer, k, v)
        layerwise.finalize_layerwise_processing(layer, None)
        assert layer._k_scale is buffers[0] and layer._v_scale is buffers[1]
        _check(layer, k, v)
    layerwise.initialize_layerwise_reload(layer, defer_processing=defer)
    _load(layer, v=0.75)
    with pytest.raises(ValueError, match="scale pair"):
        layerwise.finalize_layerwise_processing(layer, None)
    _check(layer, 0.25, 0.625)


@pytest.mark.parametrize("key", ["k", "v"])
@pytest.mark.parametrize("bad", [0.0, -0.5, float("nan"), float("inf"), [0.25, 0.5]])
def test_invalid_scale_is_rejected(layer, scheme, key, bad):
    attach_scales(layer, scheme)
    with pytest.raises(ValueError, match="scalar weight|scale pair"):
        _reload(layer, **{"k": 0.25, "v": 0.25, key: bad})
    with pytest.raises(ValueError, match="scale pair"):
        _reload(layer, **{key: 0.5})
    _check(layer, 1.0, 1.0)


def test_reject_per_head_scheme(layer, scheme):
    with pytest.raises(ValueError, match="per-tensor"):
        attach_scales(layer, dict(scheme, strategy="attn_head"))


def test_existing_attention_is_preserved(layer, scheme):
    layer.attn = owner = torch.nn.Module()
    with pytest.raises(ValueError, match="owner"):
        attach_scales(layer, scheme)
    assert layer.attn is owner


def test_second_attachment_preserves_existing_owner(layer, scheme):
    attach_scales(layer, scheme)
    owner, method = layer.attn, layer.attn.quant_method
    k, v = owner.k_scale, owner.v_scale
    with pytest.raises(ValueError, match="owner"):
        attach_scales(layer, scheme)
    assert layer.attn is owner and owner.quant_method is method
    assert owner.k_scale is k and owner.v_scale is v
