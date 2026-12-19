# SPDX-License-Identifier: Apache-2.0
"""Exercise native layerwise checkpoint loading with Step5 FP8 weights on CPU."""
import pytest
import torch


def _load(param, loaded_weight):
    param.data.copy_(loaded_weight)


def _linear(rows, cols, dtype=torch.bfloat16):
    module = torch.nn.Linear(cols, rows, bias=False, dtype=dtype)
    module.weight.weight_loader = _load
    return module


def _check(captured, actual, weight):
    from vllm_hcu.ops.step5.fp8_dense import quantize_weight_fp8

    expected = quantize_weight_fp8(weight)
    for saved, current, reference in zip(captured, actual, expected):
        assert saved.data_ptr() == current.data_ptr()
        assert torch.equal(saved.view(torch.uint8), reference.view(torch.uint8))


@torch.no_grad()
@pytest.mark.parametrize("transposed", [False, True])
def test_dense_reload_keeps_quantized_storage(transposed):
    from vllm.model_executor.model_loader.reload import layerwise
    from vllm_hcu.models.step5_text import Step5FP8LinearMethod

    layer = _linear(8, 16) if transposed else _linear(16, 8)
    layer.input_size_per_partition, layer.output_size_per_partition = 8, 16
    layer.quant_method = Step5FP8LinearMethod()
    layerwise.record_metadata_for_reloading(layer)
    with torch.inference_mode():
        layer.quant_method.process_weights_after_loading(layer)
    captured = layer.fp8_wq, layer.fp8_ws
    for step in (1, 2):
        weight = torch.arange(128, dtype=torch.bfloat16).reshape(8, 16) + step
        layerwise.initialize_layerwise_reload(layer)
        layer.weight.weight_loader(layer.weight, weight if transposed else weight.t())
        layerwise.finalize_layerwise_reload(layer, None)
        _check(captured, (layer.fp8_wq, layer.fp8_ws), weight)
        assert not layer.weight.numel()


@torch.no_grad()
@pytest.mark.parametrize("include_indexer", [False, True])
def test_fused_weights_reload_in_any_order(monkeypatch, include_indexer):
    from vllm.model_executor.model_loader.reload import layerwise
    from vllm_hcu.models import step5_text as text
    from vllm_hcu.runtime_compat.step5_dsa_reload import refresh_step5_dsa_caches

    monkeypatch.setattr(text, "QKV_INDEXER", include_indexer)
    attention = object.__new__(text.Step5Attention)
    torch.nn.Module.__init__(attention)
    attention.indexer = None
    if include_indexer:
        attention.indexer = object.__new__(text.Step4Indexer)
        attention.indexer.owner = attention
        attention.indexer.pre_projected = False
    attention.qkv_proj = _linear(8, 12)
    attention.g_proj = _linear(8, 4)
    fused = torch.arange(128, dtype=torch.bfloat16).reshape(8, 16)
    attention.qkv_proj.weight.data = fused[:, :12]
    attention.g_proj.weight.data = fused[:, 12:]
    attention.register_buffer("qkvg_weight", fused, persistent=False)
    attention.register_buffer("qkvg_wq", None, persistent=False)
    attention.register_buffer("qkvg_ws", None, persistent=False)
    attention.qkv_proj.quant_method = text.Step5FP8LinearMethod(post=attention._quantize_qkvg)
    if include_indexer:
        for name in "qkzw":
            dtype = torch.float32 if name == "w" else torch.bfloat16
            setattr(attention, "sparse_indexer_" + name, _linear(3, 8, dtype))
    layerwise.record_metadata_for_reloading(attention)
    layers = dict(attention.named_children())
    shapes = {name: m.weight.shape for name, m in layers.items()}
    with torch.inference_mode():
        for module in layers.values():
            if getattr(module, "quant_method", None):
                module.quant_method.process_weights_after_loading(module)
    captured = attention.qkvg_wq, attention.qkvg_ws
    for step, order in enumerate((list(layers), list(reversed(layers))), 1):
        weights = {}
        layerwise.initialize_layerwise_reload(attention)
        for i, name in enumerate(order):
            param = layers[name].weight
            data = torch.arange(shapes[name].numel(), dtype=param.dtype).view(shapes[name])
            data = data * step - i - .015625
            weights[name] = data.bfloat16().t() if "indexer" in name else data
            param.weight_loader(param, data)
        layerwise.finalize_layerwise_reload(attention, None)
        refresh_step5_dsa_caches(attention)
        _check(captured, (attention.qkvg_wq, attention.qkvg_ws),
               torch.cat([weights[name] for name in layers], 1))
        for name, module in layers.items():
            assert bool(module.weight.numel()) == (name == "sparse_indexer_w")
    if include_indexer:
        attention.sparse_indexer_w.weight.fill_(7.03125)
        weights["sparse_indexer_w"] = attention.sparse_indexer_w.weight.bfloat16().t()
        refresh_step5_dsa_caches(attention)
        _check(captured, (attention.qkvg_wq, attention.qkvg_ws),
               torch.cat([weights[name] for name in layers], 1))
