"""Real loader and kernel-format reloads keep captured padded allocations live."""
from contextlib import nullcontext

import pytest
import torch

from tests.fixtures.vision_weight_loader import real_kernel_reload, real_row_loader
from vllm_hcu.ops import vision_padded_linear as pad


@pytest.mark.parametrize('loader', ['weight_loader', 'weight_loader_v2'])
def test_inference_cache_refreshes_from_loader_outside_inference(loader):
    layer = real_row_loader()
    w = torch.nn.Parameter(torch.ones(1152, 4304, dtype=torch.int8), requires_grad=False)
    layer.weight = w
    w.load_row_parallel_weight = lambda loaded_weight, is_quantization: w.data.copy_(loaded_weight)
    w.weight_loader = getattr(layer, loader)
    w.weight_loader(w, w.clone())
    with torch.inference_mode():
        cached = pad._padded_weight(w, w.data_ptr(), pad._version(w))
        cached[:, 4304:].fill_(17)
    pointer, version = cached.data_ptr(), pad._version(w)
    assert cached.is_inference() and not torch.is_inference_mode_enabled()
    w.weight_loader(w, torch.full_like(w, 2))
    assert cached.data_ptr() == pointer and pad._version(w) == version
    assert cached[:, :4304].eq(2).all() and cached[:, 4304:].eq(0).all()


@pytest.mark.parametrize('inference_parameter', [False, True])
def test_real_kernel_format_reload_refreshes_captured_allocation(monkeypatch, inference_parameter):
    layer = real_row_loader()
    with torch.inference_mode() if inference_parameter else nullcontext():
        w = torch.nn.Parameter(torch.ones(1152, 4304, dtype=torch.int8), requires_grad=False)
        layer.weight = w
        w.weight_loader = layer.weight_loader
        w.weight_loader(w, w.clone())
    model = torch.nn.Sequential(layer)
    reload = real_kernel_reload(monkeypatch, model)
    with torch.inference_mode():
        cached = pad._padded_weight(w, w.data_ptr(), pad._version(w))
        cached[:, 4304:].fill_(19)
    pointer, canonical_pointer, version = cached.data_ptr(), w.data_ptr(), pad._version(w)
    # A captured consumer holds this object; do not call _padded_weight before
    # checking the original allocation after the direct-copy lifecycle.
    with torch.inference_mode() if inference_parameter else nullcontext():
        reload([('0.weight', torch.full_like(w, 3))])
    assert w.data_ptr() == canonical_pointer and cached.data_ptr() == pointer
    assert cached[:, :4304].eq(3).all() and cached[:, 4304:].eq(0).all()
    assert layer.weight._vllm_hcu_vision_padded_cache['padded'] is cached
    if inference_parameter:
        assert version is pad._version(w) is None


def test_model_refresh_does_not_allocate_padding_for_other_parameters():
    pad.refresh_vision_padded_weight_caches(None)  # No attached draft model.
    model = torch.nn.Linear(4, 4)
    pad.refresh_vision_padded_weight_caches(model)
    assert all(not hasattr(p, '_vllm_hcu_vision_padded_cache') for p in model.parameters())


def test_inference_cache_with_tracked_default_loader_outside_inference(monkeypatch):
    from tests.fixtures.vision_triton_process import actual_triton_owner
    owner, _, _ = actual_triton_owner(monkeypatch)
    owner.quant_method.process_weights_after_loading(owner)
    w = owner.weight
    with torch.inference_mode():
        cached = pad._padded_weight(w, w.data_ptr(), pad._version(w))
        cached[:, 4304:].fill_(13)
    pointer = cached.data_ptr()
    w.weight_loader(w, torch.full_like(w, 4))
    assert cached.data_ptr() == pointer
    assert cached[:, :4304].eq(4).all() and cached[:, 4304:].eq(0).all()
