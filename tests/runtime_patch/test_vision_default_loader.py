# SPDX-License-Identifier: Apache-2.0
"""Actual installed Core process/default-loader CPU contracts; no native math."""
import gc
import weakref
from types import MethodType

import pytest
import torch

from tests.fixtures.vision_triton_process import actual_triton_owner
from vllm_hcu.ops import vision_padded_linear as pad


@pytest.mark.parametrize('inference',[False,True])
def test_actual_triton_final_missing_loader_tracks_default_reload(monkeypatch,inference):
    from contextlib import nullcontext
    owner,linear,default=actual_triton_owner(monkeypatch)
    previous=owner.weight
    assert hasattr(previous,'weight_loader')
    eligible=linear._vision_default_loader_source(owner,owner.quant_method)
    assert eligible is default
    with torch.inference_mode() if inference else nullcontext():
        owner.quant_method.process_weights_after_loading(owner)
        w=owner.weight
        assert type(w) is torch.nn.Parameter and w is not previous
        assert type(w.weight_loader) is pad._TrackedDefaultWeightLoader
        assert w.weight_loader.original is default and pad.loader_tracked(w)
        assert w.weight_loader.attribute_was_missing is True
        assert not hasattr(w,'_vllm_hcu_vision_padded_cache')  # No eager allocation.
        a=pad._padded_weight(w,w.data_ptr(),pad._version(w));ptr=a.data_ptr()
        version=pad._version(w);weight_ptr=w.data_ptr()
        # Feature toggling after qualification must not disable cache upkeep.
        monkeypatch.setenv('VLLM_HCU_VISION_GELU_QUANT','0')
        w.weight_loader(w,torch.full_like(w,2))
        assert w.data_ptr()==weight_ptr and pad._version(w)==version
        assert w._vllm_hcu_vision_padded_cache['padded'] is a and a.data_ptr()==ptr
        assert a[:,:4304].eq(2).all() and a[:,4304:].eq(0).all()
        # An explicit call to the actual Row loader must also recognize the
        # final callable, which intentionally is not a Python bound method.
        owner.weight_loader(w,torch.full_like(w,3))
        assert pad.loader_tracked(w) and a.data_ptr()==ptr
        assert a[:,:4304].eq(3).all() and a[:,4304:].eq(0).all()
        load = w.weight_loader
        with monkeypatch.context() as proxy:
            proxy.setattr(w, "weight_loader", lambda param, value: load(param, value))
            assert not pad.loader_tracked(w)
            w.weight_loader(w, torch.full_like(w, 4))
        assert pad.loader_tracked(w)
        assert pad._padded_weight(w, w.data_ptr(), pad._version(w)) is a
        assert a.data_ptr() == ptr and a[:, :4304].eq(4).all() and a[:, 4304:].eq(0).all()
        old=a.clone()
        with pytest.raises(AssertionError):w.weight_loader(w,torch.ones(1,dtype=torch.int8))
        assert torch.equal(a,old)
        # The parameter-local callable does not keep the module alive.
        ref=weakref.ref(owner)
        del owner,previous
        gc.collect()
        assert ref() is None and not pad.loader_tracked(w)


@pytest.mark.parametrize("target, name, scope", [
    ("quant_method", "apply", "instance"),
    ("quant_method", "apply", "class"),
    ("scheme", "apply_weights", "instance"),
    ("scheme", "apply_weights", "class"),
    (None, "_forward_with_hcu_quanted", "instance"),
    (None, "_forward_with_hcu_quanted", "class"),
    (None, "_forward_with_hcu_quanted", "code"),
])
def test_fc2_guard_preserves_wrapped_slimquant(monkeypatch, target, name, scope):
    from functools import wraps
    from types import SimpleNamespace
    from unittest.mock import patch
    from vllm_hcu.model_executor.layers.quantization import int8_runtime
    from vllm_hcu.patch.worker.op_opt._common import has_vision_quant_override
    from vllm_hcu.patch.worker.op_opt.patch_qwen3_vision_gelu_quant import _supports_padded_fc2

    monkeypatch.setattr(int8_runtime, "apply_int8_linear", lambda input, **kwargs: input)
    owner, _, _ = actual_triton_owner(monkeypatch)
    owner.quant_method.process_weights_after_loading(owner)
    owner.return_bias = owner.skip_bias_add = False
    owner.input_is_parallel, owner.reduce_results, owner.bias = True, False, None
    owner.params_dtype = torch.bfloat16
    mlp = SimpleNamespace(linear_fc2=owner)
    with patch.object(torch.Tensor, "is_cuda", property(lambda _: True)):
        assert _supports_padded_fc2(mlp)
    instance = getattr(owner, target) if target else owner
    obj = instance if scope == "instance" else type(instance)
    original = getattr(obj, name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        return original(*args, **kwargs) + 7

    def modified(self, x, pair):
        return x + 7

    # A cached graph must notice wrappers installed after its first call.
    torch.compiler.reset()

    @torch.compile(fullgraph=True, backend="eager")
    def route(x):
        if has_vision_quant_override(owner):
            return owner(x)
        return x.clone()

    x = torch.tensor(0)
    assert route(x).item() == 0
    with monkeypatch.context() as changes:
        if scope == "code":
            changes.setattr(original, "__code__", modified.__code__)
        else:
            changes.setattr(obj, name, wrapped)
        with patch.object(torch.Tensor, "is_cuda", property(lambda _: True)):
            assert not _supports_padded_fc2(mlp)
            assert not _supports_padded_fc2(mlp, require_loader_tracking=False)
        assert route(x).item() == 7
    assert route(x).item() == 0


def test_actual_core_process_without_upgrade_loses_loader(monkeypatch):
    owner,linear,default=actual_triton_owner(monkeypatch)
    previous=owner.weight
    owner.scheme.process_weights_after_loading(owner)
    assert type(owner.weight) is torch.nn.Parameter and owner.weight is not previous
    assert not hasattr(owner.weight,'weight_loader')
    assert not pad.loader_tracked(owner.weight)
    assert getattr(owner.weight,'weight_loader',default) is default


@pytest.mark.parametrize("split", [False, True])
def test_sleep_keeps_core_default_loader(monkeypatch, split):
    owner, _, default = actual_triton_owner(monkeypatch)
    owner._hcu_vision_sleep_mode = True
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_PADDING", "0" if split else "1")
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_SPLIT_PADDING", "1" if split else "0")
    owner.quant_method.process_weights_after_loading(owner)
    weight = owner.weight
    load = getattr(weight, "weight_loader", default)
    assert load is default
    load(weight, torch.full_like(weight, 2))
    assert weight.eq(2).all()
    assert not pad.loader_tracked(weight)
    assert not hasattr(weight, "_vllm_hcu_vision_pad_lock")
    assert not hasattr(weight, "_vllm_hcu_vision_padded_cache")


@pytest.mark.parametrize('route',['none','foreign','preforeign','tp2','masteroff','paddingoff','geluoff','wrongshape','foreignkernel','foreignprocess','foreignschemeprocess'])
def test_unknown_process_and_loader_routes_never_upgrade(monkeypatch,route):
    from vllm_hcu.platforms import envs as henvs
    owner,linear,default=actual_triton_owner(monkeypatch)
    if route=='preforeign':owner.weight.weight_loader=lambda p,x:p.data.copy_(x)
    if route=='tp2':owner.tp_size=2
    if route=='masteroff':monkeypatch.setattr(henvs,'custom_quantization_gemm_enabled',lambda:False)
    if route=='paddingoff':monkeypatch.setenv('VLLM_HCU_VISION_FC2_SPLIT_PADDING','0')
    if route=='geluoff':monkeypatch.setenv('VLLM_HCU_VISION_GELU_QUANT','0')
    if route=='wrongshape':owner.weight=torch.nn.Parameter(torch.ones(16,16,dtype=torch.int8),requires_grad=False)
    if route=='foreignkernel':owner.scheme.kernel=object()
    if route=='foreignprocess':owner.scheme.kernel.process_weights_after_loading=MethodType(lambda self,layer:None,owner.scheme.kernel)
    if route=='foreignschemeprocess':owner.scheme.process_weights_after_loading=MethodType(lambda self,layer:None,owner.scheme)
    original=linear._vision_default_loader_source(owner,owner.quant_method)
    if route in ['none','foreign']:
        assert original is default
        owner.scheme.process_weights_after_loading(owner)
        owner.weight.weight_loader=None if route=='none' else (lambda p,x:p.data.copy_(x))
        linear._bind_vision_default_loader_after_process(owner,original)
        assert not pad.loader_tracked(owner.weight)
    else:
        assert original is None


def test_exact_default_attribute_can_be_tracked_and_binding_change_declines(monkeypatch):
    owner,linear,default=actual_triton_owner(monkeypatch)
    original=linear._vision_default_loader_source(owner,owner.quant_method)
    owner.scheme.process_weights_after_loading(owner)
    owner.weight.weight_loader=default
    linear._bind_vision_default_loader_after_process(owner,original)
    assert pad.loader_tracked(owner.weight)
    w=owner.weight
    first=pad._padded_weight(w,w.data_ptr(),pad._version(w))
    w.weight_loader=lambda p,x:p.data.copy_(x)
    assert not pad.loader_tracked(w)
    w.weight_loader(w,torch.full_like(w,3))
    second=pad._padded_weight(w,w.data_ptr(),pad._version(w))
    assert second is not first and second[:,:4304].eq(3).all()


def test_consumer_true_flag_semantics(monkeypatch):
    owner,linear,default=actual_triton_owner(monkeypatch)
    monkeypatch.setenv('VLLM_HCU_VISION_GELU_QUANT','true')
    monkeypatch.setenv('VLLM_HCU_VISION_FC2_PADDING','true')
    monkeypatch.setenv('VLLM_HCU_VISION_FC2_SPLIT_PADDING','0')
    assert linear._vision_default_loader_source(owner,owner.quant_method) is default
    monkeypatch.setenv('VLLM_HCU_VISION_FC2_PADDING','0')
    monkeypatch.setenv('VLLM_HCU_VISION_FC2_SPLIT_PADDING','true')
    assert linear._vision_default_loader_source(owner,owner.quant_method) is None
