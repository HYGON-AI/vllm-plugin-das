from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.ops import gelu_quant, vision_padded_linear
from vllm_hcu.patch.worker.op_opt import patch_qwen3_vision_gelu_quant as patch


@pytest.mark.parametrize("shape", [(8, 4304), (8, 1, 4304)])
def test_padded_fake_retains_leading_dimensions(shape):
    x = torch.empty(shape, device="meta", dtype=torch.bfloat16)
    q, s = gelu_quant._gelu_quant_padded_fake(x)
    assert q.shape == (*shape[:-1], 4352) and s.shape == (*shape[:-1], 1)
    out = vision_padded_linear._fake(q, s, None, None)
    assert out.shape == (*shape[:-1], 1152) and out.dtype == torch.bfloat16


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("loader", ["weight_loader", "weight_loader_v2"])
def test_padding_cache_tracks_real_loader_reload_and_lifetime(inference, loader):
    from contextlib import nullcontext
    import gc
    import weakref
    from tests.fixtures.vision_weight_loader import real_row_loader

    layer = real_row_loader()
    fn = vision_padded_linear._padded_weight
    with torch.inference_mode() if inference else nullcontext():
        weight = torch.nn.Parameter(torch.ones(1152, 4304, dtype=torch.int8), requires_grad=False)
        layer.weight = weight
        weight_ref = weakref.ref(weight)

        def load_row_parallel_weight(loaded_weight, is_quantization):
            weight_ref().data.copy_(loaded_weight)

        weight.load_row_parallel_weight = load_row_parallel_weight
        load = getattr(layer, loader)
        weight.weight_loader = load
        load(weight, torch.ones_like(weight))
        version = vision_padded_linear._version(weight)
        first = fn(weight, weight.data_ptr(), version)
        pointer = first.data_ptr()
        assert fn(weight, weight.data_ptr(), version) is first
        load(weight, torch.full_like(weight, 2))
        assert vision_padded_linear._version(weight) == version  # real .data.copy_ bypasses it
        second = fn(weight, weight.data_ptr(), version)
        assert second is first and second.data_ptr() == pointer
        assert second[:, :4304].eq(2).all() and second[:, 4304:].eq(0).all()
        # A captured consumer keeps this exact allocation, not an invalidated old copy.
        if not inference:
            weight.add_(1)
        third = fn(weight, weight.data_ptr(), vision_padded_linear._version(weight))
        assert third is first and third[:, :4304].eq(2 if inference else 3).all()
        # A proxy revokes future admission but cannot revoke a graph's pointer.
        weight.weight_loader = lambda param, value, delegate=load: delegate(param, value)
        weight.weight_loader(weight, torch.full_like(weight, 4))
        assert not vision_padded_linear.loader_tracked(weight)
        assert first.data_ptr() == pointer
        assert first[:, :4304].eq(4).all() and first[:, 4304:].eq(0).all()
        # No global cache owns either the Parameter or its padded allocation.
        refs = weight_ref, weakref.ref(first)
        del layer, load, weight, first, second, third
        gc.collect()
        assert all(ref() is None for ref in refs)


def test_untracked_functional_weight_never_reuses_stale_padding():
    fn = vision_padded_linear._padded_weight
    w = torch.ones(2, 7, dtype=torch.int8)
    first = fn(w, w.data_ptr(), w._version)
    w.data.copy_(torch.full_like(w, 2))
    second = fn(w, w.data_ptr(), w._version)
    assert second is not first and second[:, :7].eq(2).all()


@pytest.mark.parametrize(
    "unsupported",
    [
        None,
        "return_bias",
        "skip_bias",
        "dtype",
        "method",
        "weight_shape",
        "weight_dtype",
        "weight_stride",
        "scale_shape",
        "scale_dtype",
        "bias_dtype",
        "zp",
        "azp",
        "hooks",
        "untracked_loader",
        "sleep",
    ],
)
def test_fc2_guard_rejects_non_equivalent_routes(unsupported):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        weight = torch.empty(1152, 4304, device="cuda", dtype=torch.int8)
        if unsupported == "weight_shape":
            weight = torch.empty(1024, 4304, device="cuda", dtype=torch.int8)
        if unsupported == "weight_dtype":
            weight = weight.to(torch.float32)
        if unsupported == "weight_stride":
            weight = torch.empty_strided(
                (1152, 4304), (8608, 2), device="cuda", dtype=torch.int8
            )
        scale = torch.empty(
            1 if unsupported == "scale_shape" else 1152,
            device="cuda",
            dtype=torch.bfloat16 if unsupported == "scale_dtype" else torch.float32,
        )
        bias = torch.empty(
            1152,
            device="cuda",
            dtype=torch.float32 if unsupported == "bias_dtype" else torch.bfloat16,
        )
        method = type(
            "SlimQuantW4A8Int8LinearMethod",
            (),
            {
                "__module__": "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8"
            },
        )()
        import weakref
        class Owner:
            def load(self, *args):pass
        owner = Owner()
        weight.weight_loader = owner.load
        weight._vllm_hcu_vision_pad_loader_tracked = unsupported != "untracked_loader"
        weight._vllm_hcu_vision_pad_loader_owner = weakref.ref(owner)
        weight._vllm_hcu_vision_pad_loader_func = Owner.load
        fc2 = SimpleNamespace(
            weight=weight,
            weight_scale=scale,
            bias=bias,
            return_bias=unsupported == "return_bias",
            skip_bias_add=unsupported == "skip_bias",
            params_dtype=torch.float32 if unsupported == "dtype" else torch.bfloat16,
            quant_method=object() if unsupported == "method" else method,
            input_zero_point=1 if unsupported == "zp" else None,
            azp_adj=1 if unsupported == "azp" else None,
            _forward_hooks={1: 1} if unsupported == "hooks" else {},
            _forward_pre_hooks={},
        )
        fc2._hcu_vision_sleep_mode = unsupported == "sleep"
        if unsupported == "sleep":
            assert patch._supports_padded_fc2(
                SimpleNamespace(linear_fc2=fc2), require_loader_tracking=False
            )
            assert not hasattr(weight, "_vllm_hcu_vision_padded_cache")
        assert patch._supports_padded_fc2(SimpleNamespace(linear_fc2=fc2)) is (
            unsupported is None
        )


@pytest.mark.parametrize(
    "audit,output,reference,mismatch",
    [
        (False, 42.0, 99.0, False),
        (True, 42.0, 99.0, True),
        (True, 0.0, -0.0, True),
        (True, float("nan"), float("nan"), False),
    ],
)
def test_mlp_passes_padded_operands_and_audits_bits(
    monkeypatch, audit, output, reference, mismatch
):
    x = torch.tensor(1)
    projected = x + 1
    q, s = torch.tensor(3), torch.tensor(4)
    actual = torch.tensor([output], dtype=torch.bfloat16)
    expected = torch.tensor([reference], dtype=torch.bfloat16)
    calls = []
    fc2 = SimpleNamespace(
        weight=torch.tensor(5),
        weight_scale=torch.tensor(6),
        bias=torch.tensor(7),
        _forward_with_hcu_quanted=lambda *_: expected,
    )

    class MLP:
        linear_fc2 = fc2
        act_fn = torch.nn.GELU()

        def forward(self, x):
            return x

        def linear_fc1(self, x):
            return projected

    target = ModuleType(patch.TARGET_MODULE)
    target.Qwen3_VisionMLP = MLP
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_PADDING", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_GELU_QUANT", "0")
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_PADDING_AUDIT", str(int(audit)))
    monkeypatch.setattr(patch, "_supports_fusion", lambda *_: True)
    monkeypatch.setattr(patch, "_supports_padded_fc2", lambda *_: True)
    monkeypatch.setattr(gelu_quant, "gelu_quant_int8_padded", lambda *_: (q, s))
    monkeypatch.setattr(gelu_quant, "gelu_quant_int8", lambda *_: (q, s))

    def native(q_in, s_in, w, ws, b):
        assert (
            q_in is q
            and s_in is s
            and w is fc2.weight
            and ws is fc2.weight_scale
            and b is fc2.bias
        )
        calls.append("padded")
        return actual

    monkeypatch.setattr(vision_padded_linear, "vision_padded_linear", native)
    patch.apply_to_module(target)
    if mismatch:
        with pytest.raises(RuntimeError, match="changed"):
            MLP().forward(x)
    else:
        assert MLP().forward(x) is actual
    assert calls == ["padded"]


def test_bias_guard_respects_quantization_master(monkeypatch):
    from vllm_hcu.platforms import envs as henvs

    monkeypatch.setattr(henvs, "custom_quantization_gemm_enabled", lambda: False)
    assert not patch._supports_bias_projection(None, None)


@pytest.mark.parametrize('final_loader', ['preserved', 'missing', 'foreign'])
def test_final_parameter_postprocess_requalifies_actual_entrypoint(monkeypatch, final_loader):
    import ast
    from pathlib import Path
    import sys
    from tests.fixtures.vision_weight_loader import real_row_loader
    owner = real_row_loader()
    previous = torch.nn.Parameter(torch.ones(1152,4304,dtype=torch.int8), requires_grad=False)
    previous.weight_loader = owner.weight_loader
    owner.weight = previous
    previous.weight_loader(previous, torch.ones_like(previous))
    def process(layer):
        final = torch.nn.Parameter(layer.weight.data, requires_grad=False)
        if final_loader == 'preserved':final.weight_loader = previous.weight_loader
        if final_loader == 'foreign':final.weight_loader = lambda p,v:p.data.copy_(v)
        layer.weight = final
    owner.scheme = SimpleNamespace(process_weights_after_loading=process)
    source = Path(__file__).resolve().parents[2]/'vllm_hcu/model_executor/layers/quantization/slimquant_w4a8.py'
    tree=ast.parse(source.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SlimQuantW4A8Int8LinearMethod')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='process_weights_after_loading')
    module=ModuleType('vllm_hcu.model_executor.layers.linear')
    module.RowParallelLinear=type(owner)
    module._refresh_vision_padding_after_load=owner.weight_loader.__func__.__globals__['_refresh_vision_padding_after_load']
    # This fixture deliberately lacks a real Triton scheme: no default upgrade.
    module._vision_default_loader_source=lambda *_:None
    module._bind_vision_default_loader_after_process=lambda *_:None
    monkeypatch.setitem(sys.modules,module.__name__,module)
    ns={'torch':torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(source),'exec'),ns)
    ns['process_weights_after_loading'](None,owner)
    assert vision_padded_linear.loader_tracked(owner.weight) is (final_loader=='preserved')
    first=vision_padded_linear._padded_weight(owner.weight,owner.weight.data_ptr(),vision_padded_linear._version(owner.weight))
    if final_loader=='preserved':owner.weight.weight_loader(owner.weight,torch.full_like(owner.weight,2))
    else:owner.weight.data.copy_(torch.full_like(owner.weight,2))
    second=vision_padded_linear._padded_weight(owner.weight,owner.weight.data_ptr(),vision_padded_linear._version(owner.weight))
    assert second[:,:4304].eq(2).all()
    assert (second is first) is (final_loader=='preserved')


def test_loader_binding_changed_after_cache_declines_persistent_reuse():
    from tests.fixtures.vision_weight_loader import real_row_loader
    owner=real_row_loader();w=torch.nn.Parameter(torch.ones(1152,4304,dtype=torch.int8),requires_grad=False)
    w.weight_loader=owner.weight_loader;w.weight_loader(w,w.clone())
    first=vision_padded_linear._padded_weight(w,w.data_ptr(),vision_padded_linear._version(w))
    w.weight_loader=lambda p,v:p.data.copy_(v)
    assert not vision_padded_linear.loader_tracked(w)
    w.weight_loader(w,torch.full_like(w,2))
    second=vision_padded_linear._padded_weight(w,w.data_ptr(),vision_padded_linear._version(w))
    assert second is not first and second[:,:4304].eq(2).all()
