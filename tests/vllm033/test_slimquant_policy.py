# SPDX-License-Identifier: Apache-2.0
from dataclasses import asdict, make_dataclass
import json
from weakref import ref

import pytest
from hcu_vllm_das.quantization.slimquant_policy import weight_precision, fused_precision


def test_checkpoint_weight_precision_and_exclusion():
    w = {"m.self_attn.q_proj.weight":"x", "m.self_attn.q_proj.weight_scale":"x",
         "m.self_attn.g_proj.weight":"x", "m.block_sparse_moe.experts.2.w1.weight":"x",
         "m.block_sparse_moe.experts.2.w1.weight_scale":"x"}
    ignore = ["self_attn.g_proj"]
    assert weight_precision("m.self_attn.q_proj",w,ignore) == "w8a8"
    assert weight_precision("m.self_attn.g_proj",w,ignore) == "unquantized"
    assert weight_precision("m.block_sparse_moe.experts.2.w1",w,ignore) == "w4a8"
    with pytest.raises(ValueError, match="mixed precision"):
        fused_precision(["m.self_attn.q_proj", "m.self_attn.g_proj"],w,ignore)
    with pytest.raises(ValueError, match="explicitly excluded"):
        weight_precision("m.self_attn.q_proj",w,["self_attn.q_proj"])
    with pytest.raises(KeyError):
        weight_precision("m.self_attn.unknown",w,ignore)

@pytest.mark.parametrize("family,layout,accepted", [
    ("moe_c", "marlin", True), ("asm", "raw", True),
    ("triton", "raw", True), ("moe_c", "raw", False),
    ("foreign", "raw", False),
])
def test_packed_postload_binds_selected_provider_storage(monkeypatch, family, layout, accepted):
    import ast
    from pathlib import Path
    from types import SimpleNamespace as NS
    root = Path(__file__).resolve().parents[2]
    path = root / "adapter_extension/src/hcu_vllm_das/slimquant_packed_aiter.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "SlimQuantPackedAiterExperts")
    import sys
    definitions = [
        n for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_PACKED_LAYOUTS"
    ] + [
        n for n in cls.body if isinstance(n, ast.FunctionDef)
        and n.name in ("process_weights_after_loading", "_restore_prepared")
    ]
    calls = []
    class Tensor:
        device = "cuda:0"
        is_cuda = True
        def __init__(self, shape=(), dtype="u8"):
            self.shape, self.dtype = shape, dtype
        def view(self, dtype):
            return self
        def __mul__(self, other):
            return ("scaled", self, other)
    raw1, raw2, scale1, scale2 = (Tensor() for _ in range(4))
    layer = NS(w13_weight=raw1, w2_weight=raw2,
        w13_weight_scale=scale1, w2_weight_scale=scale2,
        _slimquant_geometry=(1, 8, 4), _slimquant_ready=False,
        _slimquant_loaded={"w13_weight": {(0, "w1"), (0, "w3")},
                          "w2_weight": {(0, "w2")}})
    layer.register_buffer = lambda name, value, persistent: setattr(layer, name, value)
    p1, p2 = Tensor((1, 8, 4)), Tensor((1, 8, 2))
    s1, s2 = Tensor((1, 8, 1), "f32"), Tensor((1, 8, 1), "f32")
    Decision = make_dataclass("Decision", ["family", "layout", "feasible"])
    Signature = make_dataclass("Signature", ["topk"])
    prepared = NS(decision=Decision(family, layout, frozenset({layout})),
                  layout=layout, arch="gfx938", cu_num=120, signature=Signature(8),
                  w1_scale=s1, w2_scale=s2)
    restored = []
    def resolve(w1, w2, obj, *args, **kwargs):
        assert w1 is p1 and w2 is p2 and obj.layout == layout
        assert obj._w1_ref() is w1 and obj._w2_ref() is w2
        assert obj.decision == prepared.decision and obj.signature == prepared.signature
        assert obj.w1_scale is s1 and obj.w2_scale is s2
        assert kwargs["topk"] == 8
        restored.append(obj)
    monkeypatch.setitem(sys.modules, "aiter.fused_moe_layout", NS(
        PreparedMoe=NS, PrepareSignature=Signature, resolve_runtime_weights=resolve))
    monkeypatch.setitem(sys.modules, "aiter.fused_moe_router", NS(LayoutDecision=Decision))
    def prepare(*args, **kwargs):
        calls.append(kwargs)
        return p1, p2, prepared
    fake_torch = NS(uint8="u8", int8="i8", cuda=NS(
        mem_get_info=lambda: (8 * 2**30, 16 * 2**30),
        memory_reserved=lambda: 0, memory_allocated=lambda: 0,
        empty_cache=lambda: None))
    fake_torch.float32 = "f32"
    fake_torch.tensor = lambda data, dtype, device: NS(
        device=NS(type=device), tolist=lambda: data)
    runtime = NS(replace_parameter=setattr, is_weights_pre_processed=lambda: False)
    namespace = dict(torch=fake_torch, lifecycle=NS(check_health=lambda: None),
                     runtime_utils=runtime, asdict=asdict, json=json, ref=ref,
                     _aiter_version=lambda: "test",
                     logger=NS(info=lambda *a: None, debug=lambda *a: None))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    process = namespace["process_weights_after_loading"]
    method = NS(_prepare_weights=prepare, _quant_type="w4a8",
                moe=NS(in_dtype="bf16", experts_per_token=8))
    if not accepted:
        with pytest.raises(RuntimeError, match="unsupported packed"):
            process(method, layer)
        assert not layer._slimquant_ready
        assert layer.w13_weight is raw1
        return
    process(method, layer)
    assert calls[0]["backend"] == "auto"
    assert layer.w13_weight is p1 and layer.w2_weight is p2
    assert method._prepared == (p1, p2, prepared)
    assert layer._slimquant_ready

    runtime.is_weights_pre_processed = lambda: True
    consumer = NS(moe=method.moe, _quant_type=method._quant_type)
    consumer._restore_prepared = lambda target: namespace["_restore_prepared"](consumer, target)
    mapped = NS(**vars(layer))
    process(consumer, mapped)
    assert len(calls) == 1 and len(restored) == 1
    assert consumer._prepared == (p1, p2, restored[0])
    assert mapped._slimquant_ready

    # A foreign family must not reach the vendor or leave the layer usable.
    meta = json.loads(bytes(mapped._slimquant_ipc_meta.tolist()))
    meta["decision"]["family"] = "foreign"
    mapped._slimquant_ipc_meta = fake_torch.tensor(
        list(json.dumps(meta).encode()), dtype="u8", device="cpu")
    with pytest.raises(RuntimeError, match="Incompatible packed"):
        process(consumer, mapped)
    assert not mapped._slimquant_ready and len(restored) == 1
