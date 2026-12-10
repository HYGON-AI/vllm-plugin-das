# SPDX-License-Identifier: Apache-2.0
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
def test_packed_postload_binds_selected_provider_storage(family, layout, accepted):
    import ast
    from pathlib import Path
    from types import SimpleNamespace as NS
    root = Path(__file__).resolve().parents[2]
    path = root / "adapter_extension/src/hcu_vllm_das/slimquant_packed_aiter.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "SlimQuantPackedAiterExperts")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
              and n.name == "process_weights_after_loading")
    calls = []
    class Tensor:
        def view(self, dtype):
            return self
        def __mul__(self, other):
            return ("scaled", self, other)
    raw1, raw2, scale1, scale2 = (Tensor() for _ in range(4))
    layer = NS(w13_weight=raw1, w2_weight=raw2,
        w13_weight_scale=scale1, w2_weight_scale=scale2,
        _slimquant_geometry=(1, 2, 3), _slimquant_ready=False,
        _slimquant_loaded={"w13_weight": {(0, "w1"), (0, "w3")},
                          "w2_weight": {(0, "w2")}})
    p1, p2 = object(), object()
    prepared = NS(decision=NS(family=family), layout=layout)
    def prepare(*args, **kwargs):
        calls.append(kwargs)
        return p1, p2, prepared
    fake_torch = NS(uint8="u8", int8="i8", cuda=NS(
        mem_get_info=lambda: (8 * 2**30, 16 * 2**30),
        memory_reserved=lambda: 0, memory_allocated=lambda: 0,
        empty_cache=lambda: None))
    namespace = {"torch": fake_torch, "lifecycle": NS(check_health=lambda: None),
        "runtime_utils": NS(replace_parameter=setattr), "logger": NS(info=lambda *a: None)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    method = NS(_prepare_weights=prepare, _quant_type="w4a8",
                moe=NS(in_dtype="bf16", experts_per_token=8))
    if not accepted:
        with pytest.raises(RuntimeError, match="unsupported packed"):
            namespace[fn.name](method, layer)
        assert not layer._slimquant_ready
        assert layer.w13_weight is raw1
        return
    namespace[fn.name](method, layer)
    assert calls[0]["backend"] == "auto"
    assert layer.w13_weight is p1 and layer.w2_weight is p2
    assert method._prepared == (p1, p2, prepared)
    assert layer._slimquant_ready
