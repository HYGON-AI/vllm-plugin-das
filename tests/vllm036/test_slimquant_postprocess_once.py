"""Framework-free execution of the production postprocessor's control flow."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


def test_duplicate_postprocess_rejects_before_shuffle_or_state_reset():
    path = Path(__file__).resolve().parents[2] / "adapter_extension/src/hcu_vllm_das/slimquant_packed_aiter.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              and n.name == "process_weights_after_loading")
    calls = []

    def prepare(moe, layer):
        calls.append("shuffle")
        return NS(weights=(layer.w13_weight[::-1], layer.w2_weight[::-1]))

    namespace = dict(lifecycle=NS(check_health=lambda: None),
        prepare_legacy_moec=prepare,
        runtime_utils=NS(replace_parameter=setattr, is_weights_pre_processed=lambda: False),
        torch=NS(cuda=NS(empty_cache=lambda: None)),
        logger=NS(info=lambda *args: None))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    process = namespace[fn.name]
    layer = NS(_slimquant_ready=False, _slimquant_geometry=(1, 8, 4),
        _slimquant_loaded={name: {(0, "w2")} if name.startswith("w2_")
            else {(0, "w1"), (0, "w3")} for name in
            ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")},
        w13_weight=bytes(range(16)), w2_weight=bytes(range(8)))
    owner = NS(moe=object())
    process(owner, layer)
    weights = (layer.w13_weight, layer.w2_weight)
    ledger = {key: value.copy() for key, value in layer._slimquant_loaded.items()}
    prepared = owner._legacy_moec
    with pytest.raises(ValueError, match="already processed"):
        process(owner, layer)
    assert calls == ["shuffle"]
    assert layer._slimquant_ready is True
    assert layer._slimquant_loaded == ledger
    assert (layer.w13_weight, layer.w2_weight) == weights
    assert layer.w13_weight is weights[0] and layer.w2_weight is weights[1]
    assert owner._legacy_moec is prepared
