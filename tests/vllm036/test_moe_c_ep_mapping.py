"""028 MOE_C sorting-mode admission regression; CPU only."""
from types import SimpleNamespace
import importlib.util
from pathlib import Path
import sys

def test_sorting_mode_mapping_contract():
    path = Path(__file__).resolve().parents[2] / "adapter_extension/src/hcu_vllm_das/moe/fused_moe_aiter.py"
    spec = importlib.util.spec_from_file_location("moe_c_mapping_contract", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    check = module._moe_c_supports_expert_map
    for values, expected in [({"MODE":10308101},False), ({"MODE":11308101},True),
        ({"MODE":"bad"},False), ({},False), (None,False),
        ({"SORTING_METHOD":"moe_align"},True), ({"SORTING_METHOD":"ck"},False)]:
        assert check(SimpleNamespace(config=values)) is expected
