"""Keep real FP8 heads through the qualified HiSparse Graph binding."""

import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.mark.parametrize("resident", [True, False])
@pytest.mark.parametrize("grouped,h8", [(True, False), (False, True), (False, False)])
def test_resident_graph_preserves_qualified_fp8_head_dispatch(monkeypatch, resident, grouped, h8):
    path = (Path(__file__).parents[2] / "adapter_extension/src/hcu_vllm_das"
            / "models/hy_v4_flash/sparse_backend.py")
    cls = next(node for node in ast.parse(path.read_text()).body
               if getattr(node, "name", None) == "FlashSparseImpl")
    hook = next(node for node in cls.body if getattr(node, "name", None) == "_install_hisparse_hook")

    layer_cache = object()

    class HiSparseGroup:
        def cache(self, index):
            assert index == 0
            return layer_cache

    package = '_test_flash_resident_heads'
    runner = ModuleType(package + '.fullgraph_runner')
    runner._uses_hisparse_graph = lambda _: resident
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    module = ModuleType('vllm.v1.attention.backends.mla.index_group')
    module.HiSparseMLAIndexGroup = HiSparseGroup
    monkeypatch.setitem(sys.modules, module.__name__, module)
    calls = []
    namespace = {'__package__': package, 'get_current_vllm_config': lambda: object(),
                 'install_hisparse_prewrite_hook': lambda owner, cache: calls.append((owner, cache))}
    exec(compile(ast.Module(body=[hook], type_ignores=[]), str(path), 'exec'), namespace)
    device = object()
    owner = SimpleNamespace(
        _hcu_ops=object(), index_group=HiSparseGroup(), index_group_index=0,
        _hcu_fp8_grouped_batch=grouped, _hcu_h8_decode=h8, _hcu_small_head_device=device,
        _hcu_query_concat_device=device, _hcu_fp8_ds_mla_writer=True,
        kv_cache_dtype='fp8_ds_mla', _hcu_use_resident_hisparse=False,
    )
    namespace[hook.name](owner)
    assert owner._hcu_use_resident_hisparse == resident
    assert owner._hcu_small_head_device is (device if resident and (grouped or h8) else None)
    assert calls == ([] if resident else [(owner, layer_cache)])
