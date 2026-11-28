"""Exercise the graph and geometry safeguards for packaged LightOp."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_module():
    path = (Path(__file__).parents[2] / 'adapter_extension/src/hcu_vllm_das'
            / 'models/hy_v4_flash/long_prefill_mqa_lightop.py')
    spec = importlib.util.spec_from_file_location('hyv4_long_prefill_mqa_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('mode,width,columns,rows,pitch,expected', [
    ('NONE', 16448, 258, 8256, 1385472, True),
    ('NONE', 4096, 64, 2048, 1385472, True),
    ('FULL', 16384, 256, 8256, 1385472, False),
    ('PIECEWISE', 16384, 256, 8256, 1385472, False),
    ('NONE', 16384, 255, 8256, 1385472, False),
    ('NONE', 16384, 256, 24, 1385472, False),
    ('NONE', 16384, 256, 8256, 8448, False),
])
def test_prefill_dispatch_requires_exact_graph_and_page_layout(mode, width, columns, rows, pitch, expected):
    module = load_module()
    device = SimpleNamespace(type='cuda')
    cache = SimpleNamespace(device=device, dtype=module.torch.uint8, ndim=3,
                            shape=(1024,64,132), stride=lambda: (pitch,132,1),
                            storage_offset=lambda: 4096)
    table = SimpleNamespace(device=device, dtype=module.torch.int32, ndim=2, shape=(4,columns))
    value = module.use_lightop_scorer(object(), getattr(module.CUDAGraphMode, mode),
                                     cache, table, rows, width)
    assert value is expected
