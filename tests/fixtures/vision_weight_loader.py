# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Execute the exact RowParallel loading bodies without unrelated native imports."""
import ast
import weakref
from pathlib import Path
from types import MethodType, SimpleNamespace
import torch


def real_row_loader():
    source = Path(__file__).resolve().parents[2] / 'vllm_hcu/model_executor/layers/linear.py'
    tree = ast.parse(source.read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_refresh_vision_padding_after_load')
    row = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RowParallelLinear')
    methods = [n for n in row.body if isinstance(n, ast.FunctionDef) and n.name in ('weight_loader', 'weight_loader_v2')]
    assert len(methods) == 2
    nodes = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), helper, *methods]
    ns = dict(torch=torch, weakref=weakref, henvs=SimpleNamespace(VLLM_USE_NN=False),
              UninitializedParameter=torch.nn.parameter.UninitializedParameter)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(source), 'exec'), ns)
    cls = type("RowParallelLinear", (torch.nn.Module,), {name: ns[name] for name in ("weight_loader", "weight_loader_v2")})
    ns["RowParallelLinear"] = cls
    owner = cls();owner.tp_size, owner.tp_rank, owner.is_quantization = 1, 0, True
    return owner


def real_kernel_reload(monkeypatch, model):
    """Execute the full V1 reload body; unrelated cache families are stand-ins.

    The canonical param.copy_ loop and vision lifecycle refresh stay real. This
    avoids importing legacy runner/native providers for a loader-only contract.
    """
    import sys
    import time
    from types import ModuleType
    root = Path(__file__).resolve().parents[2]
    source = root / 'vllm_hcu/v1/hcu_model_runner.py'
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GPUModelRunner')
    body = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'reload_weights')
    scope = dict(torch=torch, time=time,
        logger=SimpleNamespace(warning=lambda *a:None, warning_once=lambda *a:None,
                               info_once=lambda *a:None))
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, body], type_ignores=[])),
                 str(source), 'exec'), scope)
    families = {
        'vllm_hcu.model_executor.layers.quantization.grouped_w4a16_moe_runtime': {
            'snapshot_grouped_w4a16_scale_owners': lambda model: (),
            'refresh_grouped_w4a16_scale_caches': lambda *args: None},
        'vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_rocm_wo_a_layout': {
            'refresh_wo_a_bf16_caches': lambda model: None},
        'vllm_hcu.model_executor.layers.quantization.compressed_tensors_w4a8_runtime': {
            'refresh_hcu_w4a8_scale_caches': lambda model: None},
    }
    for name, values in families.items():
        module = ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
    runner = SimpleNamespace(get_model=lambda:model, model_config=SimpleNamespace(quantization='int8'))
    return lambda weights: scope['reload_weights'](runner, weights_iterator=iter(weights),
                                                  is_checkpoint_format=False)
