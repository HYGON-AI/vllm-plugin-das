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
