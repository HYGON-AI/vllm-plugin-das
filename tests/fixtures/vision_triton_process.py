# SPDX-License-Identifier: Apache-2.0
"""Exact Core/HCU process bodies isolated from unrelated native registrations.

The CPU fixture executes installed Core source, but its AST module/class
containers are not a full HCU platform import. The device test uses real imports.
"""
import ast
import importlib.util
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import torch


def _function(path, name, cls=None):
    tree=ast.parse(path.read_text())
    body=tree.body if cls is None else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls).body
    return next(n for n in body if isinstance(n,ast.FunctionDef) and n.name==name)


def _execute(nodes, path, namespace):
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future,*nodes],type_ignores=[])),str(path),'exec'),namespace)


def actual_triton_owner(monkeypatch):
    from tests.fixtures.vision_weight_loader import real_row_loader
    from vllm_hcu.platforms import envs as henvs
    from vllm_hcu.patch.worker.op_opt import patch_compressed_tensors_w8a8_int8 as patch
    from vllm.model_executor import parameter as parameters

    monkeypatch.setattr(parameters,'get_tensor_model_parallel_rank',lambda:0)
    monkeypatch.setattr(parameters,'get_tensor_model_parallel_world_size',lambda:1)
    monkeypatch.setattr(henvs,'custom_quantization_gemm_enabled',lambda:True)
    monkeypatch.setenv('VLLM_HCU_VISION_GELU_QUANT','1')
    monkeypatch.setenv('VLLM_HCU_VISION_FC2_PADDING','0')
    monkeypatch.setenv('VLLM_HCU_VISION_FC2_SPLIT_PADDING','1')
    root=Path(importlib.util.find_spec('vllm').origin).parent
    local=Path(__file__).resolve().parents[2]
    util=root/'model_executor/layers/quantization/utils/layer_utils.py'
    ns={'torch':torch,'__name__':'vllm.model_executor.layers.quantization.utils.layer_utils'}
    exec(compile(util.read_text(),str(util),'exec'),ns)
    base_path=root/'model_executor/kernels/linear/scaled_mm/ScaledMMLinearKernel.py'
    base_ns={'torch':torch}
    _execute([_function(base_path,'_get_layer_params','Int8ScaledMMLinearKernel')],base_path,base_ns)
    base=type('Int8Base',(),{'_get_layer_params':base_ns['_get_layer_params']})
    path=root/'model_executor/kernels/linear/scaled_mm/triton.py'
    cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='TritonInt8ScaledMMLinearKernel')
    name='vllm.model_executor.kernels.linear.scaled_mm.triton'
    module=ModuleType(name);module.__file__=str(path)
    module.__dict__.update(torch=torch,CutlassInt8ScaledMMLinearKernel=base,replace_parameter=ns['replace_parameter'])
    _execute([cls],path,module.__dict__)
    monkeypatch.setitem(sys.modules,name,module)
    kernel=module.TritonInt8ScaledMMLinearKernel()
    kernel.config=SimpleNamespace(is_channelwise=True,is_static_input_scheme=False,input_symmetric=True)
    kernel.layer_param_names=['weight','weight_scale','input_scale','input_zero_point','azp_adj']

    path=root/'model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_int8.py'
    name=patch.TARGET_MODULE
    scheme_module=ModuleType(name);scheme_module.__file__=str(path);scheme_module.torch=torch
    methods=[_function(path,n,'CompressedTensorsW8A8Int8') for n in ['process_weights_after_loading','apply_weights']]
    node=ast.ClassDef(name='CompressedTensorsW8A8Int8',bases=[],keywords=[],body=methods,decorator_list=[])
    _execute([node],path,scheme_module.__dict__)
    monkeypatch.setitem(sys.modules,name,scheme_module)
    patch.apply_to_module(scheme_module)
    scheme=scheme_module.CompressedTensorsW8A8Int8();scheme.kernel=kernel

    path=root/'model_executor/model_loader/weight_utils.py'
    name='vllm.model_executor.model_loader.weight_utils'
    default_module=ModuleType(name);default_module.__file__=str(path);default_module.torch=torch
    _execute([_function(path,'default_weight_loader')],path,default_module.__dict__)
    monkeypatch.setitem(sys.modules,name,default_module)

    owner=real_row_loader()
    data=torch.ones(1152,4304,dtype=torch.int8)
    owner.weight=parameters.ModelWeightParameter(data=data,input_dim=1,output_dim=0,weight_loader=owner.weight_loader)
    owner.weight_scale=torch.nn.Parameter(torch.ones(1152,1),requires_grad=False)
    owner.input_scale=owner.input_zero_point=owner.azp_adj=None
    owner.logical_widths=[1152];owner.scheme=scheme
    path=local/'vllm_hcu/model_executor/layers/linear.py'
    module=ModuleType('vllm_hcu.model_executor.layers.linear');module.__file__=str(path)
    module.__dict__.update(owner.weight_loader.__func__.__globals__)
    module.__dict__.update(__name__='vllm_hcu.model_executor.layers.linear',RowParallelLinear=type(owner),henvs=henvs,os=os)
    _execute([_function(path,n) for n in ['_vision_default_loader_source','_bind_vision_default_loader_after_process']],path,module.__dict__)
    module._refresh_vision_padding_after_load=owner.weight_loader.__func__.__globals__['_refresh_vision_padding_after_load']
    monkeypatch.setitem(sys.modules,module.__name__,module)
    path=local/'vllm_hcu/model_executor/layers/quantization/slimquant_w4a8.py'
    name='vllm_hcu.model_executor.layers.quantization.slimquant_w4a8'
    slim=ModuleType(name);slim.__file__=str(path);slim.torch=torch
    method=_function(path,'process_weights_after_loading','SlimQuantW4A8Int8LinearMethod')
    node=ast.ClassDef(name='SlimQuantW4A8Int8LinearMethod',bases=[],keywords=[],body=[method],decorator_list=[])
    _execute([node],path,slim.__dict__)
    slim.CompressedTensorsW8A8Int8=scheme_module.CompressedTensorsW8A8Int8
    monkeypatch.setitem(sys.modules,name,slim)
    owner.quant_method=slim.SlimQuantW4A8Int8LinearMethod()
    return owner,module,default_module.default_weight_loader
