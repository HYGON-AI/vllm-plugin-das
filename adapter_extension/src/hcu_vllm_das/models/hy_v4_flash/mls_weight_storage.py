# SPDX-License-Identifier: Apache-2.0
"""Opt-in native-MLS parameter storage reuse for the bounded PCP4 P trial.

The registered parameter shapes stay unchanged. Their bytes use the native
MLS layout, whose five-dimensional views remain the executor's only weights.
This load-once experiment does not support exporting runtime packed weights
or replacing the executor with a CT/HIPC fallback.
"""
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import textwrap

FLAG='HCU_HY4_FLASH_EXPERIMENTAL_MLS_WEIGHT_ALIAS'
KEY='hy4_flash_mls_weight_alias'
MLS_VERSION='2.1.0+dtk2610.torch2130.2612181344.g00880b'
# Evaluated by the serving interpreter (CPython3.12 includes type_params=[]
# in FunctionDef ASTs; a host3.11 digest incorrectly rejects the same source).
MEGA_APPLY_AST='80b5be28acd16a8a3137ce3c31d09f3200cc4ff2d7c83cd50fcdc5d79337e982'
CT_APPLY_AST='1647a05cd08adf6408a636bcd5a919c2b784ef399b2d1f4a4054040290f3e90e'


def requested(config):
    flag=os.environ.get(FLAG,'0');option=(config.additional_config or {}).get(KEY,False)
    if flag not in ('0','1') or type(option) is not bool or (flag=='1')!=option:
        raise ValueError('MLS weight storage requires both explicit boolean opt-ins')
    if not option:return False
    from .indexpool_dynamic_gate import ep4_producer
    if (not ep4_producer(config) or config.speculative_config is not None
            or config.lora_config is not None or config.attention_config.hisparse_config is not None
            or config.parallel_config.enable_eplb
            or config.kernel_config.moe_backend!='deep_gemm_mega_moe'
            or os.environ.get('DG_W4A8_MLS')!='1'
            or os.environ.get('W4A8_HANG_FIX','0')!='0'):
        raise ValueError('MLS parameter reuse requires native PCP4/EP4 P without alternate executors')
    return True


def _digest(function):
    source=textwrap.dedent(inspect.getsource(inspect.unwrap(function)))
    return hashlib.sha256(ast.dump(ast.parse(source).body[0],include_attributes=False).encode()).hexdigest()


def _alias_parameters(layer,native):
    """Metadata-only operation, independently testable on CPU tensors."""
    import torch
    from torch.multiprocessing.reductions import StorageWeakRef
    names=('w13_weight_packed','w2_weight_packed')
    staged=[];old_refs=[];proof=[]
    for name,value in zip(names,native,strict=True):
        param=getattr(layer,name)
        if (not isinstance(param,torch.nn.Parameter) or param.requires_grad
                or param.dtype!=torch.int8 or value.dtype!=param.dtype
                or param.ndim!=3 or value.ndim!=5 or param.shape[0]!=value.shape[0]
                or param.numel()!=value.numel() or param.device!=value.device
                or not param.is_contiguous() or not value.is_contiguous()
                or param.storage_offset()!=0 or value.storage_offset()!=0):
            raise ValueError('MLS weights must preserve owned byte count, expert axis, dtype and device')
        old_storage=param.untyped_storage();new_storage=value.untyped_storage()
        if old_storage.nbytes()!=param.numel()*param.element_size() or new_storage.nbytes()!=old_storage.nbytes():
            raise ValueError('MLS alias requires independently owned complete allocations')
        old_ptr=old_storage.data_ptr();new_ptr=new_storage.data_ptr()
        old_refs.append(StorageWeakRef(old_storage))
        proof.append(dict(parameter=name,registered_shape=list(param.shape),native_shape=list(value.shape),
            bytes=old_storage.nbytes(),old_pointer=old_ptr,native_pointer=new_ptr,
            already_shared=old_ptr==new_ptr))
        staged.append((param,value.view(param.shape),value))
        del old_storage,new_storage
    # Validate both projections before replacing either parameter. No tensor
    # copy, quantization, arithmetic or allocator override is performed.
    for param,view,_ in staged:param.data=view
    for entry,ref in zip(proof,old_refs,strict=True):entry['old_storage_expired']=ref.expired()
    released=sum(p['bytes'] for p in proof if not p['already_shared'] and p['old_storage_expired'])
    guard=tuple((param,value,tuple(param.shape)) for param,_,value in staged)
    return dict(projections=proof,released_bytes=released),guard


def verify(method,layer):
    from ...moe.dsv41_megamoe import MegaKernel
    if type(method.moe_kernel) is not MegaKernel or method.moe_kernel.fused_experts is not method._mls_weight_owner:
        raise RuntimeError('Aliased MLS parameters cannot be used by a different executor')
    owner=method._mls_weight_owner
    for (param,native,shape),current in zip(method._mls_weight_guard,(owner.l1[0],owner.l2[0]),strict=True):
        if (current is not native or tuple(param.shape)!=shape or param.dtype!=native.dtype
                or param.untyped_storage().data_ptr()!=native.untyped_storage().data_ptr()
                or getattr(layer,'_hcu_flash_native_mls_storage',None)!='native-5d-bytes'):
            raise RuntimeError('Native MLS weight storage changed after binding')


def bind(method,layer):
    import torch
    from importlib.metadata import version
    from ...moe.dsv41_megamoe import MegaKernel
    from .megamoe_w4a8 import FlashW4A8MegaExperts
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a8_int8 import CompressedTensorsW4A8Int8MoEMethod
    if not requested(method._config):raise ValueError('MLS weight storage was not requested')
    kernel=method.moe_kernel;owner=kernel.fused_experts
    checks=dict(version=version('deepgemm')==MLS_VERSION,
        kernel=type(kernel) is MegaKernel,owner=type(owner) is FlashW4A8MegaExperts,
        mls=getattr(owner,'mls',False),no_short_tile=getattr(owner,'short_tile',None) is None,
        processed=method._processed,healthy=method._failure is None,
        mega_source=_digest(MegaKernel.apply)==MEGA_APPLY_AST,
        core_source=_digest(CompressedTensorsW4A8Int8MoEMethod.apply)==CT_APPLY_AST)
    if not all(checks.values()):
        raise RuntimeError('MLS weight storage executor contract changed: '+json.dumps(checks,sort_keys=True))
    folder=Path(os.environ['HCU_HY4_FLASH_MLS_WEIGHT_ALIAS_LOG_DIR'])
    expected=Path('/model_copy/chenhw5_hy4_night_20261216/resume22/evening22_flashmla')
    if not folder.is_absolute() or not folder.resolve().is_relative_to(expected):
        raise ValueError('MLS proof directory is outside the trial')
    layer_id=re.search(r'(?:^|\.)layers\.(\d+)\.',method._prefix)
    if layer_id is None:raise ValueError('Unknown MLS layer identity')
    folder.mkdir(parents=True,exist_ok=True)
    # The pinned MegaKernel.apply never reads its w1/w2 arguments; launch()
    # reads owner.l1/l2. Keep those exact native tensors and their scale tensors.
    tensors=(owner.l1[0],owner.l2[0])
    if not all(t.is_cuda for t in tensors):raise RuntimeError('Runtime MLS reuse requires GPU weights')
    torch.cuda.current_stream(tensors[0].device).synchronize()
    proof,guard=_alias_parameters(layer,tensors)
    method._mls_weight_guard=guard;method._mls_weight_owner=owner
    layer._hcu_flash_native_mls_storage='native-5d-bytes'
    verify(method,layer)
    proof.update(layer=int(layer_id[1]),pid=os.getpid(),executor_abi=MEGA_APPLY_AST,
        native_weight_values_unchanged=True,native_scale_values_unchanged=True,
        runtime_packed_weight_export_supported=False)
    (folder/f'layer{layer_id[1]}_pid{os.getpid()}.json').write_text(json.dumps(proof,indent=2)+'\n')
    if any(not p['already_shared'] and not p['old_storage_expired'] for p in proof['projections']):
        raise RuntimeError('Original MLS parameter storage still has another owner; retain proof and restart')
    print(f'HY4 MLS weight storage reused pid={os.getpid()} layer={layer_id[1]} released_bytes={proof["released_bytes"]}',flush=True)
