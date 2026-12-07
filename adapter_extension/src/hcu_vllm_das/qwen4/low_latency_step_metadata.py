# SPDX-License-Identifier: Apache-2.0
"""Default-off greedy metadata handoff via this call's SamplerOutput only."""
import ast
import dataclasses
import functools
import hashlib
import inspect
import os
import textwrap
import numpy as np
import torch
from vllm.v1.worker.gpu.sample.output import SamplerOutput

SHAS=dict(_verify='3441c8576efe208ed69c03101d3c7bc0cc0e945fef7951c284abfea9d2461bef',
          _verify_in_chunks='76cdad69d28c99caa01df06b7902e39e81cc8645c5af0578eec3c0ae27874cfc',
          __call__='05e166233fe52cb848b27322cc53c6ff1ffee5c02b7275540dee96a8c1a48c9e',
          sample_tokens='8965079d07f8d0e8710d9ee4eda6056911bfc93adcc5de0fc3414f5f39d5c649')

# Native0.33 adds invalid-draft verification and omits drafted/verified
# runner metrics. Qualify its actual sampling handoff sites separately.
COMPAT033_SHAS=dict(
    _verify='c6c7c2ae4e13935081ffa85e2a6d332acdfdf4787a6757c54cc48d1a31d77e44',
    _verify_in_chunks='7e1ea580354815bf4990177eb49133a6882b4a18eac942c538d0e4e4a5649b67',
    __call__='421fd2df7bb2e1c990eee3b650a23bc3f4c5cc03da5ae954f2f02897fa5ce551',
    sample_tokens='e3e53dc1dfad7a67f3eac75f934d2366fad4d433dc3ccc7e265da4ba024503bf')

_audit=dict(enabled=False,selected_calls=0,fallback_calls=0,counts_handoff_calls=0,counts_fallback_calls=0,source_sha256={})
_native_rejection=None
_include_metrics=True


@dataclasses.dataclass(slots=True)
class MetadataSamplerOutput(SamplerOutput):
    drafted_verified:tuple|None=None
    counts_batch:object=None
    counts_state:object=None


def admitted(owner,batch,mapping,args,kwargs):
    from .low_latency_greedy_rejection import admitted as greedy_admitted
    if not greedy_admitted(owner,mapping,args,kwargs):return False
    try:
        state=owner.sampler.req_states.draft_tokens
        if (batch.num_reqs!=1 or batch.num_draft_tokens!=2 or batch.has_prefill
                or batch.pcp is not None or batch.num_admitted_draft_tokens is not None
                or batch.fast_prefill is not None or batch.cu_num_logits_np.tolist()!=[0,3]
                or batch.idx_mapping_np.tolist()!=mapping.tolist()):return False
        if (state.ndim!=2 or state.shape[1]!=2 or state.dtype!=torch.int64
                or not state.is_cuda or state.device!=args[0].device
                or int(mapping[0])>=state.shape[0]
                or batch.seq_lens.shape!=(1,) or not batch.seq_lens.is_contiguous()
                or not batch.idx_mapping.is_contiguous()
                or batch.seq_lens.dtype not in (torch.int32,torch.int64)
                or batch.idx_mapping.dtype not in (torch.int32,torch.int64)):return False
        if (bool(batch.is_prefilling_np[0])
                or int(batch.num_computed_prefill_tokens_np[0])<int(batch.prefill_len_np[0])):return False
        return all(t.device==args[0].device for t in (batch.seq_lens,batch.idx_mapping,owner.sampler.req_states.prefill_len.gpu))
    except (AttributeError,IndexError,TypeError,ValueError):return False


def dispatch(owner,batch,mapping,*args,**kwargs):
    if admitted(owner,batch,mapping,args,kwargs):
        from .low_latency_greedy_metadata_candidate import sample_with_metadata
        _audit['selected_calls']+=1
        state=owner.sampler.req_states
        return sample_with_metadata(args[0],args[2],args[3],args[10],batch.idx_mapping,
                                    batch.seq_lens,state.prefill_len.gpu,state.draft_tokens,include_metrics=_include_metrics)
    _audit['fallback_calls']+=1
    from . import low_latency_greedy_rejection as greedy
    if greedy.audit()['enabled']:sampled,count=greedy._dispatch(owner,mapping,*args,**kwargs)
    else:sampled,count=_native_rejection(*args,**kwargs)
    return sampled,count,None,None,None


def sampled_metadata_or_native(rejected,*args):
    if rejected is not None:return args[0],rejected
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    return get_num_sampled_and_rejected(*args)


def attach(output,batch,state,drafted,verified):
    if drafted is None or verified is None:return output
    return MetadataSamplerOutput(**{f.name:getattr(output,f.name) for f in dataclasses.fields(SamplerOutput)},
                                 drafted_verified=(drafted,verified),counts_batch=batch,counts_state=state)


def get_counts(owner,batch,output):
    if (isinstance(output,MetadataSamplerOutput) and output.counts_batch is batch
            and output.counts_state is owner.req_states.draft_tokens
            and owner.model_state.num_new_sampled_tokens_per_step==1
            and owner.num_speculative_steps==2 and owner.speculator is not None):
        _audit['counts_handoff_calls']+=1
        return output.drafted_verified
    _audit['counts_fallback_calls']+=1
    return owner._get_num_drafted_and_verified(batch)


def _tree(original):
    source=textwrap.dedent(inspect.getsource(original));sha=hashlib.sha256(source.encode()).hexdigest()
    if sha not in (SHAS[original.__name__],COMPAT033_SHAS.get(original.__name__)):raise RuntimeError('Native metadata source contract changed: '+original.__name__)
    tree=ast.parse(source);assert len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef)
    return tree,dict(inspect.unwrap(original).__globals__),sha


def _compile(tree,namespace,original):
    ast.fix_missing_locations(tree)
    exec(compile(tree,'<hcu-qwen4-explicit-step-metadata>','exec'),namespace)
    return functools.update_wrapper(namespace[original.__name__],original)


def _extra_targets(node,names):
    assert isinstance(node,ast.Tuple)
    node.elts.extend(ast.Name(id=n,ctx=ast.Store()) for n in names)


def _append_return(node,names):
    assert isinstance(node.value,ast.Tuple)
    node.value.elts.extend(ast.Constant(value=None) if n is None else ast.Name(id=n,ctx=ast.Load()) for n in names)


def rewrite_verifier(original):
    tree,namespace,sha=_tree(original);fn=tree.body[0]
    fn.args.args.insert(1,ast.arg(arg='_hcu_batch'));hits=0
    for n in ast.walk(tree):
        if (isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
                and isinstance(n.value.func,ast.Name) and n.value.func.id=='rejection_sample'):
            n.value.func.id='_hcu_metadata_rejection'
            n.value.args=[ast.Name(id='self',ctx=ast.Load()),ast.Name(id='_hcu_batch',ctx=ast.Load()),ast.Name(id='idx_mapping_np',ctx=ast.Load()),*n.value.args]
            assert len(n.targets)==1;_extra_targets(n.targets[0],['_hcu_rejected','_hcu_drafted','_hcu_verified']);hits+=1
        if isinstance(n,ast.Return):_append_return(n,['_hcu_rejected','_hcu_drafted','_hcu_verified'])
    assert hits==1
    namespace['_hcu_metadata_rejection']=dispatch
    return _compile(tree,namespace,original),sha


def rewrite_chunks(original,verifier):
    tree,namespace,sha=_tree(original);hits=returns=0
    for n in ast.walk(tree):
        if (isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
                and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='_verify'):
            n.value.func=ast.Name(id='_hcu_metadata_verify',ctx=ast.Load())
            n.value.args=[ast.Name(id='self',ctx=ast.Load()),ast.Name(id='input_batch',ctx=ast.Load()),*n.value.args]
            assert len(n.targets)==1;_extra_targets(n.targets[0],['_hcu_rejected','_hcu_drafted','_hcu_verified']);hits+=1
        if isinstance(n,ast.Return):
            single=isinstance(n.value,ast.Tuple) and isinstance(n.value.elts[0],ast.Subscript)
            _append_return(n,['_hcu_rejected','_hcu_drafted','_hcu_verified'] if single else [None,None,None]);returns+=1
    assert hits==1 and returns==2
    namespace['_hcu_metadata_verify']=verifier
    return _compile(tree,namespace,original),sha


def rewrite_call(original,chunks):
    tree,namespace,sha=_tree(original);hits=dict(chunks=0,counts=0,output=0)
    for n in ast.walk(tree):
        if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call):
            call=n.value
            if isinstance(call.func,ast.Attribute) and call.func.attr=='_verify_in_chunks':
                call.func=ast.Name(id='_hcu_metadata_chunks',ctx=ast.Load());call.args.insert(0,ast.Name(id='self',ctx=ast.Load()))
                _extra_targets(n.targets[0],['_hcu_rejected','_hcu_drafted','_hcu_verified']);hits['chunks']+=1
            elif isinstance(call.func,ast.Name) and call.func.id=='get_num_sampled_and_rejected':
                call.func.id='_hcu_sampled_metadata_or_native';call.args.insert(0,ast.Name(id='_hcu_rejected',ctx=ast.Load()));hits['counts']+=1
        if isinstance(n,ast.Return):
            assert isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='SamplerOutput'
            state=ast.parse('self.sampler.req_states.draft_tokens',mode='eval').body
            n.value=ast.Call(func=ast.Name(id='_hcu_attach_step_metadata',ctx=ast.Load()),args=[n.value,ast.Name(id='input_batch',ctx=ast.Load()),state,ast.Name(id='_hcu_drafted',ctx=ast.Load()),ast.Name(id='_hcu_verified',ctx=ast.Load())],keywords=[]);hits['output']+=1
    assert hits==dict(chunks=1,counts=1,output=1),hits
    namespace.update(_hcu_metadata_chunks=chunks,_hcu_sampled_metadata_or_native=sampled_metadata_or_native,_hcu_attach_step_metadata=attach)
    return _compile(tree,namespace,original),sha


def rewrite_runner(original):
    tree,namespace,sha=_tree(original);hits=0
    for n in ast.walk(tree):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='_get_num_drafted_and_verified':
            assert len(n.args)==1 and not n.keywords
            n.func=ast.Name(id='_hcu_get_step_counts',ctx=ast.Load());n.args=[ast.Name(id='self',ctx=ast.Load()),*n.args,ast.Name(id='sampler_output',ctx=ast.Load())];hits+=1
    if sha==COMPAT033_SHAS['sample_tokens']:
        assert hits==0 and not hasattr(original,'_hcu_get_step_counts')
        return original,sha
    assert hits==1
    namespace['_hcu_get_step_counts']=get_counts
    return _compile(tree,namespace,original),sha


def enable():
    global _native_rejection,_include_metrics
    if os.getenv('HCU_QWEN4_STEP_METADATA_FUSION','0')!='1' or _audit['enabled']:return
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as native
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    verifier,a=rewrite_verifier(native.RejectionSampler._verify)
    chunks,b=rewrite_chunks(native.RejectionSampler._verify_in_chunks,verifier)
    call,c=rewrite_call(native.RejectionSampler.__call__,chunks)
    runner,d=rewrite_runner(GPUModelRunner.sample_tokens)
    # Publish only after every contract was verified and compiled successfully.
    _native_rejection=native.rejection_sample
    _include_metrics=hasattr(GPUModelRunner,'_get_num_drafted_and_verified')
    native.RejectionSampler.__call__=call;GPUModelRunner.sample_tokens=runner
    _audit.update(enabled=True,include_drafted_verified_metrics=_include_metrics,source_sha256=dict(_verify=a,_verify_in_chunks=b,__call__=c,sample_tokens=d))


def audit():return dict(_audit)
