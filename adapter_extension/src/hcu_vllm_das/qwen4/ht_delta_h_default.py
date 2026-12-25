"""Experimental DeltaH-only adapter. Import is stdlib-only and has NO activation.

No global provider mutation, no auto-sitecustomize, no service/graph launch.
Actual activation is allowed only in an initialized, pre-model-load TP1 worker.
Uses the existing plugin installer AST/markers rather than nesting wrappers.
"""
from __future__ import annotations
import ast
from collections import Counter
import copy
import functools
import importlib
import importlib.util
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
SITE=Path(importlib.util.find_spec('vllm').origin).resolve().parent.parent
HOOK_PATH=Path(__file__).resolve().parent/'_ht_delta_hooks'/'patch_fla_chunk_delta_h.py'
HOOK_NAME='hcu_vllm_das.qwen4._ht_delta_hooks.patch_fla_chunk_delta_h'
CHUNK_NAME='vllm.third_party.flash_linear_attention.ops.chunk'
REF_PATH=SITE/'vllm/third_party/flash_linear_attention/ops/chunk_delta_h.py'
NATIVE_PATH=SITE/'aiter/ops/fla.py'
OP='chunk_gated_delta_rule_fwd_h'
CAND='chunk_gated_delta_rule_fwd_vllm_hip_blockdim64'
OWNER='_qwen4_experiment_delta_h_only_v1'
REF_PARAMS=('k','w','u','g','gk','initial_state','output_final_state','chunk_size','save_new_value','cu_seqlens','chunk_indices','chunk_offsets','use_exp2')
REF_DEFAULTS=dict(g=None,gk=None,initial_state=None,output_final_state=False,chunk_size=64,save_new_value=True,cu_seqlens=None,chunk_indices=None,chunk_offsets=None,use_exp2=False)
NATIVE_PARAMS=('k','w','u','g','gk','initial_state','initial_state_indices','output_final_state','chunk_size','save_new_value','cu_seqlens','chunk_indices','chunk_offsets','use_exp2','transpose_state_layout','kernel_cfg','checkpoint_state','checkpoint_offsets','checkpoint_state_indices','null_state_index')
NATIVE_DEFAULTS={**REF_DEFAULTS,'initial_state_indices':None,'output_final_state':True,'transpose_state_layout':True,'kernel_cfg':None,'checkpoint_state':None,'checkpoint_offsets':None,'checkpoint_state_indices':None,'null_state_index':-1}
_SESSIONS={}

class ActivationRefused(RuntimeError):pass

def static_contracts():
    """Read installed AST only; does not import torch/vLLM/AITER."""
    result={}
    for label,path,name,params in [('reference',REF_PATH,OP,REF_PARAMS),('candidate',NATIVE_PATH,CAND,NATIVE_PARAMS)]:
        node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
        found=tuple(x.arg for x in node.args.posonlyargs+node.args.args)
        if found!=params or node.args.kwonlyargs or node.args.vararg or node.args.kwarg:
            raise ActivationRefused(label+' installed AST signature mismatch')
        result[label]=dict(path=str(path),line=node.lineno,parameters=found,
                           defaults=[ast.unparse(x) for x in node.args.defaults])
    return result

def narrow_guard(kw,arch):
    # Only host metadata: no GPU query, .item/.tolist, copies or casts.
    if arch!='gfx936':return 'architecture'
    k,w,u=(kw[x] for x in ('k','w','u'))
    if any(x.ndim!=4 for x in (k,w,u)):return 'rank'
    B,T,H,K=k.shape
    if B!=1 or not (0<T<=8192) or (H,K)!=(16,128) or w.shape!=(1,T,32,128) or u.shape!=(1,T,32,128):return 'bounded_qwen_tp1_shape'
    for x in (k,w,u):
        if str(x.dtype)!='torch.bfloat16' or not x.is_contiguous() or x.requires_grad or not str(x.device).startswith('cuda') or x.device!=k.device:return 'activation_dtype_layout_device_or_grad'
    if type(kw['chunk_size']) is not int or kw['chunk_size']!=64:return 'chunk_size'
    if kw['gk'] is not None or kw['use_exp2'] is not False:return 'gate_mode'
    if any(type(kw[n]) is not bool for n in ('output_final_state','save_new_value','use_exp2')):return 'flag_type'
    g=kw['g']
    if g is None or g.shape!=(1,T,32) or str(g.dtype)!='torch.float32' or not g.is_contiguous() or g.device!=k.device or g.requires_grad:return 'gate'
    cu,ci,co=(kw[x] for x in ('cu_seqlens','chunk_indices','chunk_offsets'))
    if any(x is None for x in (cu,ci,co)):return 'explicit_metadata'
    N=cu.shape[0]-1 if cu.ndim==1 else -1
    if not (1<=N<=64) or str(cu.dtype) not in ('torch.int32','torch.int64'):return 'bounded_cu'
    if ci.ndim!=2 or ci.shape[1]!=2 or ci.shape[0]<1 or str(ci.dtype) not in ('torch.int32','torch.int64'):return 'chunk_indices'
    if co.shape not in ((N,),(N+1,)) or str(co.dtype)!='torch.int64':return 'chunk_offsets_NO_CAST'
    if any(x.device!=k.device or not x.is_contiguous() or x.requires_grad for x in (cu,ci,co)):return 'metadata_device_or_layout'
    s=kw['initial_state']
    if s is not None and (s.shape!=(N,32,128,128) or str(s.dtype)!='torch.float32' or not s.is_contiguous() or s.device!=k.device or s.requires_grad):return 'state_VK_fp32_dense'
    return None

def _build_installer(hook, candidate, arch, counts):
    """Reuse exact existing apply_to_module; replace ONLY inner callable body.

    All original outer signature checks, marker assignments and wraps(original)
    stay intact. Unused resolver *factories* remain lazy and are not selected.
    No production module/global/disk function is replaced by this compiler.
    """
    node=copy.deepcopy(next(n for n in ast.parse(HOOK_PATH.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='apply_to_module'))
    inner=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='hcu_chunk_delta_h']
    if len(inner)!=1:raise ActivationRefused('Existing hook AST structure changed')
    call='return _experiment_dispatch(original, '+', '.join(f'{n}={n}' for n in REF_PARAMS)+')'
    inner[0].body=ast.parse(call).body
    def dispatch(original,**kw):
        reason=narrow_guard(kw,arch)
        if reason is not None:
            counts['fallback:'+reason]+=1
            return original(**kw)
        if kw['cu_seqlens'].shape[0]>17:
            from hcu_vllm_das.qwen4 import ct_ht_wide_gdn as wide
            return wide.dispatch_h(kw,original,candidate)
        counts['native_python_dispatch']+=1
        # No retry/fallback after candidate invocation, including async faults.
        return candidate(k=kw['k'],w=kw['w'],u=kw['u'],g=kw['g'],gk=None,
            initial_state=kw['initial_state'],initial_state_indices=None,
            output_final_state=kw['output_final_state'],chunk_size=64,
            save_new_value=kw['save_new_value'],cu_seqlens=kw['cu_seqlens'],
            chunk_indices=kw['chunk_indices'],chunk_offsets=kw['chunk_offsets'],
            use_exp2=False,transpose_state_layout=True,kernel_cfg=None,
            checkpoint_state=None,checkpoint_offsets=None,checkpoint_state_indices=None,null_state_index=-1)
    # A shallow globals COPY prevents changes to the real hook/resolver modules.
    ns=dict(hook.__dict__);ns['_experiment_dispatch']=dispatch
    tree=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    exec(compile(tree,str(HERE/'delta_h_scoped_shim.py')+'::<reused-plugin-installer>','exec'),ns)
    return ns['apply_to_module']

def _snapshot(chunk,hook):
    keys=(OP,hook._MARKER,'_vllm_hcu_original_'+OP)
    return {k:(hasattr(chunk,k),getattr(chunk,k,None)) for k in keys}

def _restore(chunk,snapshot):
    for k,(exists,value) in snapshot.items():
        if exists:setattr(chunk,k,value)
        elif hasattr(chunk,k):delattr(chunk,k)

def _install_with_dependencies(hook,chunk,candidate,*,arch,phase):
    """Private seam for CPU mock tests; public activation enforces worker checks."""
    if phase!='before_model_load':raise ActivationRefused('Only pre-model-load activation; no live graph hot-switch')
    if arch!='gfx936':raise ActivationRefused('Only supported gfx936')
    if chunk.__name__!=CHUNK_NAME:raise ActivationRefused('Wrong consumer alias owner')
    current=getattr(chunk,OP)
    session=_SESSIONS.get(id(chunk))
    if session is not None:
        if current is not session.wrapper:raise ActivationRefused('Consumer replaced after experiment installation')
        return dict(status='already_active',wrapper_depth=1,changed_alias=CHUNK_NAME+'.'+OP)
    # Reviewed gdn_aiter owns the same GDN prefill consumer and its new
    # hcu-ck/hcu-aiter provider supersedes this legacy delta_h adapter.  Its
    # wrapper has no delta_h marker, so leave it intact instead of stacking or
    # treating the shared consumer as an unowned collision.
    if (not getattr(chunk, hook._MARKER, False)
            and getattr(chunk, '_hcu_gdn_aiter_fla_applied', False)):
        return dict(status='skipped_new_gdn_wrapper',wrapper_depth=0,
                    changed_alias=CHUNK_NAME+'.'+OP)
    if getattr(current,OWNER,False):raise ActivationRefused('Orphan experiment marker; restart worker')
    snapshot=_snapshot(chunk,hook)
    original=current
    replaced_old=False
    if getattr(chunk,hook._MARKER,False):
        hook.already_applied(chunk,hook._MARKER,((chunk,OP,hook.TARGETS[0],hook._WRAPPER),))
        original=getattr(chunk,'_vllm_hcu_original_'+OP,None)
        if not callable(original) or getattr(current,'__wrapped__',None) is not original or Path(current.__code__.co_filename).resolve()!=HOOK_PATH:
            raise ActivationRefused('Unknown existing wrapper; do not stack/unwrap blindly')
        replaced_old=True
    elif getattr(current,hook._WRAPPER,False) or hasattr(current,'__wrapped__'):
        raise ActivationRefused('Unowned wrapper/marker collision')
    if Path(inspect.getfile(original)).resolve()!=REF_PATH or original.__name__!=OP:
        raise ActivationRefused('Fallback is not actual installed canonical reference')
    hook.require_exact_signature(original,str(REF_PATH)+':'+OP,positional=REF_PARAMS,defaults=REF_DEFAULTS)
    hook.require_exact_signature(candidate,str(NATIVE_PATH)+':'+CAND,positional=NATIVE_PARAMS,defaults=NATIVE_DEFAULTS)
    counts=Counter()
    installer=_build_installer(hook,candidate,arch,counts)
    try:
        # Safe only at the checked pre-model-load phase; no concurrent inference.
        if replaced_old:
            setattr(chunk,OP,original);setattr(chunk,hook._MARKER,False)
        changed=installer(chunk)
        if not changed:raise ActivationRefused('Existing hook installer did not install owned wrapper')
        wrapper=getattr(chunk,OP);setattr(wrapper,OWNER,True)
        if getattr(wrapper,'__wrapped__',None) is not original:raise ActivationRefused('Nested/unknown wrapper')
        _SESSIONS[id(chunk)]=SimpleNamespace(chunk=chunk,hook=hook,wrapper=wrapper,original=original,snapshot=snapshot,counts=counts)
    except Exception:
        _restore(chunk,snapshot);raise
    return dict(status='active',wrapper_depth=1,replaced_known_old_hook=replaced_old,
                changed_alias=CHUNK_NAME+'.'+OP,global_provider_changed=False,chunk_o_decode_changed=False)

def activate_in_worker(worker,*,enabled=False,phase='before_model_load'):
    """Cold-start lifecycle callback / callable collective_rpc(self,...) entry.

    Requires already initialized device but NO loaded model. On a ready server
    it refuses rather than claiming already-captured graphs were rewritten.
    """
    if type(enabled) is not bool:raise ActivationRefused('enabled must be bool')
    if not enabled:return dict(status='disabled',imports_gpu_packages=False)
    if phase!='before_model_load':raise ActivationRefused('Only before_model_load is supported')
    runner=getattr(worker,'model_runner',None)
    if getattr(runner,'model',None) is not None:raise ActivationRefused('Model already loaded; use a fresh worker, NOT hot RPC activation')
    config=getattr(worker,'vllm_config',None)
    if getattr(getattr(config,'parallel_config',None),'tensor_parallel_size',None)!=1:raise ActivationRefused('Only TP1 supported geometry')
    static_contracts()
    torch=importlib.import_module('torch')
    if not torch.cuda.is_initialized():raise ActivationRefused('Call only after owning worker init_device')
    if torch.cuda.is_current_stream_capturing():raise ActivationRefused('Never activate during graph capture')
    arch=torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(':')[0]
    if arch!='gfx936':raise ActivationRefused('Only gfx936')
    hook=importlib.import_module(HOOK_NAME)
    if Path(hook.__file__).resolve()!=HOOK_PATH:raise ActivationRefused('Wrong plugin checkout: resolved='+str(Path(hook.__file__).resolve())+' expected='+str(HOOK_PATH))
    chunk=importlib.import_module(CHUNK_NAME)
    if Path(chunk.__file__).resolve()!=SITE/'vllm/third_party/flash_linear_attention/ops/chunk.py':raise ActivationRefused('Not actual installed vLLM chunk consumer')
    native=importlib.import_module('aiter.ops.fla')
    if Path(native.__file__).resolve()!=NATIVE_PATH:raise ActivationRefused('Unexpected native module path')
    candidate=getattr(native,CAND)
    return dict(_install_with_dependencies(hook,chunk,candidate,arch=arch,phase=phase), runtime_hook_path=str(Path(hook.__file__).resolve()))

def status_in_worker(worker=None):
    return dict(active=[dict(alias=CHUNK_NAME+'.'+OP,
                            consumer_still_owned=getattr(s.chunk,OP) is s.wrapper,
                            wrapper_depth=1,python_counts=dict(s.counts)) for s in _SESSIONS.values()],
                note='Capture/eager Python counts only; graph replay is not a Python call. No GPU query.')

def restore_in_worker(worker,*,phase='before_model_load'):
    if phase!='before_model_load' or getattr(getattr(worker,'model_runner',None),'model',None) is not None:
        raise ActivationRefused('No live graph uninstall; fresh/pre-model worker only')
    for key,s in list(_SESSIONS.items()):
        if getattr(s.chunk,OP) is not s.wrapper:raise ActivationRefused('Alias collision; do not overwrite another owner')
        _restore(s.chunk,s.snapshot);del _SESSIONS[key]
    return dict(status='restored',global_provider_changed=False)

class DeltaHExperimentWorkerExtension:
    """Opt-in standalone extension; COMPOSE with any existing extension first.

    Installed WorkerWrapperBase calls this after init_device, before load_model.
    Never replace an existing capacity/profiler extension without composition.
    """
    def init_worker_extension(self):
        import os
        self._delta_h_experiment_activation=activate_in_worker(self,enabled=os.getenv('QWEN4_EXPERIMENT_DELTAH_ONLY','0')=='1')
    def delta_h_experiment_status(self):return status_in_worker(self)
    def delta_h_experiment_activate(self,enabled=False,phase='before_model_load'):
        return activate_in_worker(self,enabled=enabled,phase=phase)




def install_model(model_class):
    original_init = model_class.__init__
    if getattr(original_init, '_das_ht_delta_h_default', False):
        return
    @functools.wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if os.environ.get('DAS_QWEN4_HT_GDN_WIDE') != '1' or _SESSIONS:
            return
        worker = SimpleNamespace(vllm_config=kwargs['vllm_config'], model_runner=SimpleNamespace(model=None))
        activate_in_worker(worker, enabled=True)
    initialize._das_ht_delta_h_default = True
    model_class.__init__ = initialize
