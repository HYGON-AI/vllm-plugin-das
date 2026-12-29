#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Precompile HY4 B40800 prefill tails on CPU into a fresh Triton directory.

Use the exact DTK container, source path and final cache path of a future P
instance. This is a separate process, never an import in the live server.
"""
import argparse
import hashlib
import json
import os
import sys
import types
import importlib.util
import time
from pathlib import Path

MODEL=Path('hcu_vllm_das/models/hy_v4_flash')
PINS={
    'indexpool_prepare':{'8c884cdb4c8b22b014c544e501b107e56da7e4cf409b3bac2a1d521da7e7554a'},
    'ihc_pre_norm_gfx938':{'4a77f6275a1cadf22895fccfe63838ade603bb20035b9401b254b9ec11c9a6ec',
                          '25428502aa6f85e68ca57342e49e74855ae0403908dedf7fbddbcfed342b19b6',
                          'f94719a9f89d8052717123f59d9d8c4eddf26e438e6380bc7565aae115ad8011',
                          '64148d8a4bab617a3e3032d103477155528256105ae309ccc4d9969ed2ecd9bb'},
}
POOL={'_group_prefix','_query_metadata','_gather_groups'}
IHC={'_pre_stage1_gemm_mix','_post_pre_stage1_gemm_mix','_ihc29_post_pre'}


def require(ok,msg):
    if not ok:raise ValueError(msg)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def plan(ihc29):
    # PCP may split a logical request across two owners. Local query metadata
    # can have more entries than the global list (observed 17, 19).
    for n in range(1,41):
        yield '_query_metadata','iilli?',(n,10220,4,256),{}
    for b in range(1,21):
        yield '_group_prefix','iii',(b,4,1<<(b-1).bit_length()),{}
        # x20 speculative-free W4A8 Flash P. TOKENS and SLOTS are runtime
        # scalar arguments. M-RoPE is gathered from contiguous [T,3].
        args=(b,40800,(40800+b*3)//4,4,4,128,1,1,3,True,503808,131,1)
        for tail in 'fF':
            yield '_gather_groups','bl'+tail+'iiiiblil?',args,{}
    opts=dict(num_warps=4,num_stages=2,enable_fp_fusion=False)
    # Actual N is a runtime argument; Triton still specializes on 16 alignment.
    for n,bm,bk in ((1024,16,128),(1025,16,128),(2048,64,128),(2049,64,128),
                    (4096,64,64),(10220,64,64)):
        yield '_pre_stage1_gemm_mix','bbff',(n,12288,bm,bk),opts
    for n,bm in ((1024,16),(1025,16),(4096,32),(10220,32)):
        yield '_post_pre_stage1_gemm_mix','bbfbbff',(n,3072,12288,4,bm,128),opts
    if ihc29:
        yield '_ihc29_post_pre','bbfbbff',(10208,32,16),opts
        yield '_ihc29_post_pre','bbfbbff',(10220,32,16),opts


def load(src):
    import triton
    import triton.language as tl
    shim=sys.modules['vllm.triton_utils']=types.ModuleType('vllm.triton_utils')
    shim.tl,shim.triton=tl,triton
    package='precompile29'
    pkg=sys.modules[package]=types.ModuleType(package)
    pkg.__path__=[]
    name=package+'.ihc_pre_gfx938'
    ihc=sys.modules[name]=types.ModuleType(name)
    def unexpected(*args,**kwargs):raise RuntimeError("Model execution forbidden")
    ihc.tuned_pre=unexpected
    result={}
    for mod in PINS:
        path=src/MODEL/(mod+'.py')
        require(path.resolve()==path and sha(path) in PINS[mod],f'unrecognized source {mod}')
        spec=importlib.util.spec_from_file_location(package+'.'+mod,path)
        module=sys.modules[spec.name]=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for k in POOL|IHC:
            if hasattr(module,k):result[k]=getattr(module,k)
    require((POOL|IHC)-{'_ihc29_post_pre'}<=set(result),'missing target kernels')
    return result


def files(cache):
    return {p.parent.name: p for name in POOL|IHC for p in cache.glob('*/'+name+'.json')}


def compile_all(src,cache,reference):
    import torch
    import triton
    from triton.compiler import ASTSource, make_backend
    from triton.backends.compiler import GPUTarget
    from triton.runtime.jit import MockTensor, create_function_from_signature

    require(triton.__version__=='3.7.0','expected HCU Triton 3.7.0')
    dev=GPUTarget('hip','gfx938',64)
    backend=make_backend(dev)
    require(type(backend).__module__=='triton.backends.hcu.compiler','need HCU backend')
    kernels=load(src)
    t0=time.monotonic()
    class Wide(MockTensor):
        @staticmethod
        def ptr_range():return 1<<34
    dtypes={'i':torch.int32,'l':torch.int64,'f':torch.float32,'F':torch.float32,
            'b':torch.bfloat16,'?':torch.bool}
    manifest=[]
    todo=list(plan('_ihc29_post_pre' in kernels))
    for name,ptr,args,opt in todo:
        kernel=kernels[name]
        tensors=[(Wide if letter=='F' else MockTensor)(dtypes[letter]) for letter in ptr]
        binder=create_function_from_signature(kernel.signature,kernel.params,backend)
        bound,specialization,kw=binder(*tensors,*args,**opt)
        opts,sig,cs,attrs=kernel._pack_args(backend,opt,bound,specialization,kw)
        # Use the real dispatcher binder. The hash includes even empty attrs.
        source=ASTSource(kernel,sig,constexprs=cs,attrs=attrs)
        blob=triton.compile(source,target=dev,options=opts.__dict__)
        manifest.append(dict(name=name,args=args,pointers=ptr,hash=blob.hash))
    require(not torch.cuda.is_initialized(),'unexpected accelerator initialization')
    generated=files(cache)
    expected={item['hash'] for item in manifest}
    actual={json.loads(p.read_text())['hash'] for p in generated.values()}
    require(len(todo)==len(generated)==len(actual) and expected==actual,'check cache output')
    for p in generated.values():
        grp=p.with_name('__grp__'+p.name)
        paths=json.loads(grp.read_text())['child_paths']
        require(p.stem+'.hsaco' in paths,'missing HSACO')
        for entry in paths.values():
            q=Path(entry)
            require(q.resolve().parent==p.parent.resolve() and q.is_file(),'invalid cache path')
    comparison={}
    if reference:
        old=files(reference)
        require(old,'empty reference')
        for name in sorted(POOL|IHC):
            keys=[k for k,p in old.items() if p.stem==name]
            hits=[k for k in keys if k in generated]
            identical=[k for k in hits if sha(old[k].with_suffix('.hsaco'))==sha(generated[k].with_suffix('.hsaco'))]
            comparison[name]=dict(before=len(keys),covered=len(hits),same_binary=len(identical),missing=sorted(set(keys)-set(hits)))
    summary=dict(seconds=round(time.monotonic()-t0,3),reference=comparison,keys=len(generated),
                 cuda_initialized=torch.cuda.is_initialized(),compiler=triton.__version__,src=str(src),
                 source_sha={m:sha(src/MODEL/(m+'.py')) for m in PINS},cache=str(cache))
    print(json.dumps(summary,indent=2),flush=True)
    if reference:
        require(not any(v['missing'] for v in comparison.values()),'missing reference keys')
    return dict(summary=summary,manifest=manifest,complete=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('src',type=Path)
    cli.add_argument('cache',type=Path,help='new final TRITON_CACHE_DIR')
    cli.add_argument('report',type=Path)
    cli.add_argument('--reference',type=Path,help='matching old cache to check, never written')
    args=cli.parse_args()
    cache=args.cache.resolve()
    require(not args.cache.exists() and not args.cache.is_symlink(),'choose a fresh final Triton directory')
    require(not args.report.exists() and not args.report.is_symlink(),'choose a fresh report')
    if sys.flags.no_site:
        import sysconfig
        for kind in ('purelib','platlib'):
            if sysconfig.get_path(kind) not in sys.path:sys.path.append(sysconfig.get_path(kind))
    require('torch' not in sys.modules and 'triton' not in sys.modules,'start with python3 -S -B')
    os.environ.update(HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',CUDA_VISIBLE_DEVICES='',
                      TRITON_CACHE_DIR=str(cache),OMP_NUM_THREADS='1')
    require(not os.getenv('TRITON_INTERPRET'),'unset TRITON_INTERPRET')
    cache.mkdir(parents=True,exist_ok=False)
    result=compile_all(args.src.resolve(),cache,args.reference)
    with args.report.open('x') as f:json.dump(result,f,indent=2)

if __name__=='__main__':main()
