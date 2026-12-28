#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare or launch a single HY4 Flash producer, with no automatic process cleanup."""
from pathlib import Path
import argparse
import json
import os
import re
import runpy
import sys
import sysconfig

from base.check_env import check_mqa
from prepare import HERE, REPO, VARIANTS, OVERLAYS, read, sha

MODEL=Path("hcu_vllm_das/models/hy_v4_flash")
GOLD={
    'config.json':'1799c0d7856749442af751f6c8a2b1836af0c3f1b9ca7d1c4fa6f85ec93aa3ca',
    'tokenizer.json':'2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83',
    'tokenizer_config.json':'99454b593e1f893db010ab3d8968d32ff886e3711051e3e52243f0f6fc3b92dc',
    'chat_template.jinja':'11b12531403da5726b7e1f6003f479043b05999e6746d39af949cbcdfd715c35',
}
INDEX={
    '_paged_mqa_mask_triton.py':'26af9bbaf9d847f47f550ea985fc2f3964c43b378d51455890d93969b944a01d',
    'indexer_topk_lightop.py':'7d1e95754f6a97cc2a389db32f516224dc43e035e35d5b9d4472c9ab66344761',
}

def require(ok,msg):
    if not ok:raise ValueError(msg)

def check_src(src,variant):
    m=read(HERE/'base/source.json')
    expected={**m['unchanged'],**m['overlay']}
    for name in OVERLAYS[variant]:
        expected.update(read(HERE/'overlays'/(name+'.json')))
    for rel,checksum in expected.items():
        if Path(rel).name in ('mqa_rank_adapter.py','mqa_rank_top511.py'):
            continue  # These two qualified binary pins are checked below.
        require(sha(src/rel)==checksum,'Source mismatch '+rel)
    require((src/MODEL/('_hy4_ids'+sysconfig.get_config_var('EXT_SUFFIX'))).is_file(),'Rebuild _hy4_ids')

def qualify_binary(src,pyfile,library,marker):
    actual=(src/MODEL/pyfile).read_text()
    orig=(HERE/'overlays/rpc'/MODEL/pyfile)
    if not orig.exists(): orig=HERE/'base/overlay'/MODEL/pyfile
    reference=orig.read_text()
    require(reference.count(marker)==1 and reference.replace(marker,sha(library))==actual,
            'Binary and source do not match for '+pyfile)

def materialize(args):
    env=read(HERE/'service.json')['env']
    argv=read(HERE/'service.json')['argv']
    src=args.src.resolve()
    w=args.run.resolve()
    model=args.model.resolve()
    tokenizer=args.tokenizer.resolve()
    ids=args.devices.split(',')
    require(len(ids)==4 and len(set(ids))==4 and all(re.fullmatch('0|[1-9][0-9]*',i) for i in ids),'Choose four distinct devices')
    require(1024<=args.port<65532,'Choose four unprivileged adjacent ports')
    require(not w.exists() and REPO not in w.parents,'Use a fresh run directory outside the repository')
    for name,digest in GOLD.items():
        path=(model if name=='config.json' else tokenizer)/name
        require(sha(path)==digest,'Wrong checkpoint or client tokenizer '+name)
    eplb=HERE/'data/eplb.json'
    cfg=read(model/'config.json')
    cfg['text_config'].update(flash_deepep_native1536=False,flash_deepep_ht=True)
    mqa=args.mqa.resolve()
    mls=args.mls.resolve()
    resident=args.resident.resolve()
    require(check_mqa(mqa),'MQA qualification incomplete')
    check_src(src,args.variant)
    qualify_binary(src,'mqa_rank_adapter.py',mqa/'encoded/kernel.so',
            '1292cddbb008c0438febdf232a1e33ba858e697ec0a0f9e5e4e7c952b0aba35c')
    qualify_binary(src,'mqa_rank_top511.py',src/MODEL/'libhy4_top512_qualified.so',
            'c6135fff90740b61345f95f2965aabf73d849ca40e129721c3a4631748eaad0a')
    require(sha(mls)=='958105abd325fd4b9999e21f3a53696de781b1ff3fe70bb29c9875708e9f477a','MLS kernel mismatch')
    prefix='HCU_HY4_FLASH_'
    dsa=resident/'dsa_wait4/libhy4_h32_strided.so'
    swa_variant='swa_hot' if args.variant=='fastids' else 'swa_base'
    swa=resident/swa_variant/'libhy4_swa512.so'
    r=read(args.resident_results)
    require(r['complete'] and len(r['cases'])>=10,'Resident checks incomplete')
    for label,path,h,key in [('DSA_RESIDENT32',dsa,32,'dsa_wait4'),('SWA_RESIDENT512',swa,64,swa_variant)]:
        digest=sha(path)
        libs=r['libraries'][str(h)]
        pin=libs.get(key,libs.get('live') if key=='swa_base' else None)
        require(pin==digest,'Resident mismatch')
        env[prefix+label+'_LIBRARY']=str(path)
        env[prefix+label+'_SHA256']=digest
    if args.variant=='fastids':env[prefix+'RPC_ARRAY']='1'
    if args.variant=='shkv':env[prefix+'DSA_SHARED_PREFIX']='1'
    table=HERE/'data'/('qv.csv' if args.variant=='rpc' else 'value.csv')
    env.update(HIP_VISIBLE_DEVICES=args.devices,HY4_FLASH_MODEL_PATH=str(model),
        VLLM_HOST_IP=args.address,VLLM_PORT=str(args.port+2),VLLM_MOONCAKE_BOOTSTRAP_PORT=str(args.port+1),
        GLOO_SOCKET_IFNAME=args.interface,NCCL_SOCKET_IFNAME=args.interface,
        HCU_HY4_FLASH_MLS_SPECIALIZATION_LIB=str(mls),HCU_HY4_FLASH_MQA_RANK_ROOT=str(mqa),
        ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH=str(table),TMPDIR=str(w/'tmp'))
    fields=dict(MODEL=model,CACHE=w/'cc',EPLB=eplb,TOKENIZER=tokenizer,HF_CONFIG_PATH=w/'config',
                HOST=args.host,PORT=args.port,MASTER_PORT=args.port+2,DATA_PARALLEL_RPC_PORT=args.port+3)
    def sub(s):
        return re.sub(r'@([A-Z_]+)@',lambda m:str(fields[m[1]]),s)
    argv=[sub(v) for v in argv]
    env={k:sub(v) for k,v in env.items()}
    extra=json.loads(argv[argv.index('--additional-config')+1])
    require(sha(eplb)==extra['hy4_flash_static_eplb']['sha256'],'Wrong expert map')
    encoder=REPO/'experiments/hy4_flash_trace_20261216/pdbench127'
    overlay=w/'indexpool'
    from importlib import metadata
    adapter=Path(metadata.distribution('hcu_adapter').locate_file('hcu_adapter')).resolve()
    w.mkdir(parents=True)
    generator=REPO/'experiments/hy4_flash_share_20261212/prepare_dynamic_indexpool.py'
    runpy.run_path(str(generator))['build_overlay'](adapter,overlay)
    for name,digest in INDEX.items():
        require(sha(overlay/'hcu_adapter/kernels'/name)==digest,'Dynamic indexer mismatch')
    roots=[overlay,src,encoder,adapter.parent]
    env['PYTHONPATH']=os.pathsep.join(map(str,roots))
    for name in ('cc','tmp','config'):(w/name).mkdir()
    (w/'config/config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    (w/'launch.json').write_text(json.dumps(dict(argv=argv,env=env,variant=args.variant,
        table_sha256=sha(table)),indent=2))
    return argv,env,w

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=VARIANTS,default='rpc')
    for name in ('src','model','tokenizer','run','mqa','mls','resident','resident-results'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--devices',required=True)
    p.add_argument('--host',default='127.0.0.1')
    p.add_argument('--port',type=int,default=29420)
    p.add_argument('--address',required=True)
    p.add_argument('--interface',required=True)
    p.add_argument('--start',action='store_true')
    args=p.parse_args()
    argv,env,w=materialize(args)
    print('Prepared',w/'launch.json',flush=True)
    if not args.start:return
    for key in ('HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16','HY4_FLASH_MAP_MODE','HY4_FLASH_MAP_SOURCE',
                'HY4_FLASH_MAP_SHA256','DG_W4A8_MLS_DECODE'):
        os.environ.pop(key,None)
    os.environ.update(env)
    os.chdir(w)
    os.execv(sys.executable,[sys.executable,'-B',str(HERE/'entry.py'),*argv[1:]])

if __name__=='__main__':main()
