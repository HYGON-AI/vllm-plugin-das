#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare or launch a single HY4 Flash producer, with no automatic process cleanup."""
from pathlib import Path
import argparse
import json
import os
import re
import runpy
import subprocess
import sys
import sysconfig
import tempfile

from base.check_env import check_mqa
import gate30
from prepare import GATE_MODES, HERE, REPO, VARIANTS, OVERLAYS, read, sha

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
    if variant in GATE_MODES:
        expected[str(gate30.ATTN)] = gate30.TARGET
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

def check_resident(r):
    require(r['complete'] and r['hardware'].split(':')[0]=='gfx938', 'Resident checks incomplete')
    required = {(32, 67, 'guard'), (64, 67, 'guard')}
    for heads, layouts in [(32, ('grouped','random')), (64, ('window','random'))]:
        required.update((heads, rows, layout) for rows in (5455,10208) for layout in layouts)
    for case in r['cases']:
        require(case['output_lse_max_bit_exact'] and case['guard_pass'], 'Resident comparison failed')
        required.discard((case['heads'], case['rows'], case['locality']))
    require(not required, 'Missing resident test cases: '+str(sorted(required)))


def configure_async(argv, env):
    for option, old, new in [
        ('--max-num-seqs', '16', '20'),
        ('--max-num-batched-tokens', '40832', '40800'),
        ('--max-num-scheduled-tokens', '40832', '40800'),
        ('--scheduler-cls', 'hcu_vllm_das.models.hy_v4_flash.ipc_scheduler.HY4PackedScheduler',
         'hcu_vllm_das.models.hy_v4_flash.ipc_scheduler.HY4PackedSchedulerAsync'),
    ]:
        idx = argv.index(option) + 1
        require(argv.count(option) == 1 and argv[idx] == old, 'Unexpected base '+option)
        argv[idx] = new
    require(argv.count('--no-async-scheduling') == 1 and '--async-scheduling' not in argv,
            'Check base scheduling mode')
    argv[argv.index('--no-async-scheduling')] = '--async-scheduling'
    env['HY4_ASYNC37'] = '1'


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
    dsa_variant='dsa_hot' if args.dsa_hot or 'gate29' in OVERLAYS[args.variant] else 'dsa_wait4'
    dsa=resident/dsa_variant/'libhy4_h32_strided.so'
    features=OVERLAYS[args.variant]
    swa_variant='swa_hot' if 'array' in features else 'swa_base'
    swa=resident/swa_variant/'libhy4_swa512.so'
    r=read(args.resident_results)
    check_resident(r)
    for label,path,h,key in [('DSA_RESIDENT32',dsa,32,dsa_variant),('SWA_RESIDENT512',swa,64,swa_variant)]:
        digest=sha(path)
        libs=r['libraries'][str(h)]
        pin=libs.get(key,libs.get('live') if key=='swa_base' else None)
        require(pin==digest,'Resident mismatch')
        env[prefix+label+'_LIBRARY']=str(path)
        env[prefix+label+'_SHA256']=digest
    if 'array' in features:env[prefix+'RPC_ARRAY']='1'
    if 'dense29' in features:
        env[prefix+'DENSE_V2']='1'
        env[prefix+'DENSE_V2_CHECK']='1'
    if 'ep4_host' in features:
        require(args.engine_fraction is not None and 0.0 < args.engine_fraction < 1.0,
                'For EP4 pinned tables, set --engine-fraction explicitly for the local hardware')
        require(not args.dsa_hot, 'Pinned table experiments select the DSA kernel via their base variant')
        env[prefix+'EP4_PINNED_ENGRAM']='1'
        idx=argv.index('--gpu-memory-utilization')+1
        require(argv[idx]=='0.86','Unexpected base GPU utilization')
        argv[idx]=str(args.engine_fraction)
    else:
        require(args.engine_fraction is None, '--engine-fraction requires EP4 pinned tables')
    if 'swa30' in features:
        env[prefix+'STEP_WINDOW']='sample'
    if args.variant in GATE_MODES:
        env[prefix+'SWA_GATE30']=GATE_MODES[args.variant]
    if 'gate29' in features:
        env[prefix+'GATE29']='1'
        env[prefix+'GATE29_CHECK']='1'
    if 'fwht29' in features:
        env[prefix+'FWHT_TUNED']='1'
        env[prefix+'FWHT_EXTRA29']='1'
    if 'ihc29' in features:env[prefix+'IHC_STAGE29']='1'
    if 'skip_meta' in features:env[prefix+'SKIP_DENSE_META']='1'
    if 'shared' in features or 'async_shared' in features:env[prefix+'DSA_SHARED_PREFIX']='1'
    table=HERE/'data'/('qv.csv' if args.variant=='rpc' else 'value.csv')
    if 'async50' in features:
        configure_async(argv, env)
        table=HERE/'data/value_async.csv'
    if args.variant in ('mix81','mix89','fit24','int24','combo34','t34','matched','combo_matched'):
        env[prefix+'ROUTE28']='1'
        env['HY4_LINEAR_CHUNKS']='1'
        table=HERE/'data'/('qv81.csv' if args.variant=='mix81' else 'qv89.csv')
    if args.variant in ('fit24','int24','combo34','t34','matched','combo_matched'):
        env[prefix+'IHC_CROSS']='1'
        env['HCU_FLASH_P_GATE_QUANT']='0'
        table=HERE/'data/qv_fit24.csv'
    if args.variant in ('combo34','t34','combo_matched'):
        env[prefix+'ROUTER_BF16X3']='1'
    if args.variant in ('int24','combo34','t34','matched','combo_matched'):
        files={'int8_matched.txt':'6d718fd4888e00438b688b77714b02b174d1e939b448dce56c9732a492b01436',
               'int8_fit24.txt':'c6227754be87ceea6f849161ac811930e44d4d50d7ed2b9849775a3e5ed6f883',
               'int8_t34.txt':'725012838179a978bed0fbee1eda7fc10e7095af3aeeea59ca91a69d36c52106'}
        tune=HERE/'data'/{'t34':'int8_t34.txt','matched':'int8_matched.txt',
                            'combo_matched':'int8_matched.txt'}.get(args.variant,'int8_fit24.txt')
        require(sha(tune)==files[tune.name], 'INT8 tuning table mismatch')
        env['HIPBLASLT_TUNING_OVERRIDE_FILE']=str(tune)
    expected = {'qv_fit24.csv':'f4ab3458d8dff17a6b1f5b86cebd03755200bad943ed5123f778e58f9f37ab30',
                'qv81.csv':'75a126d5ebe99d5f5b649450ec2ea2429fd4fe9ace9ee20dc3ec5c2e2bb728a4',
                'qv89.csv':'76d9507a40737b551000f354207db0d9cba1d2f3f49dc0458f1ce1016c7e6e16',
                'value_async.csv':'c17ac99a8ee7dae069f8dab55d0d70a545777da89e3d468c75bbd73f3cfdfa9b',
                'qv.csv':'d93289acdd7282f28fd54a18811d7642b4edc177b0e093d9b62a9109989f0570',
                'value.csv':'c54acc868a90af1ff3eae046d7782b01bc854c8896d5b8ea115220439beec966'}
    require(sha(table)==expected[table.name], 'BMM table mismatch')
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
    w.mkdir(parents=True,mode=0o700)
    generator=REPO/'experiments/hy4_flash_share_20261212/prepare_dynamic_indexpool.py'
    runpy.run_path(str(generator))['build_overlay'](adapter,overlay)
    for name,digest in INDEX.items():
        require(sha(overlay/'hcu_adapter/kernels'/name)==digest,'Dynamic indexer mismatch')
    if args.p_trial:
        from optional29.stage import stage
        src, trial_env = stage(src, w/'trial_src', args.variant, args.p_trial)
        env.update(trial_env)
    roots=[overlay,src,encoder,adapter.parent]
    env['PYTHONPATH']=os.pathsep.join(map(str,roots))
    for name in ('cc','tmp','config'):(w/name).mkdir()
    # Multiprocessing appends socket names. Keep them under the system limit.
    if len(os.fsencode(env['TMPDIR']))>48 and args.start:
        env['TMPDIR']=tempfile.mkdtemp(prefix='hy4p4-',dir='/tmp')
    (w/'config/config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    (w/'launch.json').write_text(json.dumps(dict(argv=argv,env=env,variant=args.variant,dsa=dsa_variant,
        table_sha256=sha(table)),indent=2))
    return argv,env,w

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=VARIANTS,default='rpc')
    for name in ('src','model','tokenizer','run','mqa','mls','resident','resident-results'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--p-trial', choices=('head','head-engram','head-indexpool','indexpool'),
                   help='Patch a separate copy of an already verified producer')
    p.add_argument('--devices',required=True)
    p.add_argument('--host',default='127.0.0.1')
    p.add_argument('--port',type=int,default=29420)
    p.add_argument('--address',required=True)
    p.add_argument('--interface',required=True)
    p.add_argument('--dsa-hot',action='store_true',help="Opt in to the separately tested H32 candidate")
    p.add_argument('--engine-fraction',type=float,
                   help='Explicit vLLM memory fraction for pinned EP4 host tables')
    p.add_argument('--precompile',action='store_true',
                   help='Compile Triton tail shapes on CPU into this new run directory')
    p.add_argument('--start',action='store_true')
    args=p.parse_args()
    argv,env,w=materialize(args)
    print('Prepared',w/'launch.json',flush=True)
    if args.precompile:
        # CPU-only compiler subprocess. Do not import torch into this launcher.
        proc_env = dict(os.environ, HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
                        CUDA_VISIBLE_DEVICES='')
        subprocess.run([sys.executable, '-S', '-B', str(HERE/'triton'/('warm52.py' if 'async50' in OVERLAYS[args.variant] else 'warm29.py')),
                        str(w/'trial_src' if args.p_trial else args.src.resolve()), env['TRITON_CACHE_DIR'],
                        str(w/'precompile29.json')], check=True, env=proc_env)
    if not args.start:return
    for key in tuple(os.environ):
        if key.startswith(('HCU_HY4_FLASH_', 'HCU_FLASH_P_')):
            os.environ.pop(key, None)
    for key in ('HY4_P_EXPAND29','HY4_P_HEAD_WORKSPACE','HY4_P_ENGRAM_FUSE29',
                'HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16','HY4_FLASH_MAP_MODE','HY4_FLASH_MAP_SOURCE',
                'HY4_FLASH_MAP_SHA256','DG_W4A8_MLS_DECODE','HY4_ASYNC37','HY4_LINEAR_CHUNKS'):
        os.environ.pop(key,None)
    os.environ.update(env)
    os.chdir(w)
    os.execv(sys.executable,[sys.executable,'-B',str(HERE/'entry.py'),*argv[1:]])

if __name__=='__main__':main()
