"""Prepare or qualify the P16 packed cache candidate, preserving the reference tree."""
from pathlib import Path
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
from statistics import median
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
SUB=Path('adapter_extension/src/hcu_vllm_das/models/hy_v4_flash')
VARIANT=Path('variants/p_kv_ef0832')
EVIDENCE=HERE/'kv16_evidence'
SHAPES=[1,3,63,64,65,296,1184,1190,2224,2562,3072,4098,4608]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(valid):
    if not valid:
        raise ValueError('KV probe inventory, placement or result mismatch')


def build(lab,plugin):
    from prepare import inventory
    base=lab/'variants/p_budget_r0_ef0832'
    trial=lab/VARIANT
    pin=json.loads((HERE/'map_pins.json').read_bytes())['build']['adapter']
    need(base.resolve()==base and trial.resolve()==trial and not trial.exists()
         and digest(base/'inventory.json')==pin)
    files=json.loads((base/'inventory.json').read_bytes())
    need(inventory(base,base/'adapter_extension/src')==files)
    update={str(SUB/n) for n in ('attention.py','pcp_kv_exchange.py')}
    for f in update:
        need((plugin/f).resolve()==plugin/f)
        files[f]=digest(plugin/f)
    raw=(json.dumps(files,sort_keys=True,indent=2)+'\n').encode()
    need(hashlib.sha256(raw).hexdigest()==(HERE/'kv.sha256').read_text().strip())
    trial.mkdir(mode=0o700)
    for name in files:
        dest=trial/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile((plugin if name in update else base)/name,dest,follow_symlinks=False)
    need(inventory(trial,trial/'adapter_extension/src')==files)
    (trial/'inventory.json').write_bytes(raw)


def sources(root):
    module=root/VARIANT/SUB
    return [HERE/'kv_probe.py',module/'pcp_kv_exchange.py',module/'fp8_ds_mla_cache.py']


def collect(path):
    all_data=[]
    for rank in range(16):
        data=[json.loads(x) for x in (path/f'kv_{rank:02d}.jsonl').read_text().splitlines()]
        need([row['rows'] for row in data]==SHAPES)
        need(all(r['rank']==rank and r['byte_exact'] is True and r['page_pitch']==(3 if i%2==0 else 1)
                 for i,r in enumerate(data)))
        all_data.append(data)
    result={}
    for i,n in enumerate(SHAPES):
        if n<296:
            continue
        ms={}
        for key in ('original','packed'):
            times=[rank[i][key] for rank in all_data]
            need(all(len(t)==5 and all(math.isfinite(x) and 0<x<1000 for x in t) for t in times))
            ms[key]=median(max(t) for t in zip(*times))
        result[str(n)]=ms
    return dict(byte_exact_checks=len(SHAPES)*16,max_rank_median_ms=result)


def qualify(ct,folder=None):
    if folder is None:
        stamp=EVIDENCE.read_text().strip()
        need(stamp.startswith('kv16_check_') and stamp.removeprefix('kv16_check_').isdigit())
        folder=ct.N/stamp
    need(folder.parent==ct.N and folder.resolve()==folder)
    meta=json.loads((folder/'launch.json').read_bytes())
    need(meta['container']==ct.check_config())
    for source in sources(ct.N):
        need(digest(source)==meta['hashes'][source.name]==digest(folder/source.name))
    need((folder/'exit.txt').read_text().strip()=='0' and
         'HSA_STATUS_ERROR' not in (folder/'console.log').read_text(errors='replace'))
    report=collect(folder)
    if EVIDENCE.is_file():
        need(report==json.loads((folder/'passed.json').read_bytes()))
    return report


def execute():
    sys.path.insert(0,str(HERE.parent))
    import controller as ct
    import run_candidate as rc
    ct.checkpoint()
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        need(not EVIDENCE.exists() and not EVIDENCE.is_symlink())
        cid=ct.check_config()
        rc.inventory(fix=True,local=True,mls=True,budget=True,matched=True,packed_kv=True)
        need(ct.now()>=dt.datetime(2026,12,18,0,30,tzinfo=ct.TZ))
        tag='kv16_check_'+str(time.time_ns())
        for i in range(2):
            if i:
                time.sleep(3)
            ct.checkpoint()
            need(ct.scan(tag+'_'+str(i))[0])
        dst=ct.N/tag
        dst.mkdir(mode=0o700)
        src=sources(ct.N)
        for f in src:
            shutil.copyfile(f,dst/f.name)
        opt=['PYTHONDONTWRITEBYTECODE=1','HIP_VISIBLE_DEVICES='+','.join(map(str,range(16))),
             'OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','TRITON_CACHE_DIR='+str(dst/'triton'),
             'TORCHINDUCTOR_CACHE_DIR='+str(dst/'inductor'),'HF_HUB_OFFLINE=1']
        cmd=[ct.DOCKER,'exec','-w',str(dst),*[v for o in opt for v in ('-e',o)],cid,'timeout','-k','15','300',
             'python3','-Bu','-m','torch.distributed.run','--standalone','--nnodes=1','--max-restarts=0',
             '--nproc-per-node=16',str(dst/'kv_probe.py'),'device',str(dst)]
        meta=dict(container=cid,hashes={f.name:digest(f) for f in src},command=cmd)
        (dst/'launch.json').write_text(json.dumps(meta,indent=2))
        ct.say('P16 packed KV diagnostic',dst)
        ct.checkpoint()
        with (dst/'console.log').open('xb') as log:
            proc=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        (dst/'exit.txt').write_text(str(proc.returncode)+'\n')
        proc.check_returncode()
        report=qualify(ct,dst)
        (dst/'passed.json').write_text(json.dumps(report,indent=2)+'\n')
        with EVIDENCE.open('x') as f:
            f.write(tag+'\n')
        print(report)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--build',type=Path,nargs=2)
    group.add_argument('--device',action='store_true')
    args=cli.parse_args()
    if args.device:
        execute()
    else:
        build(*args.build)
