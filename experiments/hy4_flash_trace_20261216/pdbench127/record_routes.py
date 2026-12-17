"""Calibration only, in a separate cold instance. Never emit kit results."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.request import build_opener, ProxyHandler

ROOT=Path('/model_copy/chenhw5_hy4_night_20261216')
ADAPTER=ROOT/'variants/r0_f610f2e2_51a1d84/adapter_extension/src/hcu_vllm_das/models/hy_v4_flash'
RANKS=set(range(16))


def check(flag, message):
    if not flag:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def load(name, file):
    spec=importlib.util.spec_from_file_location(name,file)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def barrier(path, role, part, timeout=90):
    files=[path/part/f'rank_{rank:02d}.json' for rank in sorted(RANKS)]
    start=time.monotonic()
    while not all(f.is_file() for f in files):
        check(not (path/'errors').exists(), 'recording error')
        if time.monotonic()-start>timeout:
            raise TimeoutError(f'{part}: missing ranks {[i for i, f in enumerate(files) if not f.is_file()]}')
        time.sleep(.4)
    records=[read(f) for f in files]
    for i,d in enumerate(records):
        check(d['rank']==i and d.get('role',role)==role,'bad rank or role')
    return records


def produce(folder,role):
    stats=barrier(folder,role,'counts')
    padding=barrier(folder,role,'padding')
    check(all(len(s['slots'])==41 and min(s['slots'])>=0 for s in padding),'bad padding')
    tools=load('calibrate',ADAPTER/'flash_static_calibration.py')
    counts,_=tools._merge_counts(sorted((folder/'counts').glob('*.json')),role)
    totals=[sum(row) for row in counts]
    check(len(set(totals))==1 and totals[0]>0 and totals[0]%16==0,'different live top-k counts')
    check(all(sum(sum(layer) for layer in r['counts'])>0 for r in stats),'inactive rank during calibration')
    summary=tools.calibrate(folder/'counts',role,folder/'placement.json')
    check(summary['routes']==sum(totals),'unexpected route count')
    verify=load('verify',ADAPTER/'flash_static.py')
    mapping=verify._read_map(str(folder/'placement.json'),summary['sha256'],role)
    check(sorted(mapping)==list(range(1,42)) and all(sorted(row)==list(range(512))
          for row in mapping.values()),'non-permutation')
    return summary


def idle(url):
    client=build_opener(ProxyHandler({}))
    with client.open(url+'/metrics',timeout=10) as resp:
        lines=resp.read().decode().splitlines()
    for key in ['num_requests_running','num_requests_waiting']:
        rows=[float(x.split()[-1]) for x in lines if x.startswith('vllm:'+key+'{')]
        check(rows and max(rows)==0, 'missing gauge or active requests: '+key)


def main(role,bucket,run):
    check(role in ('p','d') and bucket in ('256k','1m'),'bad role/profile')
    expected=ROOT/f'trial_{role}record_{bucket}'/role
    check(run==expected==run.resolve() and os.environ['N']==str(ROOT),'bad directory')
    check(not (ROOT/'STOP').exists(),'stop')
    state=read(run/'state.json')
    check(state['role']==role and state['phase']=='service_starting','service state not available')
    folder=run/'routes'
    cmd=state['argv']
    opts=json.loads(cmd[cmd.index('--additional-config')+1])['hy4_flash_static_eplb']
    check(opts==dict(role=role,record_dir=str(folder)) and folder.resolve()==folder and not any(folder.iterdir()),
          'expected an empty recording folder')
    url='http://127.0.0.1:'+str(state['http_port'])
    kit=load('pdbench',os.environ['KIT'])
    kit.select_profile('hy4-flash-'+bucket)
    data=ROOT/'prep'/bucket/'datasets'
    target=SimpleNamespace(base_url=url,model_path=str(ROOT/'ref_tokenizer'),served_model_name='hy4-flash-int4-w4a8')
    diag=run/'calibration_only'
    diag.mkdir()
    def invoke(dataset,c,length,n,warm,tag):
        check(not (ROOT/'STOP').exists(),'stop')
        command=kit.client_cmd(target,str(dataset),c,length,n,warm,str(diag),tag,'ttft,e2el')
        with (diag/(tag+'.log')).open('x') as stream:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
        result=read(diag/(tag+'.json'))
        check(result['completed']==n and result['failed']==0,'incomplete calibration')
        idle(url)
        return dict(file=dataset.name,sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                    requests=n,warmup=warm,concurrency=c,length=length)
    idle(url)
    if role=='p':
        ds=data/kit.P_FILE_REP.format(c=8,rep=3)
        seed=invoke(data/kit.P_FILE_REP.format(c=4,rep=3),4,1,8,2,'prime')
        setup=(ds,8,1,80,10)
    else:
        ds=data/kit.D_FILE
        seed=invoke(ds,16,1,80,2,'prime')
        setup=(ds,16,kit.PROTO['d_output_len'],80,2)
    (folder/'begin').touch(exist_ok=False)
    barrier(folder,role,'ready')
    replay=invoke(*setup,'route_sample')
    (folder/'end').touch(exist_ok=False)
    result=produce(folder,role)
    meta=dict(role=role,bucket=bucket,calibration_only=True,prime=seed,sample=replay,plan=result)
    with (diag/'evidence.json').open('x') as stream:
        json.dump(meta,stream,indent=2)
    print(json.dumps(meta),flush=True)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
