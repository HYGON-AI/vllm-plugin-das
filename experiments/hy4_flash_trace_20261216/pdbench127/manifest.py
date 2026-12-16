"""Write honest per-run metadata from the actual W4A8 server, for upstream pdbench."""
import json
import os
import re
import shlex
import sys
from pathlib import Path
import yaml

N=Path(os.environ['N'])
bucket,role,experiment,work,instance=sys.argv[1:]
work=Path(work)
path=Path(instance)
state=json.loads((path/'state.json').read_text())
assert state['phase']=='service_starting' and state['role']==role
source=N/'prep'/bucket
cfg=yaml.safe_load((source/'run.yaml').read_text())
manifest=yaml.safe_load((source/'vendor_manifest.yaml').read_text())
assert cfg['model_path']==str(N/'ref_tokenizer') and cfg['repeat']>=2
assert cfg['profile']=='hy4-flash-'+bucket and cfg['served_model_name']=='hy4-flash-int4-w4a8'
assert state['http_port']==int(cfg['endpoints'][role].split(':')[-1])
if not (work/'datasets').exists():
    (work/'datasets').symlink_to(source/'datasets',target_is_directory=True)
assert (work/'datasets').resolve()==source/'datasets'
def plan(key):
    if key==role:
        return state['argv']
    other=path.parent/key/'state.json'
    if other.is_file():
        return json.loads(other.read_text())['argv']
    dst=path.parent/key
    if key=='d':
        dst=dst/'local_d'
    return [v.replace('@INSTANCE@',str(dst)).replace('@CC@',str(path.parent/key/'cc')) for v in json.loads((N/('checked_'+key+'.json')).read_text())]
p,d=plan('p'),plan('d')
def arg(cmd,k):
    return cmd[cmd.index('--'+k)+1]
for argv in [p,d]:
    assert argv[2]=='/model_copy/Hy4-flash-Channel-INT4-w4a8'
    assert arg(argv,'tensor-parallel-size')=='1' and arg(argv,'max-model-len')=='327680'
    assert arg(argv,'tokenizer')==str(N/'ref_tokenizer') and '--enable-prefix-caching' in argv
    assert arg(argv,'kv-cache-dtype')=='fp8_ds_mla'
assert arg(p,'prefill-context-parallel-size')=='16' and arg(d,'data-parallel-size')=='16'
assert arg(p,'moe-backend')=='deep_gemm_mega_moe'
spec=json.loads(arg(d,'speculative-config'))
assert spec['method']=='dfly' and spec['num_speculative_tokens']==5 and spec['synthetic_acceptance_length']==4.5
def cold_status():
    record=path/'cold.json'
    if not record.is_file():
        return False
    meta=json.loads(record.read_text())
    compile_root=json.loads(arg(state['argv'],'compilation-config'))['cache_dir']
    assert meta['role']==role and meta['cache']==str(path/'cc')
    assert meta['compile']==compile_root and path/'cc' in Path(compile_root).parents
    assert all(path/'cc' in Path(child).parents for child in meta['env'].values())
    if meta['preexisting_files']:
        return False
    previous=work/('cold-'+role+'.json')
    if previous.exists():
        assert json.loads(previous.read_text()) == meta
        return True
    with previous.open('x') as f:
        json.dump(meta,f,indent=2)
    return True
cold=cold_status()
hardware=json.loads((N/'hardware.json').read_text())
manifest.update(hardware=hardware['host'],image=dict(ref=hardware['image']),run_id='hy4w4a8-'+experiment+'-'+bucket,
  precision=dict(weights='int4_w4a8',kv_cache='fp8_ds_mla',rationale='Team-provided Channel INT4 W4A8 weights are the specific deployment under study. The FP8 checkpoint is not evaluated. The public tokenizer is used on both sides.'),
  engine=dict(vllm_version=hardware['server'], fork='HYGON-AI/vllm-plugin-das local f23d076 '+('with isolated 2f183ee adapter ' if experiment.startswith('trial_') else '')+experiment, deviations=[
    'Internal engineering run. DFly5 synthetic acceptance length 4.5, no accuracy claim.',
    'Team weights and independent local endpoints with connector roles retained for device backend selection. No remote KV requests.',
    '16 physical cards per role. TP1, P PCP16 EP16 and D DP16 EP16. serve.tp is the actual card denominator.',
    'The isolated 0.24.0 client uses the built-in CPU platform via a platform selection plugin on a non-CUDA host. Original kit and request bodies.',
    'D full-prompt affinity in local API process, native fallback. Per-role argv and runtime switches saved with the run.']),
  attest=dict(cold_compile_cache_cleared=cold,exclusive_machine=experiment!='offline'))
manifest['serve'].update(p_cmd=shlex.join(p),d_cmd=shlex.join(d),tp=16,max_model_len=327680,
    gpu_mem_util={side:float(arg(cmd,'gpu-memory-utilization')) for side,cmd in [('p',p),('d',d)]},
    prefix_caching=True,mtp_tokens=5,chunked_prefill=True,cudagraph='P and D differentiated, see commands',
    other_optimizations=['internal experiment '+experiment,'P MegaMoE','D native DeepEP LL','new per-profile compile roots' if cold else 'cache unverified','DFly synthetic target 70%'])
manifest['endpoints']=dict(cfg['endpoints'],hit_rate_source='metrics')
for k,obj in [('run',cfg),('vendor_manifest',manifest)]:
    dest=work/(k+'.yaml')
    if dest.exists() and k=='vendor_manifest':
        old=yaml.safe_load(dest.read_text())
        if old['serve'][role+'_cmd']!=manifest['serve'][role+'_cmd']:
            raise RuntimeError("Active command differs from earlier manifest")
        if old!=obj:
            raise RuntimeError('Manifest mismatch between role checks')
        continue
    dest.write_text(yaml.safe_dump(obj,allow_unicode=True,sort_keys=False))
