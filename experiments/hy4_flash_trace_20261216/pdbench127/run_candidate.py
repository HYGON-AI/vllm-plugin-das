"""One post-baseline trial under the same exclusive controller lock. No live code swaps."""
import argparse
import hashlib
import json
from pathlib import Path
import signal

import controller as ct
from p_budget.policy import MATCHED

CHOICES={
   'dpair':('d','HCU_HY4_FLASH_DFLY_PAIR_NORM','1'),
   'precord':('p','HY4_FLASH_MAP_MODE','record'),
   'drecord':('d','HY4_FLASH_MAP_MODE','record'),
   'pmap':('p','HY4_FLASH_MAP_MODE','apply'),
   'pmapencode':('p','HY4_FLASH_MAP_MODE','apply'),
   'dmap':('d','HY4_FLASH_MAP_MODE','apply'),
   'pwide':('p','HY4_WIDE_P_GRAPH','1'),
   'pmlsencode':('p','HY4_PARALLEL_PROMPT','1'),
   'p19q32':('p','HY4_PARALLEL_PROMPT','1'),
   'p41q256':('p','HY4_PARALLEL_PROMPT','1'),
   'p65q256':('p','HY4_PARALLEL_PROMPT','1'),
   'pn1encode':('p','HY4_PARALLEL_PROMPT','1'),
   'pn1wideencode':('p','HY4_PARALLEL_PROMPT','1'),
   'pwideencode':('p','HY4_PARALLEL_PROMPT','1'),
   'pcompactencode':('p','HY4_PARALLEL_PROMPT','1'),
   'pencode':('p','HY4_PARALLEL_PROMPT','1'),
   'dencode':('d','HY4_PARALLEL_PROMPT','1'),
   'pfix':('p','HY4_P_STORAGE_FIX','1'),
   'dsegment':('d','HY4_SEGMENTED_PROMPT','1'),
   'psegment':('p','HY4_SEGMENTED_PROMPT','1'),
   'prender':('p','HY4_RENDER_THREADS','4'),
   'droute':('d','HY4_D_KEEP_AFFINITY','1'),
   'dretain':('d','HY4_D_PERIODIC_SWA','8192'),
   'dgraph':('d','HY4_D_GRAPH_TRIAL','1'),
   'drender':('d','HY4_RENDER_THREADS','4'),
   'ppacked':('p','HCU_HY4_FLASH_P_PACKED_IDS','1'),
   'pcompact':('p','HCU_HY4_FLASH_P_MQA','compact'),
   'ddpshm':('d','HCU_HY4_FLASH_DP_METADATA_SHM','1'),
   'dpacked':('d','HCU_HY4_FLASH_PACKED_TOKEN_IDS','1'),
   'dsplit':('d','HCU_HY4_FLASH_D_SPLIT66','1'),
}
PIN='5eb297653303930683f4d430ddf24cc816a1820b1fb26f198908746ac7756006'


FIX_PIN='03f7cde13ce859eb2422a352c0371247f51fb8d79226d42b0b589e968f599226'


COMBINED_PIN='798953e8cd81f27d6c638ffa8bf33baec624e218d6de40de56f6f8ba1ecaf954'


PAIR_PIN='1966131717d11fe2f0771fd007594819724b825989ff4aa826e33ea91f5255a5'


BUDGETS = ('p19q32','p41q256','p65q256')
TILED = {"ptoff":"p41off","ptmap":"p41map"}
INDEX = {"p4ioff":"p41off","p4imap":"p41map"}
GRAPH = {"p4goff":"p41off","p4gmap":"p41map"}
WARM = {"p4woff":"p41off","p4wmap":"p41map"}
KV = {"p4koff":"p41off","p4kmap":"p41map"}
CHUNKS = {"p4coff":"p41off","p4cmap":"p41map"}
LARGE = {"p4boff":"p65off","p4bmap":"p65map"}
REUSE = {"p4jmap":"p41map","p4rmap":"p41map","p4drmap":"p41map"}
FOUR = {**REUSE,"p4off":"p41off","p4map":"p41map",**INDEX,**GRAPH,**LARGE,**CHUNKS,**KV,**WARM,"p4qmap":"p41map","p4dmap":"p41map"}
MLS = ('pmlsencode', *BUDGETS, *MATCHED)
for trial in MATCHED:
    CHOICES[trial] = (('p','HY4_FLASH_MAP_MODE','apply') if trial.endswith('map')
                      else ('p','HY4_PARALLEL_PROMPT','1'))


for name, control in {**TILED,**FOUR}.items():
    CHOICES[name]=CHOICES[control]


def placement_pins():
    return json.loads(Path(__file__).with_name('p_budget').joinpath('map_pins.json').read_bytes())


def budget_pin(name):
    return json.loads(Path(__file__).with_name('p_budget').joinpath('pins.json').read_bytes())[name]


def inventory(fix=False,combined=False,placement=False,pair=False,local=False,mls=False,budget=False,matched=False,tiled=False,indexed=False,chunks=False,packed_kv=False,mqa=False,dg_mqa=False,index_step=False,join_pages=False):
    root=ct.N/'variants'/('attn_f610f2e2' if fix else 'trace2f183ee')
    pin=FIX_PIN if fix else PIN
    if combined:
        root=ct.N/'variants'/'p_trace_fix_20261217'
        pin=COMBINED_PIN
    if placement:
        root=ct.N/'variants'/'r0_f610f2e2_51a1d84'
        pin='5606446fde9b7f21ba1ef8b325d3a6262cd1f9cf11fc9122c34a03c0f8fce308'
    if pair:
        ct.require(not (fix or combined or placement), 'pair study must stay isolated')
        root=ct.N/'variants'/'dfly_pair_v1'
        pin=PAIR_PIN
    if local:
        ct.require(fix and not (pair or placement or combined),'N1 is a P-only trial')
        root=ct.N/'variants'/'p_n1_f610f2e2'
        pin='39f58e8440591a8723aa44d170909cbef4b1ce39f0d5e86e0799ec65534736dd'
    if mls:
        ct.require(local,'MLS requires the known NUMA configuration')
        root=ct.N/'variants'/'p_n1_ef0832'
        pin='15b7ae38a0b57e1072fd6c7b7219adbbae7480d4caed7e13756191d53a609f11'
    if budget:
        ct.require(mls,'budget study must use the pinned P16 MLS adapter')
        root=ct.N/'variants'/'p_budget_ef0832'
        pin=budget_pin('adapter')
    if matched:
        ct.require(mls and budget,'P16 matched R0 requires the same MLS budget setup')
        root=ct.N/'variants'/'p_budget_r0_ef0832'
        pin=placement_pins()['build']['adapter']
    if tiled:
        ct.require(matched and mls and budget,'tile test requires the matched setup')
        root=ct.N/'variants'/'p_tile64_ef0832'
        pin=Path(__file__).with_name('p_budget').joinpath('tile64.sha256').read_text().strip()
    if indexed:
        ct.require(matched and mls and budget and not tiled,'IndexPool requires matched 4-wave service')
        root=ct.N/'variants'/'p_idx_ef0832'
        pin=Path(__file__).with_name('p_budget').joinpath('index.sha256').read_text().strip()
    if chunks:
        ct.require(matched and mls and budget and not (tiled or indexed),'need a matched ID-staging control')
        root=ct.N/'variants'/'p_ch2_ef0832'
        pin=Path(__file__).with_name('p_budget').joinpath('chunks.sha256').read_text().strip()
    if mqa:
        ct.require(chunks and not packed_kv,'compact trial requires p4cmap')
        root=ct.N/'variants'/'p_q4_ef0832'
        pin=Path(__file__).with_name('p_budget').joinpath('mqa.sha256').read_text().strip()
    if dg_mqa:
        ct.require(matched and mls and budget and not (indexed or mqa or tiled or packed_kv),
                   'DeepGEMM MQA requires the matched control')
        bucket='1m' if chunks else '256k'
        root=ct.N/'variants'/f'p_dgmqa_{bucket}_ef0832_v2'
        pin=Path(__file__).with_name('p_budget').joinpath(f'dg_mqa_{bucket}.sha256').read_text().strip()
    if index_step:
        ct.require(matched and mls and budget and not (indexed or mqa or tiled or packed_kv),
                   'IndexPool reuse requires the matched control')
        trial = 'p4drmap' if dg_mqa else 'p4rmap'
        bucket = '1m' if chunks else '256k'
        root = ct.N/'variants'/f'{trial}_{bucket}_ef0832'
        pins = Path(__file__).with_name('p_budget')/'index_step_pins.json'
        pin = json.loads(pins.read_bytes())[trial][bucket]
    if join_pages:
        ct.require(index_step and dg_mqa, 'shared pages require DeepGEMM and step reuse')
        root = ct.N/'variants'/f'p4jmap_{bucket}_ef0832'
        pins = Path(__file__).with_name('p_budget')/'index_pages_pins.json'
        pin = json.loads(pins.read_bytes())[bucket]
    if packed_kv:
        ct.require(matched and mls and budget and not (tiled or indexed or chunks),'need matched KV reference')
        root=ct.N/'variants'/'p_kv_ef0832'
        pin=Path(__file__).with_name('p_budget').joinpath('kv.sha256').read_text().strip()
    src=root/'adapter_extension/src'
    files=root/'inventory.json'
    ct.require(hashlib.sha256(files.read_bytes()).hexdigest()==pin,'unknown adapter inventory')
    data=json.loads(files.read_text())
    for f,s in data.items():
        item=root/f
        expected=item
        if item == src/'triton_tmp_dir/minimax31_prefill_triton.py':
            expected=src/'hcu_vllm_das/parallel/minimax31_prefill_triton.py'
        ct.require(item.resolve()==expected and hashlib.sha256(item.read_bytes()).hexdigest()==s, f)
    if chunks:
        for item in src.rglob('*'):
            if item.is_file():
                ct.require(str(item.relative_to(root)) in data, 'unexpected binary in chunks trial')
    for item in src.rglob('*.py'):
        ct.require(str(item.relative_to(root)) in data, 'unreviewed extra python file')
    return src


def verified_prompt(path):
    src=ct.N/path
    known=json.loads(Path(__file__).with_name('prompt_sources.json').read_text())[path]
    live={str(f.relative_to(src)):hashlib.sha256(f.read_bytes()).hexdigest()
          for f in src.rglob('*') if f.is_file() and f.resolve()==f}
    entry=src/'vllm' if path=='encode_bin' else src/'bin/vllm'
    ct.require(src.resolve()==src and live==known and (entry.stat().st_mode & 0o111)
               and not any(f.is_symlink() for f in src.rglob('*')),'unexpected prompt stage')
    return src


def checked_stage(tag):
    for name, control in {**TILED,**FOUR}.items():
        if name not in GRAPH and tag.startswith('fix_'+name+'_'):
            return checked_stage(tag.replace('fix_'+name+'_','fix_'+control+'_',1))
    if tag.startswith('segment_dencode_'):
        return verified_prompt('dencode_stage')
    variants={'fix_pmlsencode_':'mls_stage', 'trial_precord_':'r0_stage','trial_drecord_':'r0_stage',
              'trial_pmap_':'r0_stage','trial_pmapencode_':'r0_stage','trial_dmap_':'r0_stage',
              'trial_pwide_':'pgraph_stage', 'segment_pwideencode_':'pgraph_stage',
              'segment_pn1wideencode_':'pgraph_stage',
              'segment_dsegment_':'dsegment_stage',
              'retention_dretain_':'retention_stage','graph_dgraph_':'graph_stage',
              'affinity_droute_':'affinity_stage','render_':'render_stage',
              'trial_pcompact_':'render_stage','segment_pcompactencode_':'render_stage'}
    variants.update({'fix_'+c+'_':c+'_stage' for c in BUDGETS})
    for trial, base in MATCHED.items():
        variants['fix_'+trial+'_']=(trial if trial.endswith('map') else base)+'_stage'
    variants.update({'fix_'+c+'_':c+'_stage' for c in GRAPH})
    key=next((stage for prefix,stage in variants.items() if tag.startswith(prefix)),None)
    if key is None:
        return ct.N / 'stage'
    stage = ct.N / key
    pins = (json.loads(Path(__file__).with_name('p_budget').joinpath('graph_pins.json').read_bytes())[key]
            if key in {c+'_stage' for c in GRAPH}
            else placement_pins()['build'][key] if key in ('p19map_stage','p41map_stage','p65map_stage')
            else budget_pin(key) if key in {c+'_stage' for c in BUDGETS}
            else json.loads(Path(__file__).with_name(key+'.json').read_text()))
    active = {str(f.relative_to(ct.N)):hashlib.sha256(f.read_bytes()).hexdigest()
              for f in stage.rglob('*') if f.is_file() and f.resolve()==f}
    ct.require(stage.resolve()==stage and active==pins and not any(f.is_symlink() for f in stage.rglob('*')),
               'unverified launch stage')
    return stage


def prompt_env():
    src=verified_prompt('encode_bin')
    return prefix_executable(src)


def segmented_env():
    src=ct.N/'segment_bin'
    pins = json.loads(Path(__file__).with_name('segment_bin.json').read_text())
    live = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in src.iterdir()
            if f.is_file() and f.resolve()==f}
    ct.require(src.resolve()==src and live==pins and len(list(src.iterdir()))==len(live),
               'Unreviewed parallel tokenizer')
    return prefix_executable(src)


def prefix_executable(src):
    # Preserve the original container PATH; prepend the isolated vllm executable.
    path=ct.subprocess.check_output([ct.DOCKER,'exec',ct.CID_NAME,'printenv','PATH'], text=True, timeout=10).strip()
    ct.require('/usr/local/bin' in path.split(':') and all(p.startswith('/') for p in path.split(':')),
               'Unknown container path')
    return {'PATH':str(src)+':'+path,'TOKENIZERS_PARALLELISM':'false'}


def large_control():
    # The 3072-row reference cannot qualify a 4608-row workspace.
    where = ct.HERE/'mls4wide'
    stamp = (where/'evidence').read_text().strip()
    ct.require(stamp.startswith('mls_check_') and stamp[10:].isdigit(), 'bad diagnostic name')
    path = ct.N/stamp
    ct.require(path.resolve()==path, 'unexpected probe directory')
    report=json.loads((path/'passed.json').read_bytes())
    meta=json.loads((path/'launch.json').read_bytes())
    pins=json.loads(Path(__file__).with_name('p_budget').joinpath('large_probe.json').read_bytes())
    ct.require(meta['hashes']==pins and meta['container']==ct.check_config(),'wrong 4608 probe')
    for name,expected in pins.items():
        for parent in (path,where):
            ct.require(hashlib.sha256((parent/name).read_bytes()).hexdigest()==expected,'probe changed')
    ct.require((path/'exit.txt').read_text().strip()=='0' and report['case']=='int8_4w'
               and report['capacity']==4608 and report['ranks']==16 and report['checks']==464
               and report['layout']['4608']['local_bytes']==7325133824 and report['transport']=='ipc'
               and report['performance_measured'] and 0<=report['worst_relative_l2']<.04
               and 'HSA_STATUS_ERROR' not in (path/'console.log').read_text(errors='replace'),
               'unqualified 4608-row dispatch')


def setup(choice,bucket):
    if choice in FOUR:
        if choice in LARGE:
            large_control()
        if choice in GRAPH and bucket!='256k':
            raise ValueError('P16 capture coverage for 1M has not been established')
        role,opts=setup(FOUR[choice],bucket)
        if choice in GRAPH:
            opts['HY4_WIDE_P_GRAPH']='1'
        if choice in KV:
            from p_budget.kv_exchange import qualify
            qualify(ct)
            source=inventory(fix=True,local=True,mls=True,budget=True,matched=True,packed_kv=True)
            opts['PYTHONPATH']=str(source)+':'+opts['PYTHONPATH'].split(':',1)[1]
            opts['HCU_HY4_FLASH_P_KV_GATHER_656']='1'
        if choice=='p4dmap' or choice in REUSE:
            if bucket not in ('256k','1m'):
                raise ValueError('unknown IndexPool profile')
            source=inventory(fix=True,local=True,mls=True,budget=True,matched=True,
                             chunks=bucket=='1m',dg_mqa=choice!='p4rmap',index_step=choice in REUSE,
                             join_pages=choice=='p4jmap')
            opts['PYTHONPATH']=str(source)+':'+opts['PYTHONPATH'].split(':',1)[1]
            if choice in REUSE:
                opts['HY4_P_INDEX_STEP']='1'
            if choice != 'p4rmap':
                opts['HY4_P_DG_MQA']='prefix'
            if bucket=='1m':
                opts['HCU_HY4_FLASH_P_PACKED_IDS']='chunks'
        if choice=='p4qmap':
            if bucket!='1m':
                raise ValueError('only the long PCP16 profile is qualified')
            source=inventory(fix=True,local=True,mls=True,budget=True,matched=True,chunks=True,mqa=True)
            opts['PYTHONPATH']=str(source)+':'+opts['PYTHONPATH'].split(':',1)[1]
            opts.update(HCU_HY4_FLASH_P_PACKED_IDS='chunks', HY4_COMPACT_TRIAL='1')
        if choice in CHUNKS:
            source=inventory(fix=True,local=True,mls=True,budget=True,matched=True,chunks=True)
            opts['PYTHONPATH']=str(source)+':'+opts['PYTHONPATH'].split(':',1)[1]
            opts['HCU_HY4_FLASH_P_PACKED_IDS']='chunks'
        if choice in INDEX:
            source=inventory(fix=True,local=True,mls=True,budget=True,matched=True,indexed=True)
            opts['PYTHONPATH']=str(source)+':'+opts['PYTHONPATH'].split(':',1)[1]
        opts.update(DG_W4A8_MLS_DECODE="4", DG_W4A8_MLS_DECODE_BF16="0")
        return role,opts
    if choice in TILED:
        role,opts=setup(TILED[choice],bucket)
        source=inventory(fix=True,local=True,mls=True,budget=True,matched=True,tiled=True)
        opts['PYTHONPATH']=str(source)+':'+opts['PYTHONPATH'].split(':',1)[1]
        opts['HCU_HY4_FLASH_MLS_TILE64']='1'
        return role,opts
    role,flag,value=CHOICES[choice]
    compact=choice in ('pcompact','pcompactencode')
    if compact and bucket!='1m':
        raise ValueError('compact is qualified only on long inputs')
    opts={'PYTHONDONTWRITEBYTECODE':'1',flag:value}
    if flag=='HY4_PARALLEL_PROMPT':
        if role=='p':
            opts.update(prompt_env())
        else:
            opts['TOKENIZERS_PARALLELISM']='false'
    elif flag=='HY4_SEGMENTED_PROMPT':
        if role=='p':
            opts.update(segmented_env())
        else:
            opts['TOKENIZERS_PARALLELISM']='false'
    elif choice=='dpair':
        opts['PYTHONPATH']=str(inventory(pair=True))+':/usr/local/lib/python3.12/site-packages:/usr/local/:'
    elif role=='d' and choice in ('ddpshm','dpacked','dsplit'):
        opts['PYTHONPATH']=str(inventory())+':/usr/local/lib/python3.12/site-packages:/usr/local/:'
    if choice in ('pwideencode','pn1wideencode'):
        opts['HY4_WIDE_P_GRAPH']='1'
    if role=='p':
        combined=compact or choice=='ppacked'
        if choice in MLS:
            source=inventory(fix=True,local=True,mls=True,
                             budget=choice in BUDGETS or choice in MATCHED,matched=choice in MATCHED)
            opts['HY4_P_N1']='1'
        elif choice in ('pn1encode','pn1wideencode'):
            source=inventory(fix=True,local=True)
            opts['HY4_P_N1']='1'
        else:
            source=inventory(fix=True,combined=combined)
        opts['PYTHONPATH']=str(source)+':/usr/local/lib/python3.12/site-packages:/usr/local/:'
        opts['HY4_P_STORAGE_FIX']='1'
    if compact:
        opts.update(HY4_COMPACT_TRIAL='1',HCU_HY4_FLASH_P_MQA='compact')
    if role=='d':
        opts.update(HY4_D_BUDGET='128',HY4_D_ROUTE='1')
    if choice=='pmapencode' or (choice in MATCHED and flag=='HY4_FLASH_MAP_MODE'):
        opts.update(prompt_env(),HY4_PARALLEL_PROMPT='1')
    if flag=='HY4_FLASH_MAP_MODE':
        routes=ct.N/('trial_'+role+'record_'+bucket)/role/'routes'
        opts['HY4_FLASH_MAP_SOURCE']=str(routes)
        if choice not in MATCHED:
            opts['PYTHONPATH']=str(inventory(placement=True))+':/usr/local/lib/python3.12/site-packages:/usr/local/:'
        if value=='apply':
            evidence=json.loads((routes.parent/'calibration_only/evidence.json').read_text())
            ct.require(evidence['role']==role and evidence['bucket']==bucket and evidence['calibration_only']
                       and evidence['plan']['changed_layers']>0, 'no usable placement')
            opts['HY4_FLASH_MAP_SHA256']=evidence['plan']['sha256']
            if choice in MATCHED:
                ct.require(routes.resolve()==routes and (routes/'placement.json').resolve()==routes/'placement.json'
                           and opts['HY4_FLASH_MAP_SHA256']==placement_pins()['maps'][bucket],
                           'unexpected P16 map for this bucket')
            ct.require(hashlib.sha256((routes/'placement.json').read_bytes()).hexdigest()==opts['HY4_FLASH_MAP_SHA256'],
                       'calibration map changed')
    return role,opts


def tag_for(choice,bucket,attempt=1):
    """Resuming an interrupted measurement never reuses a run directory."""
    role,flag,_=CHOICES[choice]
    ct.require(bucket in ('256k','1m') and type(attempt) is int and attempt>=1,'invalid trial')
    if flag=='HY4_FLASH_MAP_MODE':
        ct.require(attempt==1, 'maps have a single, fixed provenance')
    prefix={'HY4_SEGMENTED_PROMPT':'segment_', 'HY4_PARALLEL_PROMPT':'segment_',
            'HY4_RENDER_THREADS':'render_', 'HY4_D_KEEP_AFFINITY':'affinity_',
            'HY4_D_PERIODIC_SWA':'retention_', 'HY4_D_GRAPH_TRIAL':'graph_',
            'HY4_P_STORAGE_FIX':'fix_'}.get(flag,'trial_')
    if choice in MLS or choice in TILED or choice in FOUR:
        prefix='fix_'
    return prefix+choice+'_'+bucket+('' if attempt==1 else '_r'+str(attempt))


def check_prior(choice,bucket,attempt):
    role=CHOICES[choice][0]
    tag=tag_for(choice,bucket,attempt)
    ct.require(not (ct.N/tag).exists(), 'trial already exists')
    if attempt>1:
        previous=ct.N/tag_for(choice,bucket,attempt-1)
        state=json.loads((previous/role/'status.json').read_text())
        ct.require(state.get('phase')=='released','previous role is still running')
        ct.require(not state.get('results',{}).get(bucket,{}).get('complete'),
                   'do not silently replace a completed run')
        ct.require(not (previous/('kit_'+bucket)/'out'/(role+'_only')/'result.json').exists(),
                   'previous result requires review')
    return tag


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('choice',choices=CHOICES)
    parser.add_argument('bucket',choices=['256k','1m'])
    parser.add_argument('--start',action='store_true')
    parser.add_argument('--attempt',type=int,default=1)
    args=parser.parse_args()
    if args.start:
        ct.checkpoint()
    ct.check_config()
    tag=check_prior(args.choice,args.bucket,args.attempt)
    role,opts=setup(args.choice,args.bucket)
    checked_stage(tag)
    ct.say('Candidate',tag,opts)
    if not args.start: return
    signal.signal(signal.SIGTERM,ct.cancel_session)
    signal.signal(signal.SIGINT,ct.cancel_session)
    ct.checkpoint()
    ref=ct.N/('base'+args.bucket)/role/'progress.json'
    if args.choice=='pfix' and args.bucket=='256k':
        ct.require(ref.is_file() and not json.loads(ref.read_text())['results'][args.bucket]['complete'],
                   'expected the failed first scan')
        ct.require('KERNEL VMFault' in (ref.parent/'services/p16/server.log').read_text(errors='ignore'),
                   'unexpected failure')
    else:
        if role=='p' and args.bucket=='256k':
            ref=ct.N/'fix_pfix_256k/p/progress.json'
        ct.require(json.loads(ref.read_text())['results'][args.bucket]['complete'],'no baseline')
    with (ct.HERE/'kit.lock').open('a') as lock:
        ct.fcntl.flock(lock,ct.fcntl.LOCK_EX|ct.fcntl.LOCK_NB)
        ct.checkpoint()
        check_prior(args.choice,args.bucket,args.attempt)
        ct.run_role(tag,role,[args.bucket],opts,True)


if __name__=='__main__':
    main()
