"""Compare per-layer device intervals with separate offline routing calibration."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from overlap import SAMPLES, require, write


def calibration(folder):
    info=json.loads((folder/'placement.summary.json').read_bytes())
    require(info['role']=='p' and info['model_type']=='hy_v4_flash'
            and info['proposed_load_is_measured'] is False,'calibration identity')
    require(len(info['sources'])==16 and len(info['layers'])==41,'coverage')
    hist=np.zeros((41,512),dtype=np.int64)
    for rank,meta in enumerate(info['sources']):
        raw=(folder/'counts'/f'rank_{rank:02d}.json').read_bytes()
        require(hashlib.sha256(raw).hexdigest()==meta['sha256'],'counts digest')
        rec=json.loads(raw)
        require(rec['rank']==meta['rank']==rank and rec['role']=='p','rank')
        counts=np.array(rec['counts'])
        require(counts.shape==(41,512) and counts.dtype.kind in 'ui'
                and counts.min()>=0 and counts.sum()==meta['routes'],'routing counts')
        hist+=counts
    device=hist.reshape(41,16,32).sum(axis=2)
    for j,row in enumerate(info['layers']):
        require(row['layer']==j+1 and row['routes']==int(device[j].sum())>0
                and np.array_equal(device[j],row['identity_rank_load']),'identity load')
    return (info['plan_sha256'],device.max(axis=1)/device.mean(axis=1),
            hist.max(axis=1)/hist.mean(axis=1))


def rho(a,b):
    def ranks(x):
        # Midrank ties. Equal data should not be ordered by layer number.
        return (x[:,None] > x[None,:]).sum(axis=1)+.5*(x[:,None]==x[None,:]).sum(axis=1)
    return float(np.corrcoef(ranks(a),ranks(b))[0,1])


def vals(rows,key):
    return np.array([float(r[key]) for r in rows])


def measure(routes,measured,dst):
    cals={k:calibration(routes/k) for k in ('256k','1m')}
    with (dst/'calls.csv').open() as f:
        calls=list(csv.DictReader(f))
    require(len(calls)==len(SAMPLES)*205,'call count')
    detail, summary, pairs, launch, means=[],[],[],{},{}
    for name in SAMPLES:
        bucket = '256k' if '_256k_' in name else '1m'
        digest,card,expert=cals[bucket]
        order=card.argsort()
        cfg=json.loads((measured/name/'runtime.json').read_bytes())
        require(cfg['tag']+'_p'==name and cfg['model']=='Hy4-flash-Channel-INT4-w4a8'
                and cfg['ep'] and not cfg['dfly']
                and cfg['flags']['prefill-context-parallel-size']=='16'
                and cfg['flags']['moe-backend']=='deep_gemm_mega_moe','launch')
        is_map=name.startswith('trial_pmap')
        require(cfg['offline_eplb_sha256']==(digest if is_map else None),'map mismatch')
        launch[name]=cfg
        means[name]=[]
        for step in range(5):
            g=[x for x in calls if x['run']==name and int(x['step'])==step]
            require([int(x['call']) for x in g]==list(range(1,42)),'call order')
            common=vals(g,'common_ms')
            means[name].append(common)
            tags=dict(run=name,step=step,rows=int(g[0]['rows']),offline_map=int(is_map))
            for i,call in enumerate(g):
                detail.append(dict(**tags,call=i+1,calibration_original_card_peak=float(card[i]),
                                calibration_original_expert_peak=float(expert[i]),
                                common_ms=common[i].item(),mean_ms=float(call['mean_ms'])))
            summary.append(dict(**tags,original_card_rho=rho(card,common),
                                original_expert_rho=rho(expert,common),
                                original_least_skew_10_ms=float(common[order[:10]].mean()),
                                original_most_skew_10_ms=float(common[order[-10:]].mean()),
                                common_mean_ms=float(common.mean()),common_layer_cv=float(common.std()/common.mean()),
                                actual_rank_mean_ms=float(vals(g,'mean_ms').mean())))
    comparisons=[]
    for old,new in (SAMPLES[:2],SAMPLES[2:4]):
        for key in ('parallel_tokenizer','numa_requested','argv_sha256_except_eplb_and_run_dir',
                    'graph_buckets','engram','flags','gpus'):
            require(launch[old][key]==launch[new][key],key)
        with (measured.parent/'actual.csv').open() as f:
            source={(r['source'],int(r['concurrency'])):r for r in csv.DictReader(f) if r['kind']=='kit'}
        for c in range(1,9):
            a,b=source[old,c],source[new,c]
            require(a['profile']==b['profile'] and a['prefix_hit']==b['prefix_hit']
                    and a['submission_grade']==b['submission_grade']=='False','scope mismatch')
            comparisons.append(dict(bucket=a['profile'],control=old,mapped=new,concurrency=c,
                                    prefix_hit=float(a['prefix_hit']),before_rps=float(a['rps']),
                                    after_rps=float(b['rps']),change=float(b['rps'])/float(a['rps'])-1,
                                    before_ttft_ms=float(a['ttft_ms']),after_ttft_ms=float(b['ttft_ms']),
                                    submission_grade=False))
        def features(run):
            return [(c['step'],c['requests'],c['tokens'],c['rows']) for c in calls
                    if c['run']==run and c['call']=='1']
        if features(old)!=features(new):
            print('different steps, no matched-shape estimate',old,new)
            continue
        times=[np.mean(means[k],axis=0) for k in (old,new)]
        skew=cals['1m' if '_1m_' in old else '256k'][1]
        for i,(a,b) in enumerate(zip(*times)):
            pairs.append(dict(control=old,mapped=new,call=i+1,calibration_original_card_peak=float(skew[i]),
                              before_ms=float(a),after_ms=float(b),delta_ms=float(b-a),
                              drop_fraction=float(1-b/a)))
        print('shape-matched',old,features(old))
        print('common interval ms',times[0].mean(),times[1].mean(),
              'drop',1-times[1].mean()/times[0].mean(),'shorter',sum(times[1]<times[0]))
        print('rho of calibration peak vs reduction',rho(skew,times[0]-times[1]))
    write(dst/'kit_comparison.csv',comparisons)
    write(dst/'load_by_layer.csv',detail)
    write(dst/'load_by_step.csv',summary)
    if pairs:
        write(dst/'matched_calls.csv',pairs)


if __name__=='__main__':
    measure(*map(Path,sys.argv[1:]))
