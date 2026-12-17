"""Exercise the original customer's aggregators on saved results, without an endpoint."""
from pathlib import Path
import json
import os
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import extend_p as ep


def check(bucket,reference,tag):
    k,_=ep.load(bucket)
    # Ensure every exploratory tier is separate from the kit sweep.
    seen={(4000000+c*1000+100000*(r-1)+q)%5900 for c in range(1,9) for r in (1,2,3)
          if r<=2 or c==8 for q in range(1,101)}
    for c,r,n,o in ep.plan(bucket):
        assert c>8 and n>=10*c and r in (1,2)
        offsets={x%5900 for x in range(o+1,o+n+21)}
        assert not (seen&offsets)
        seen.update(offsets)
    src=ep.ROOT/reference/('kit_'+bucket)/'out/p_only'
    tpl=ep.read(src/'c8_r1.json')
    met=src/'server_metrics'
    with tempfile.TemporaryDirectory() as base:
        root=Path(base)
        folder=root/tag
        work=folder/('kit_'+bucket)/'out/p_only'
        work.mkdir(parents=True)
        (work/'result.json').write_bytes((src/'result.json').read_bytes())
        (folder/'p/trace_check').mkdir(parents=True)
        ep.write(folder/'p/trace_check/trace_report.json',dict(n=16))
        ep.write(folder/'p/prompt_activation.json',dict(verified=True))
        (root/bucket).mkdir()
        for c,r,n,o in ep.plan(bucket):
            name=ep.dataset(bucket,c,r).with_suffix('.meta.json').name
            ep.write(root/bucket/name,dict(sha256='test'))
        def snapshot(_url,names,dest):
            first='before' if '_before.txt' in dest else 'after'
            sample=(met/f'c8_r1_{first}.txt').read_text()
            return k.parse_metrics_text(sample,names),sample
        def client(a,ds,c,length,n,warm,dest,name,pct):
            cmd=k.client_cmd(a,ds,c,length,n,warm,dest,name,pct)
            assert cmd[cmd.index('--max-concurrency')+1]==str(c)
            assert cmd[cmd.index('--request-rate')+1]=='inf'
            assert length==1 and warm==10
            (Path(dest)/(name+'.log')).write_text('num_warmups=10')
            return dict(tpl,completed=n,total_output_tokens=n,failed=0,
                        total_input_tokens=n*k.PROTO['input_mean'],
                        mean_ttft_ms=7200 if c>=ep.PLANS[bucket][1] else 5000)
        with patch.multiple(ep,ROOT=root,DATA=root,validate=lambda *_:None,load=lambda b:(k,None)), \
                patch.multiple(k,scrape_snapshot=snapshot,bench=client):
            ep.execute(bucket,tag)
            result=ep.read(folder/'p/extra_p/extended.json')
            assert not result['submission_grade'] and len(result['measurements'])==6
            assert [t['mean_below_7s'] for t in result['tiers']]==[True,False,False]
            assert [t['runs'] for t in result['tiers']]==[2]*3
    print('offline unit tests passed',bucket)


if __name__=='__main__':
    check('1m','segment_pencode_1m','trial_pmapencode_1m')
    check('256k','segment_pencode_256k','segment_pn1encode_256k')
