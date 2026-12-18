"""Measure staged text MRoPE intervals before the first Engram exchange."""
import csv
import gzip
import json
from pathlib import Path
import re
import statistics
import sys


def check(ok, message):
    if not ok:
        raise ValueError(message)


def analyze(path, bucket):
    with gzip.open(path) as f:
        root=json.load(f)
    rank=int(re.search(r'_rank(\d+)\.',path.name)[1])
    events=root['traceEvents']
    steps=sorted([e for e in events if e.get('cat')=='user_annotation'
                  and e['name'].startswith('execute_context_')
                  and not e['name'].startswith('execute_context_0(')],key=lambda e:e['ts'])
    runtime={e['args']['correlation']:e for e in events
             if e.get('cat')=='cuda_runtime' and 'correlation' in e.get('args',{})}
    writes=[(runtime[e['args']['correlation']],e) for e in events
            if e.get('cat')=='kernel' and e['name']=='_apply_write_kernel']
    def cpu_events(op):
        return sorted([e for e in events if e.get('cat')=='cpu_op' and e['name']==op],key=lambda e:e['ts'])
    hashes=cpu_events('vllm::hcu_hyv4_flash_engram_hashes')
    slices=cpu_events('aten::slice')
    lifts=cpu_events('aten::lift_fresh')
    combines=[runtime[e['args']['correlation']] for e in events
              if e.get('cat')=='kernel' and e['name']=='_combine_sampled_and_draft_tokens_kernel']
    check(len(hashes)==len(steps) and len(steps) in (4,5), (path,len(hashes),len(steps)))
    parsed=[]
    for step,(ctx,anchor) in enumerate(zip(steps,hashes)):
        start,end,tid=ctx['ts'],anchor['ts'],ctx['tid']
        check(anchor['tid']==tid and start<end<start+ctx['dur'],'unmatched hash event')
        seq=sorted([(c,k) for c,k in writes if c['tid']==tid and start<=c['ts']<end],key=lambda p:p[0]['ts'])
        blocks={'256k':102,'1m':300}[bucket]
        n=seq[0][1]['args']['grid'][0]
        grids=[k['args']['grid'] for c,k in seq]
        check(len(seq)==5 and grids[:4]==[[n,1,1],[n,blocks,1],[n,1,1],[3*n,blocks,1]],
              (path,step,'unexpected writers',grids))
        row=dict(step=step,rank=rank,context=ctx['name'],new_requests=n,entry_us=start,entry_to_hash_ms=(end-start)/1000,
                 first_writer_ms=(seq[0][0]['ts']-start)/1000)
        for name,j in [('ids',1),('rope',3)]:
            lo,hi=seq[j-1][0]['ts'],seq[j][0]['ts']
            ss=[x for x in slices if x['tid']==tid and lo<x['ts']<hi]
            check(len(ss)==4,(path,step,name,len(ss)))
            row[name+'_call_gap_ms']=(hi-lo)/1000
            row[name+'_payload_ms']=(ss[3]['ts']-ss[2]['ts']-ss[2]['dur'])/1000
            row[name+'_gpu_ms']=seq[j][1]['dur']/1000
        row['after_writes_ms']=(end-seq[-1][0]['ts'])/1000
        launches=[c for c in combines if c['tid']==tid and seq[-1][0]['ts']<c['ts']<end]
        check(len(launches)==1,(path,step,len(launches),'combine launch'))
        launch=launches[0]
        begin=launch['ts']+launch['dur']
        nxt=min(e['ts'] for e in runtime.values() if e['tid']==tid and begin<=e['ts']<end)
        ls=[e for e in lifts if e['tid']==tid and begin<=e['ts']<nxt]
        ss=[e for e in slices if e['tid']==tid and begin<=e['ts']<nxt]
        check(len(ls)==2 and len(ss)==2 and ls[0]['ts']<ss[0]['ts']<ss[1]['ts']<ls[1]['ts'],
              (path,step,len(ls),len(ss),'unsupported layout window'))
        row['combine_to_hip_ms']=(nxt-begin)/1000
        # The last global input slice and the first H2D source tensor bound the
        # CPU layout work. They do not isolate Python execution from scheduling.
        row['layout_window_ms']=(ls[1]['ts']-ss[1]['ts']-ss[1]['dur'])/1000
        parsed.append(row)
    return root['baseTimeNanoseconds'],parsed


def review(folder,bucket,out):
    clocks=set()
    rows=[]
    for f in sorted(folder.glob('*.pt.trace.json.gz')):
        origin,result=analyze(f,bucket)
        clocks.add(origin)
        rows.extend(result)
    check(len(clocks)==1 and len(rows) in (64,80),'incomplete aligned ranks')
    for step in range(len(rows)//16):
        window=[r for r in rows if r['step']==step]
        check(len(window)==16 and {r['rank'] for r in window}==set(range(16)) and
              len({(r['context'],r['new_requests']) for r in window})==1,'unmatched batch')
    with out.open('w') as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(out.name,len(rows),[(k,round(statistics.median(r[k] for r in rows),3),
                              round(max(r[k] for r in rows),3)) for k in rows[0] if k.endswith('_ms')],flush=True)


if __name__=='__main__':
    review(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
