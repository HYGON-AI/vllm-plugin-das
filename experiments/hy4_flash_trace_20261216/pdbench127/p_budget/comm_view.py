"""Combine P16 communicator traces on their recorded time base. No per-rank shifts."""
from pathlib import Path
import sys, csv, gzip, json, collections, hashlib, re, statistics


def read(f):
    with f.open() as h:
        return list(csv.DictReader(h))


def write(f, rows):
    with f.open('w', newline='') as h:
        out=csv.DictWriter(h,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def clock_lanes(out,pid,tid,name):
    out.append(dict(ph='M',pid=pid,tid=tid,name='thread_name',args={'name':name}))
    out.append(dict(ph='M',pid=pid,tid=tid,name='thread_sort_index',args={'sort_index':tid}))


def split_overlaps(events):
    # Preserve the native timestamps, even when profiling reported two
    # overlapping slices on one stream. Put overflow on a labelled lane.
    titles={e['tid']:e['args']['name'] for e in events if e['name']=='thread_name'}
    lanes={}
    for e in sorted([v for v in events if v['ph']=='X'],key=lambda x:x['ts']):
        tid=e['tid']
        available=lanes.setdefault(tid, {tid:-1})
        lane=next((n for n,end in available.items() if end <= round(e['ts']*1000)),None)
        if lane is None:
            lane=tid+100*len(available)
            clock_lanes(events,e['pid'],lane,titles[tid]+' (overlap)')
        available[lane]=round(e['ts']*1000)+round(e['dur']*1000)
        e['tid']=lane


def save_view(out,events):
    with gzip.open(out,'wt',compresslevel=5) as fh:
        json.dump(dict(displayTimeUnit='ms',traceEvents=events),fh,separators=(',',':'))


def view(src,comm,dest,selected):
    aligned=read(comm/'aligned.csv')
    raw=read(comm/'per_rank.csv')
    recorded={r['file']:r['sha256'] for r in read(comm/'files.csv')}
    host=collections.defaultdict(list)
    for row in read(comm/'trace.host.csv'):
        match=re.search(r'Worker_PCP(\d+)_EP',row['name'])
        if match:
            host[int(match[1])].append(row)
    meta={(int(x['step']),int(x['idx'])):x for x in aligned}
    origin=min(float(x['step_cpu']) for x in raw)
    last={}
    for x in raw:
        key=int(x['step']),int(x['idx'])
        last[key]=max(last.get(key,0),float(x['api']))
    summary=[]
    comm_events=[]
    full=[]
    chosen=[x for x in raw if int(x['step'])==selected]
    left=min(float(x['step_cpu']) for x in chosen)
    right=max(float(x['end']) for x in chosen)
    base_times=set()
    for rank in range(16):
        f=next(src.glob(f'*_rank{rank}.*.pt.trace.json.gz'))
        assert recorded[f.name]==hashlib.sha256(f.read_bytes()).hexdigest()
        with gzip.open(f) as stream:
            root=json.load(stream)
        base=root['baseTimeNanoseconds']
        base_times.add(base)
        events=root.pop('traceEvents')
        calls=sorted([x for x in events if x.get('cat')=='cuda_runtime' and x.get('ph')=='X'],key=lambda x:x['ts'])
        corr={x['args']['correlation']:x for x in calls if 'correlation' in x['args']}
        trace_rank=[x for x in raw if int(x['rank'])==rank]
        annotations={}
        clock_lanes(comm_events,1,rank+1,f'Rank {rank:02d} RCCL')
        pid=rank+1
        full.append(dict(ph='M',pid=pid,tid=0,name='process_name',args={'name':f'Rank {rank:02d}'}))
        full.append(dict(ph='M',pid=pid,tid=0,name='process_sort_index',args={'sort_index':pid}))
        clock_lanes(full,pid,pid*1000+1,'HIP collective launch')
        for step in range(5):
            group=[x for x in trace_rank if int(x['step'])==step]
            assert len(group)==111
            first=group[0]
            start=float(first['step_cpu'])
            api=float(first['api'])
            end=float(group[-1]['end'])
            tid=corr[int(first['hip_corr'])]['tid']
            pre=[c for c in calls if c['tid']==tid and start<=c['ts']<=api+0.01]
            gaps=[y['ts']-x['ts']-x['dur'] for x,y in zip(pre,pre[1:])]
            hs=[h for h in host[rank] if base+start*1000<=int(h['real_ns'])<=base+end*1000]
            assert len(hs)>1 and len({h['pid'] for h in hs})==1
            def delta(k):
                return (int(hs[-1][k])-int(hs[0][k]))/1e6
            total=before=0
            for x in group:
                idx=int(x['idx'])
                k=step,idx
                begin=float(x['start'])
                duration=float(x['rank_ms'])*1000
                before_us=min(duration,max(0,last[k]-begin))
                total+=duration
                before+=before_us
                a=meta[k]
                args=dict(step=step,operation=idx,site=x['site'],group=x['group'],seq=x['seq'],
                          input_bytes=int(x['input_bytes']),last_host_rank=int(a['last_host']),
                          duration_before_last_HIP_us=round(before_us,3),symbol=x['gpu_kernel'],
                          correlation=int(x['hip_corr']),label=x['label'],cpu_ops_set=x['cpu_ops'].split(' > '))
                name=f"{step}.{idx:03} {x['site']} ({x['label']})"
                comm_events.append(dict(ph='X',cat='kernel',name=name,pid=1,tid=rank+1,
                                        ts=round(begin-origin,3),dur=duration,args=args))
                if step==selected:
                    c=corr[int(x['hip_corr'])]
                    full.append(dict(ph='X',cat='HIP',pid=pid,tid=pid*1000+1,name=name,ts=round(c['ts']-left,3),
                                     dur=c['dur'],args=dict(symbol=c['name'],**{k:v for k,v in args.items() if k!='symbol'})))
                    annotations[int(x['hip_corr'])]=(name,args)
            summary.append(dict(step=step,rank=rank,context=first['context'],rccl_ms=total/1000,
                before_last_ms=before/1000,host_last_count=sum(int(x['last_host'])==rank for x in aligned if int(x['step'])==step),
                step_start_ms=(start-origin)/1000,first_api_ms=(api-origin)/1000,entry_to_first_ms=(api-start)/1000,
                max_hip_gap_ms=max(gaps)/1000,pre_hip_ms=sum(x['dur'] for x in pre[:-1])/1000,
                host_window_ms=delta('real_ns'),cpu_run_ms=delta('runtime_ns'),cpu_wait_ms=delta('rq_wait_ns'),
                host_cpus=' '.join(sorted({x['cpu'] for x in hs})),host_pid=hs[0]['pid'],container_tid=tid))
        streams={}
        found=0
        for x in events:
            if x.get('ph')!='X' or x.get('cat') not in ('kernel','gpu_memcpy','gpu_memset'):
                continue
            if x['ts']<left or x['ts']>right:
                continue
            stream=x['tid']
            if stream not in streams:
                streams[stream]=pid*1000+2+len(streams)
                clock_lanes(full,pid,streams[stream],f'GPU stream {stream}')
            args={'correlation':x['args'].get('correlation')}
            name=x['name']
            if 'ncclDevKernel' in name:
                name,args=annotations[args['correlation']]
                found+=1
            full.append(dict(ph='X',pid=pid,tid=streams[stream],cat=x['cat'],name=name,
                             ts=round(x['ts']-left,3),dur=x['dur'],args=args))
        assert found==111
        del calls, events, corr
    assert len(base_times)==1
    dest.mkdir(parents=True, exist_ok=True)
    write(dest/'ranks.csv',summary)
    save_view(dest/'RCCL_16ranks.json.gz',comm_events)
    split_overlaps(full)
    save_view(dest/f'GPU_and_HIP_step{selected}.json.gz',full)
    (dest/'time.json').write_text(json.dumps(dict(base_ns=base,comm_origin_us=origin,gpu_origin_us=left,
                                              gpu_end_us=right,step=selected),indent=2))
    print(dest.name, len(summary),len(comm_events),len(full),flush=True)


if __name__=='__main__':
    view(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
