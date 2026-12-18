"""Reconcile PCP16 MegaMoE timings with other device activity and rank arrivals."""
import csv
import gzip
import json
import re
import statistics as st
from pathlib import Path
import sys

SAMPLES = ('segment_pencode_1m_p', 'trial_pmapencode_1m_p',
           'fix_pfix_256k_p', 'trial_pmap_256k_p',
           'segment_pencode_256k_p', 'segment_pn1encode_256k_p')
TAG = 'mega_moe_w4a8_kernel_bm64_generic'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def intersect_length(intervals, start, end):
    tail = start
    length = 0.
    for lo, hi in intervals:
        if lo >= end:
            break
        if hi > tail:
            length += min(hi, end) - max(lo, tail)
            tail = hi
    return length


def step_layout(trial, steps, gathers, mega_count):
    """Validate both the original P16 traces and post-score extended diagnostics."""
    reuse = trial.startswith(('fix_p4rmap_', 'fix_p4drmap_', 'fix_p4jmap_'))
    extended = reuse or trial.startswith(('fix_p4dmap_', 'fix_p4wmap_', 'fix_p4cmap_'))
    packed = trial.startswith(('fix_p4koff_', 'fix_p4kmap_'))
    slots = len(steps)
    live = [s for s in steps if s['name'] != 'execute_context_0(0)_generation_0(0)']
    # Keep historical five-slot samples with one empty step available for
    # analysis. New IndexPool candidates must always have five live steps.
    if extended and (slots != 5 or reuse or trial.startswith('fix_p4dmap_')):
        require(5 <= len(live) <= slots <= 8, 'incomplete extended step window')
    else:
        require(slots == 5 and len(live) in (4,5), 'check original step window')
    require(mega_count == 41*len(live), 'unexpected MegaMoE count')
    kv = [(656,'Byte',42)] if packed else [(64,'BFloat16',42),(512,'BFloat16',42)]
    signature = kv + [(3,'Long',1 if reuse else 12),(128,'BFloat16',12)]
    count = 1 + sum(n for _,_,n in signature)
    require(len(gathers)==count*len(live), 'incomplete allgather data')
    rows=[]
    for i in range(len(live)):
        seq=gathers[i*count:(i+1)*count]
        n,rem=divmod(int(seq[-1]['In msg nelems']),3072)
        require(n>0 and not rem and seq[-1]['dtype']=='BFloat16','unexpected last allgather')
        for scale,dtype,cnt in signature:
            require(sum(x['In msg nelems']==scale*n and x['dtype']==dtype for x in seq)==cnt,
                    'inconsistent padded shape')
        rows.append(n)
    return live, rows


def load(path, tag=TAG, grid_x=192):
    with gzip.open(path) as f:
        obj = json.load(f)
    trace = obj['traceEvents']
    by_start = lambda r: r['ts']
    steps = sorted((x for x in trace if x.get('cat')=='user_annotation'
                    and x['name'].startswith('execute_context_')),key=by_start)
    work = sorted((x for x in trace if x.get('cat') in ('kernel','gpu_memcpy','gpu_memset')
                   and x.get('dur',0)>0),key=by_start)
    mega = [x for x in work if tag in x['name']]
    gathers = [x['args'] for x in work if x.get('args',{}).get('Collective name')=='_allgather_base']
    steps, rows = step_layout(path.parent.parent.parent.name, steps, gathers, len(mega))
    ids = {x['args']['correlation'] for x in mega}
    api = [x for x in trace if x.get('cat')=='cuda_runtime'
           and x.get('args',{}).get('correlation') in ids]
    by_corr = {x['args']['correlation']:x for x in api}
    require(len(by_corr)==len(api)==len(mega) and all(x['name']=='hipLaunchKernel' for x in api),
            'unexpected operator API')
    times = [(x['ts'],x['ts']+x['dur']) for x in work if tag not in x['name']]
    pos = 0
    results = []
    for i,m in enumerate(mega):
        a = by_corr[m['args']['correlation']]
        step = steps[i//41]
        require(a['tid']==step['tid'] and step['ts']<=a['ts']<step['ts']+step['dur'],
                'missing CPU step boundary')
        start = m['ts']
        end = start+m['dur']
        require(i==0 or results[-1]['end']<=start,'overlapping MegaMoE calls')
        require(m['args']['grid']==[grid_x,1,1] and m['args']['block']==[256,1,1], 'launch geometry')
        while pos<len(times) and times[pos][1]<=start:
            pos += 1
        # Clip other device events to this call. Do not count annotations as kernels.
        j = pos
        while j<len(times) and times[j][0]<end:
            j += 1
        concurrent = intersect_length(times[pos:j], start, end)
        require(0<=concurrent<=m['dur']+.01,'invalid stream union')
        results.append(dict(context=step['name'], rows=rows[i//41], api=a['ts'], start=start,end=end,
                            duration=m['dur'], other=concurrent))
    return obj['baseTimeNanoseconds'], results


def analyze(folder, run, reference, *, tag=TAG, grid_x=192):
    data,clocks={},set()
    for f in sorted((folder/run).glob('*_rank*.pt.trace.json.gz')):
        rank = int(re.search(r'_rank(\d+)\.',f.name)[1])
        require(rank not in data,'duplicate rank')
        t,data[rank]=load(f,tag,grid_x)
        clocks.add(t)
    require(len(clocks)==1 and set(data)==set(range(16)), 'invalid rank coverage')
    require(len({len(v) for v in data.values()})==1, 'step count differs between ranks')
    for s in range(len(data[0])//41):
        ref = reference.get((run,s))
        target = data[0][s*41]['context']
        match = re.fullmatch(r'execute_context_(\d+)\((\d+)\)_generation_0\(0\)',target)
        require(match, 'unexpected P step')
        requests, tokens = map(int,match.groups())
        rows = data[0][s*41]['rows']
        if folder.parent.name.startswith(('fix_p4gmap_','fix_p4goff_')):
            # A rank with the most work needs at least ceil(tokens/16) rows.
            # Zigzag splitting adds <32 rows per request across the PCP group.
            # Only accept a measured width from this trial's explicit capture list.
            import json as _json
            argv=_json.loads((folder.parent/'state.json').read_bytes())['argv']
            cfg=_json.loads(argv[argv.index('--compilation-config')+1])
            widths=cfg['cudagraph_capture_sizes']
            require(cfg['cudagraph_mode']=='PIECEWISE' and rows in widths and rows*16>=tokens,
                    'unverified capture width')
            previous=max((x for x in widths if x<rows),default=0)
            require(previous*16<tokens+32*requests, 'padded past the next capture')
        else:
            require(tokens<=rows*16<tokens+32*requests,'PCP padding outside expected range')
        if ref:
            require(int(ref['pcp_padded_rows'])==rows and int(ref['requests'])==requests
                    and int(ref['tokens'])==tokens,'independent shape check')
        out=[]
        for layer in range(41):
            rs=[data[r][s*41+layer] for r in range(16)]
            require(all(v['context']==target and v['rows']==rows for v in rs),'step not aligned')
            last = max(x['start'] for x in rs)
            first_end = min(x['end'] for x in rs)
            api = max(x['api'] for x in rs)
            def before(t):
                return st.mean(max(0,min(t,x['end'])-x['start']) for x in rs)/1000
            ms = st.mean(x['duration'] for x in rs)/1000
            other = st.mean(x['other'] for x in rs)/1000
            out.append(dict(run=run,step=s,call=layer+1,rows=rows,requests=requests,tokens=tokens,
                            mean_ms=ms,common_ms=max(0,first_end-last)/1000,
                            before_last_api_ms=before(api),before_last_start_ms=before(last),
                            concurrent_ms=other,sole_recorded_ms=ms-other,
                            max_ms=max(x['duration'] for x in rs)/1000))
        for key,k in (('mean_ms','MegaMoE_mean_ms'),('before_last_start_ms','MegaMoE_before_last_start_ms'),
                      ('before_last_api_ms','MegaMoE_before_last_cpu_ms'),('common_ms','MegaMoE_overlap_ms')):
            v = st.mean(x[key] for x in out)
            if ref:
                require(abs(v-float(ref[k]))<.0002,f'metric {key} {v} vs {ref[k]}')
        yield from out


def write(path, rows):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:round(v,6) if type(v) is float else v for k,v in r.items()})


def main(root, csv_in, output):
    with csv_in.open() as f:
        baseline={(x['run'],int(x['step'])):x for x in csv.DictReader(f)}
    require(len(baseline)==15 and all(name in SAMPLES and 0<=s<5 for name,s in baseline),
            'missing independent cross-checks')
    output.mkdir(exist_ok=True,parents=True)
    complete=[]
    for name in SAMPLES:
        complete.extend(analyze(root,name,baseline))
        print(name,len(complete),flush=True)
    summary=[]
    for name in SAMPLES:
        for s in range(5):
            group=[x for x in complete if x['run']==name and x['step']==s]
            require(len(group)==41,'incomplete layer sample')
            ref=baseline.get((name,s))
            d=dict(run=name,step=s,rows=group[0]['rows'],requests=group[0]['requests'],
                   tokens=group[0]['tokens'],span_ms=float(ref['span_ms']) if ref else '')
            for key in ('mean_ms','common_ms','before_last_api_ms','before_last_start_ms','concurrent_ms','sole_recorded_ms'):
                d[key]=st.mean(x[key] for x in group)
            d['mean_p50_ms']=st.median(x['mean_ms'] for x in group)
            d['mean_p95_ms']=st.quantiles([x['mean_ms'] for x in group],n=100,method='inclusive')[94]
            d['sole_sum_ms']=d['sole_recorded_ms']*41
            d['common_ratio']=d['common_ms']/d['mean_ms']
            summary.append(d)
    write(output/'calls.csv',complete)
    write(output/'steps.csv',summary)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
