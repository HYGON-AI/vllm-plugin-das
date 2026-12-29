"""Inspect full PCP steps with host and device timestamps *within each rank*.

Reports the quiet period from the previous blocking HIP event return to the
next execute_context host annotation. Includes scheduler, IPC, unrelated CPU
work, API queueing and profiler overhead. Never reported as pure RPC savings.
"""
import gzip, json, statistics, sys, re
from collections import Counter
from pathlib import Path

def stats(path):
    with gzip.open(path) as f:
        events = json.load(f)['traceEvents']
    main = Counter(x['tid'] for x in events if x.get('cat')=='kernel' and
                   'w4a8_mls_fused_kernel' in x['name']).most_common(1)[0][0]
    def windows(key):
        return sorted([x for x in events if x.get('cat')==key and
                       (key=='user_annotation' or x['tid']==main) and
                       re.fullmatch(r'execute_context_\d+\(40832\)_generation_0\(0\)',x['name'])],
                      key=lambda x:x['ts'])
    host = windows('user_annotation')
    device = windows('gpu_user_annotation')
    assert [x['name'] for x in host]==[x['name'] for x in device]
    gpu = sorted((x['ts'],x['ts']+x['dur']) for x in events
                 if x.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and x.get('dur',0)>0)
    fences = [x for x in events if x.get('cat')=='cuda_runtime'
              and x['name'] in ('hipEventSynchronize','hipStreamSynchronize')]
    for i in range(1,len(device)):
        prev, nxt = device[i-1],device[i]
        begin, end = prev['ts']+prev['dur'],nxt['ts']
        cpu = host[i]['ts']
        if end-begin > 1e6: continue
        returns = [x['ts']+x['dur'] for x in fences if x['tid']==host[i-1]['tid']
                   and x['ts'] < begin <= x['ts']+x['dur'] <= cpu]
        if not returns: continue
        sync = max(returns)
        cursor, busy = sync, 0
        for a,b in gpu:
            if b <= sync or a >= cpu:continue
            busy += max(0.,min(b,cpu) - max(cursor,a))
            cursor=max(cursor,b)
        yield dict(interval=(nxt['ts']-prev['ts'])/1000,
                   prev_kernel_wall=prev['dur']/1000,
                   interstep=(end-begin)/1000,
                   sync_return=(sync-begin)/1000,
                   host_after_return=(cpu-sync)/1000,
                   device_busy=busy/1000,
                   launch=(end-cpu)/1000)
if __name__=='__main__':
    for folder in sys.argv[1:]:
        allrows=[]
        for path in sorted(Path(folder).glob('*rank*.gz')):
            rows=list(stats(path))
            allrows.extend(rows)
        if not allrows:
            print(folder, 'no eligible gaps'); continue
        print(folder, len(allrows),'gaps median ms',
              {k:round(statistics.median(r[k] for r in allrows),2) for k in allrows[0]},
              flush=True)
