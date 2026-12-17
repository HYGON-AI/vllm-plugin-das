from pathlib import Path
import datetime as dt
import json
import re
import sys
TZ=dt.timezone(dt.timedelta(hours=8))
def collect(root,bucket,role):
    folder=root/('kit_'+bucket)/'out'/(role+'_only')
    doc=json.loads((folder/'result.json').read_text())
    assert doc['profile']=='hy4-flash-'+bucket and doc['role']==role
    windows={}
    for tier in doc['tiers']:
        for n in range(1,len(tier['repeat'])+1):
            tag="c%d_r%d"%(tier['concurrency'],n)
            windows[tag]=[(folder/'server_metrics'/(tag+'_'+s+'.txt')).stat().st_mtime for s in ('before','after')]
    logs=root/role/'services'/(role+'16')/'server.log'
    pattern=re.compile(r'(\d\d-\d\d \d\d:\d\d:\d\d).*Engine (\d+): .*Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([.\d]+)%')
    samples={tag:[] for tag in windows}
    periods=sorted(windows.values())
    if not all(x<y for x,y in periods) or any(u>v for (_,u),(v,_) in zip(periods,periods[1:])):
        raise ValueError('snapshot times invalid or changed by copy')
    year=dt.datetime.fromtimestamp(periods[0][0],TZ).year
    if dt.datetime.fromtimestamp(periods[-1][-1],TZ).year!=year:
        raise ValueError('year boundary is not supported')
    with logs.open(errors='replace') as h:
        for line in h:
            m=pattern.search(line)
            if not m:continue
            t=dt.datetime.strptime(str(year)+'-'+m[1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=TZ).timestamp()
            for tag,(start,end) in windows.items():
                if start<=t and t+1<=end:
                    samples[tag].append((int(m[2]),int(m[3]),int(m[4]),float(m[5])))
    if not any(samples.values()):
        raise ValueError('no matching logs, check source mtimes and timezone')
    return dict(case=root.name+'_'+role,preemptions=sum(float(x['preemptions']) for x in doc['tiers']),
                tiers={tier:dict(n=len(vals),engines=len({v[0] for v in vals}),
                                 max_kv_pct=max((v[3] for v in vals),default=None),max_running=max((v[1] for v in vals),default=None),
                                 max_waiting=max((v[2] for v in vals),default=None),
                                 max_kv_while_waiting=max((v[3] for v in vals if v[2]),default=None)) for tier,vals in samples.items()})

if __name__=='__main__':
    print(json.dumps(collect(Path(sys.argv[1]),sys.argv[2],sys.argv[3]),indent=2))
