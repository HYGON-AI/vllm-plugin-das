"""Verify the new representative request lengths on the original daytime local instance only."""
import json
from pathlib import Path
import signal
import sys
import time
import uuid
from handover import now, dt, TZ, stop, matches, scan, require, say

ROOT = Path(__file__).resolve().parent
HOME = Path('/root/chenhw5-hy4-20261216')
ROLE = sys.argv[1]
owner = json.loads((HOME / 'day.json').read_text())
require(owner['role']==ROLE, 'wrong daytime role')
extra = sys.argv[1:] == ["p", "--extra"]
require(extra or sys.argv[1:] in (["p"], ["d"]), "bad options")
end = dt.datetime(2026,12,16,18,55,30,tzinfo=TZ) if extra else dt.datetime(2026,12,16,18,53,tzinfo=TZ)
require((end-now()).total_seconds()>60, 'late')
signal.alarm(int((end-now()).total_seconds()))
stop(owner,dry=True)
idle,report = scan('daycheck')
require(not idle and report.count(owner['container'][:12])>=16, 'occupancy mismatch')
sys.path.insert(0,str(ROOT/ROLE))
import bench as client

out = ROOT/('trial_'+ROLE+'_'+now().strftime('%H%M%S'))
out.mkdir()
def check(*_):
    require(matches(owner['wrapper']) and matches(owner['service']), 'changed owner')
    require(not (ROOT/'STOP').exists() and now()<end, 'stopped')
    return owner['service']['ns']
check()
if ROLE == 'p':
    client.owner=check
    client.ROOT=ROOT
    rows=[]
    for bucket in ['256k','1m']:
        case=client.SingleP(out,bucket)
        tiers = {'256k': (24,32,48), '1m': (12,)}[bucket] if extra else (8,case.c)
        for c in tiers:
            require((end-now()).total_seconds()>(90 if bucket=='1m' else 40),'too late for next tier')
            label='c'+str(c)
            case.prime(label)
            case.phase('warmup_'+label,10,min(c,10),586000)
            rows.append(case.phase('scan_'+label,80,c,case.offset))
            client.save(out/'summary.json',dict(customer_submission=False,measurements=rows))
else:
    salt='local-d-'+uuid.uuid4().hex
    def phase(label,prompts,size,output):
        check()
        return client.phase(out,label,prompts,size,output,salt)
    tiny=[client.tokens(4097,4000+i) for i in range(16)]
    phase('short_seed',tiny,4097,1)
    phase('short_replay',tiny,4097,32)
    base=client.tokens(client.PREFIX,413)+b','
    prompts=[base+client.tokens(client.LENGTH-client.PREFIX,2037+i) for i in range(16)]
    phase('fill_first',prompts,client.LENGTH,1)
    phase('retouch',prompts,client.LENGTH,1)
    phase('warmup',prompts[:2],client.LENGTH,client.OUTPUT)
    measurements=[phase(tag,prompts,client.LENGTH,client.OUTPUT) for tag in ('bench','repeat')]
    client.save(out/'summary.json',dict(customer_submission=False,measurements=measurements))
say('Daytime local diagnostic completed',out)
