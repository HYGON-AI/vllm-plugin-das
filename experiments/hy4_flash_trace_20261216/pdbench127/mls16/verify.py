"""Require complete, ordered evidence from all ranks. Never promote a partial run."""
import json
import math
import sys
from pathlib import Path

from flash_ref import WORLD, positions, require
from probe import CAPACITIES, VERSION, events, ALT, alt_env


def summarize(folder):
    folder=Path(folder)
    files=sorted(folder.glob("rank_*.jsonl"))
    require([f.name for f in files]==[f"rank_{i:02d}.jsonl" for i in range(WORLD)],"need 16 logs")
    signature=None
    checks=0
    worst=0.
    shapes={}
    for i,file in enumerate(files):
        lines=[json.loads(line) for line in file.read_text().splitlines()]
        require(lines and all(r["rank"]==i for r in lines),f"bad rank {file.name}")
        it=iter(lines)
        def take(stage,**wanted):
            rec=next(it,None)
            require(rec and rec.get("stage")==stage and all(rec.get(k)==v for k,v in wanted.items()),
                    f"rank {i} missing or unexpected stage, expected {stage} {wanted}")
            return rec
        start=take("start")
        case=start["case"]
        cap=start["capacity"]
        if case in ALT:
            require(start["selector"]==alt_env(case,cap) and start["transport"]=="ipc","wrong override")
        info=(start["versions"],case,cap,start["transport"])
        if signature is None:
            signature=info
        require(info==signature and info[0]["deepgemm"]==VERSION and info[-1] in ("ipc","fabric"),
                "version or arguments differ across ranks")
        for capacity in CAPACITIES:
            rec=take("layout",capacity=capacity)
            fields={k:rec[k] for k in ("local_bytes","combine_bytes","uncached_bytes","mailbox_bytes","max_pool_tokens")}
            require(all(isinstance(v,int) and v>0 for v in fields.values()),"bad workspace fields")
            require(fields==shapes.setdefault(capacity,fields),"workspace differs across ranks")
        seq=events(cap,case,i)
        if seq:
            take("weights")
            take("allocated")
        for epoch,n in enumerate(seq):
            for fmt in (("5d","3d") if case=="smoke" or (case in ALT and epoch<4) else ("5d",)):
                meta=dict(epoch=epoch,rows=n,fmt=fmt)
                for stage in ("prepare_begin","prepare_done","launch_done"):
                    take(stage,**meta)
                rec=take("verified",**meta,probes=len(positions(n)))
                if n:
                    err=rec["worst_relative_l2"]
                    require(0<=err<.04 and math.isfinite(rec["max_abs"]),"numerical check failed")
                    worst=max(worst,err)
                checks+=1
        take("done",diagnostic="correctness_only" if seq else "layout_only")
        require(next(it,None) is None,"unexpected events after completion")
    if case == "tile64" or case in ALT:
        for rank in range(WORLD):
            samples=[json.loads(l) for l in (folder/f"tile_{rank:02d}.jsonl").read_text().splitlines()]
            require([s["rows"] for s in samples]==[64,296,1218,2074,2562],"missing timed rows")
            for r in samples:
                require(r["rank"]==rank and r["tiles"]==(r["rows"]+cap-1)//cap and
                        len(r["samples_ms"])==5 and all(0<t<10000 for t in r["samples_ms"]),
                        "invalid timings")
                for key in ("first","last"):
                    err=r[key]["worst_relative_l2"]
                    require(r[key]["probes"]==3 and 0<=err<.04, "timed numerical check failed")
                    worst=max(worst,err)
    return dict(case=case,capacity=cap,transport=info[-1],ranks=WORLD,checks=checks,
                worst_relative_l2=worst if checks else None,layout=shapes,
                classification="diagnostic_only",performance_measured=(case=="tile64" or case in ALT))


if __name__=="__main__":
    print(json.dumps(summarize(sys.argv[1]),indent=2))
