"""Count p4drmap versus p4jmap work on reconstructed PCP layouts, never estimate GPU time."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from dg_mqa_replay import check, run
from index_step_replay import core_api, exercise, module
from mqa_module import load_scorer

SUB = "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash"
# Representative segment lengths. The profiler gives totals, not the active
# physical page IDs or the per-request split. Do not report these as measured.
CASES = {"256k": (103680, 98960, [[4744], [4736]*5, [4720]*8]),
         "1m": (306688, 288912, [[17776], [17776, 17776, 5408], [5310, 17776, 17776, 98]])}


def compare(model, control, manager, lengths, full, shared, pattern):
    n = len(lengths)
    width = full // 4
    chunk = (1 << 25) // width
    cols = width // 64
    starts = np.array([0] + list(np.array(lengths).cumsum()), np.int32)
    ctx = np.minimum(full-np.array(lengths), shared).astype(np.int32)
    segments, counts = manager._build_batch_layout(np.array(lengths, np.int32), ctx,
                                                    np.ones(n, bool), starts)
    # A shared table is an explicit scenario. The disjoint case removes the APC assumption.
    num_shared = int(ctx.min())//256 if pattern=="shared" else 0
    capacity = n*cols + 1
    tables = torch.arange(1,capacity,dtype=torch.int32).view(n,cols)
    if num_shared:
        tables[:, :num_shared] = tables[0, :num_shared].clone()
    by_rank=[]
    columns = torch.arange(cols, dtype=torch.int32)
    for r, chunks in enumerate(segments):
        owner=[]; bounds=[]; source=[]
        for i, segment in enumerate(chunks):
            request = segment.global_batch_req_idx
            source.append(tables[request])
            start = segment.global_batch_slice.start - starts[request] + ctx[request]
            owner.extend([i]*segment.num_tokens)
            bounds.extend((int(start)+j)//4 for j in range(segment.num_tokens))
        check(len(owner)==counts[r], 'inconsistent Core segment size')
        table=torch.stack(source)
        who=torch.tensor(owner)
        upper=torch.tensor(bounds,dtype=torch.int32)
        before=list(control._segments(table,who,upper,capacity,columns))
        plan=list(model._segments(table,who,upper,capacity,columns))
        seen=0
        launches=0
        for packed, groups in plan:
            check(len(packed)*8448<=64<<20, 'packed allocation exceeded')
            for a,b,remap in groups:
                # A maximum length check for each owner proves all of its subprefixes.
                check(a==seen and b>a, 'lost or reordered rows')
                for source in set(owner[a:b]):
                    last=int(upper[a:b][who[a:b]==source].max())
                    pages=(last+63)//64
                    check(torch.equal(packed[remap[:pages].long()],table[source,:pages]),'bad page map')
                seen=b
                launches+=(b-a+chunk-1)//chunk
        check(seen==counts[r], 'incorrect number of live rows')
        original=sum((length+chunk-1)//chunk for length,m in before if m)
        pages=sum((m+63)//64 for _,m in before)
        after=sum(len(ids) for ids,_ in plan)
        check(after<=pages and launches<=original, 'more launches or bytes than separate segments')
        by_rank.append(dict(rank=r, rows=int(counts[r]), calls_before=original, calls_after=launches,
                            pages_before=pages, pages_after=after, copies_before=len(before), copies_after=len(plan)))
    return dict(scheduled=lengths, context=ctx.tolist(), scenario=pattern, width=width,
                common_pages=num_shared, rank=by_rank, device='cpu')


def main(variants, core_dir, wheel):
    core = core_api(core_dir)
    manager = core['PCPManager']()
    manager.pcp_world_size,manager.dcp_world_size,manager.device=16,1,'cpu'
    for b,(full,shared,cases) in CASES.items():
        folder=variants/f'p4jmap_{b}_ef0832'/SUB
        ctrl=variants/f'p4drmap_{b}_ef0832'/SUB
        model=load_scorer(folder/'indexpool_deepgemm.py')
        control=load_scorer(ctrl/'indexpool_deepgemm.py')
        step=module(folder/'pcp_index_step.py').IndexStep(torch.arange(9),object(),0,lambda x,m:x)
        print(json.dumps(dict(bucket=b,scoring=run(folder,wheel,full//4,step=step),
                              layout=exercise(core,folder,cases[1]))),flush=True)
        for lengths in cases:
            for scenario in ("shared","disjoint"):
                print(json.dumps(dict(bucket=b,**compare(model,control,manager,lengths,full,shared,scenario))),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
