"""Exercise the hardware-check harness's complete shapes on CPU, without GPU timing."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import check_dg_mqa as bench
from mqa_module import load_scorer


def dense(q, cache, w, lengths, table, plan, width):
    # Scale markers prove that the last visible page of each row is preserved.
    # This does not implement MQA. The separate replay covers the scoring math.
    if q[0].shape[2]!=32:
        raise ValueError("wrong AITER head count")
    markers=cache.view(len(cache),8448)[:,8192:].view(torch.float32)
    return markers[table.long()].view(len(lengths),width)


def prefix(q, cache, w, lengths, table, plan, width, *, is_prefill):
    if not is_prefill or q[0].shape[2]!=16 or not cache.is_contiguous():
        raise ValueError('invalid prefix launch')
    row=cache.view(len(cache),8448)[:,8192:].view(torch.float32)[table[0].long()]
    return row.view(1,width).expand(len(lengths),-1)


def select(logits,upper,budget):
    t=torch.arange(budget)
    ids=upper[:,None]-1-t[None]
    markers=logits.gather(1,ids.clamp_min(0)).view(torch.int32)
    return torch.where(ids>=0,markers,-1)


def paths(functions, n):
    want=functions['aiter']()
    for name,f in functions.items():
        if not torch.equal(want,f()):
            raise ValueError(name)
    return list(functions)


if __name__=='__main__':
    helper='adapter_extension/src/hcu_vllm_das/models/hy_v4_flash'
    root=Path(sys.argv[1])
    for rows,width,n in [(298,25920,1),(1482,25920,5),(1112,76672,1),(2562,76672,3)]:
        bucket='1m' if width==76672 else '256k'
        base=root/f'p4drmap_{bucket}_ef0832'/helper
        trial=root/f'p4jmap_{bucket}_ef0832'/helper
        step=load_scorer(base/'pcp_index_step.py').IndexStep
        args=(load_scorer(trial/'indexpool_deepgemm.py'), (lambda x,k:x.flatten(),prefix),
              dense,select,rows,width,n,8576,1)
        torch.manual_seed(8345)
        with patch.object(bench,'benchmark',paths):
            check=bench.case(*args,control=load_scorer(base/'indexpool_deepgemm.py'),
                             step_type=step,device=torch.device('cpu'))
        print(json.dumps(dict(rows=rows,width=width,service_paths=check['timings'],
                              launches=check['launches'],marker_match=True,device='cpu')),flush=True)
