# SPDX-License-Identifier: Apache-2.0
"""Probe only the FP32 projection of the iHC head. Does not modify a service."""
import json
import statistics
import time
import torch
from torch.nn.functional import linear


def project(x, weight, parts):
    if parts == 1:
        return linear(x.flatten(1).float(), weight)
    return torch.cat([linear(part.flatten(1).float(), weight)
                      for part in x.tensor_split(parts)], dim=0)


@torch.inference_mode()
def check(rows, seed):
    torch.manual_seed(seed)
    x = torch.randn((rows,4,3072), device='cuda', dtype=torch.bfloat16)
    w = torch.randn((4,12288), device='cuda', dtype=torch.float32)*0.006
    ref = project(x,w,1)
    for parts in (1,2,3,4):
        y = project(x,w,parts)
        delta = (ref-y).abs()
        exact = torch.equal(y.view(torch.int32),ref.view(torch.int32))
        times = []
        for _ in range(3):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = torch.cuda.memory_allocated()
            start = time.perf_counter()
            for _ in range(10):
                project(x,w,parts)
            torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*100)
        peak = torch.cuda.max_memory_allocated()-begin
        print(json.dumps(dict(rows=rows,seed=seed,parts=parts,exact=exact,
                              peak_mib=peak/2**20,ms=statistics.median(times),
                              changed=int(torch.count_nonzero(delta)),max_error=float(delta.max()))))


if __name__=='__main__':
    assert torch.cuda.device_count()==1
    prop=torch.cuda.get_device_properties(0)
    assert prop.gcnArchName.split(':')[0]=='gfx938' and prop.multi_processor_count==64
    for seed in (1229,1230):
        for rows in (10210,10212,10214,10213,8192,4097):
            check(rows,seed)
