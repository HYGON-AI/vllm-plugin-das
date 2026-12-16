"""Eight GPUs read one 32-GiB memfd Engram table through the real owner API."""
import gc
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time

import torch

from hcu_vllm_das.models.hy_v4_flash.shared_engram import (
    SharedEngramOwner, SharedEngramSpec, attach_registered)


def geometry():
    rows = 32 * 1024**3 // 192
    samples = {0, rows-1, *(i*104729 % rows for i in range(64))}
    sentinels = [4*1024**3//192+1, 16*1024**3//192+1, rows-2]
    assert not (set(sentinels) & samples)
    return rows, sentinels


def worker():
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    from hcu_vllm_das.models.hy_v4_flash.engram_ops import lookup_rows

    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    rows, sentinels = geometry()
    spec = SharedEngramSpec(os.environ['TEST_SOCKET'], os.environ['TEST_RUN_ID'], '0'*64)
    reference = torch.zeros((1,96),dtype=torch.bfloat16).expand(rows,96)
    tensor = attach_registered(spec, 2, reference)
    view = get_accelerator_view_from_cpu_tensor(tensor)
    for dtype in (torch.int32, torch.int64):
        ids = torch.tensor([-1,0,*sentinels,rows-1,rows],device='cuda',dtype=dtype)
        output = torch.empty((ids.numel(),96),device='cuda',dtype=torch.bfloat16)
        expected = torch.zeros_like(output)
        for i in range(3):expected[2+i].fill_(i+.125)
        lookup_rows(view,ids,output,0,rows)
        torch.testing.assert_close(output,expected,rtol=0,atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):lookup_rows(view,ids,output,0,rows)
        ids.copy_(ids.flip(0));graph.replay()
        torch.testing.assert_close(output,expected.flip(0),rtol=0,atol=0)
    torch.cuda.synchronize()
    print(json.dumps({'rank':rank,'result':'passed','bytes':rows*192,
                      'int32_int64':True,'changed_graph':True}),flush=True)
    del graph,view,tensor
    gc.collect()


def parent():
    torch.set_num_threads(8)
    folder = tempfile.mkdtemp(prefix='cf-engram-test-')
    spec = SharedEngramSpec(str(Path(folder)/'owner.sock'),secrets.token_hex(16),'0'*64)
    owner = SharedEngramOwner(spec)
    child = None
    try:
        rows,sentinels=geometry()
        owner.add_table(2,torch.zeros((1,96),dtype=torch.bfloat16).expand(rows,96))
        for i,row in enumerate(sentinels):owner.tables[2][2][row].fill_(i+.125)
        owner.listen()
        env=dict(os.environ,HIP_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
                 TEST_SOCKET=spec.socket_path,TEST_RUN_ID=spec.run_id)
        child=subprocess.Popen([sys.executable,'-m','torch.distributed.run',
            '--standalone','--nproc_per_node=8',__file__,'worker'],env=env)
        deadline=time.monotonic()+600
        while child.poll() is None:
            owner.serve_once()
            if time.monotonic()>deadline:raise TimeoutError('Shared Engram GPU check exceeded 10 minutes')
        if child.returncode:raise RuntimeError(f'Worker check failed: {child.returncode}')
        print('SHARED_32GIB_ENGRAM_EIGHT_GPU_AND_CHANGED_GRAPH_PASSED',flush=True)
    finally:
        if child is not None and child.poll() is None:
            child.terminate();child.wait(timeout=30)
        owner.close()


if __name__=='__main__':
    worker() if len(sys.argv)>1 else parent()
