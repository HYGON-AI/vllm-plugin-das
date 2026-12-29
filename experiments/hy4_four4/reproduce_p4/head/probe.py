# SPDX-License-Identifier: Apache-2.0
"""Numerical and bounds checks of the independent output projection."""
import argparse
import json
from types import SimpleNamespace
from unittest.mock import patch
import torch
import workspace_head as h


class Lane:
    def __init__(self, buf):
        self._current_workspaces = [None,buf]
        self.locked = True

    def is_locked(self):
        return self.locked

    def _get_workspace_id(self):
        return 1

    def get_simultaneous(self, spec):
        shape,dtype = spec
        return [self._current_workspaces[1][:shape[0]*shape[1]*4].view(dtype).view(shape)]


@torch.inference_mode()
def test(device, rows):
    linear = torch.nn.functional.linear
    x = torch.randn(rows,4,3072,device=device,dtype=torch.bfloat16)
    w = torch.randn(4,12288,device=device)*.006
    raw = torch.full((x.numel()*4+128,), 197, dtype=torch.uint8,device=device)
    pool = Lane(raw[64:-64])
    assert h._buffer(Lane(raw[64:-65]),x,w) is None
    assert h._buffer(Lane(raw[1:-127]),x,w) is None
    alias = raw[:x.numel()*2].view(torch.bfloat16).view_as(x)
    assert h._buffer(pool,alias,w) is None
    pool.locked = False
    assert h._buffer(pool,x,w) is None
    pool.locked = True
    params = SimpleNamespace(hc_head_fn=SimpleNamespace(weight=w),
        hc_head_base=torch.randn(4,device=device),hc_head_scale=torch.tensor([.01],device=device),
        hc_eps=1e-6,config=SimpleNamespace(rms_norm_eps=1e-6))
    def proj(inp, weight):
        y, active = h._run(inp,weight,pool,linear)
        assert active and y.untyped_storage().data_ptr()!=raw.untyped_storage().data_ptr()
        return y
    for i in range(2):
        x.neg_()
        ref, active = h._run(x,w,None,linear)
        assert not active
        if device == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        got = proj(x,w)
        if device == 'cuda':
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()-before
            assert peak < x.numel()*4
        assert torch.equal(got.view(torch.int32),ref.view(torch.int32))
        z = x.flatten(1).float()
        pre = torch.sigmoid((ref*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-6))
                            *params.hc_head_scale+params.hc_head_base)+1e-6
        expected = (pre.unsqueeze(-1)*z.view_as(x)).sum(1).bfloat16()
        del z
        with patch.object(torch.ops.vllm,'hy4_p_head_linear',proj,create=True):
            actual = h.forward(params,x)
        assert torch.equal(expected.view(torch.int16),actual.view(torch.int16))
        assert (raw[:64]==197).all() and (raw[-64:]==197).all()
    print(json.dumps(dict(rows=rows,device=device,projection_exact=True,head_exact=True,
                          guards=True,peak_bytes=peak if device=='cuda' else None)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cpu',action='store_true')
    cpu=parser.parse_args().cpu
    if not cpu:
        assert torch.cuda.device_count()==1 and torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]=='gfx938'
    torch.manual_seed(20261229)
    for rows in ((1,17,129,1024) if cpu else (1024,4097,10210,10212,10214,10240)):
        test('cpu' if cpu else 'cuda',rows)
