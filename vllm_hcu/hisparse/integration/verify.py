# SPDX-License-Identifier: Apache-2.0
"""[T] Runnable CPU protocol gate: python -m vllm_hcu.hisparse.integration.verify."""
import json
import os
import torch


def run():
    from ..coordinator import HiSparseCoordinator
    from ..decode_step import prepare_decode_step, finish_decode_step
    from .runtime_state import RuntimeState, HotIndexGroup
    from ..runtime import PagedCacheView
    if os.environ.get('VLLM_HCU_HISPARSE_RESIDENCY') != '1':
        raise ValueError('CPU verification requires explicit RESIDENCY=1')
    c=HiSparseCoordinator(block_size=2,resident_capacity=2,host_capacity=4,num_resident_groups=2)
    c.register_request('r',2)
    hosts=(torch.arange(32,dtype=torch.uint8).view(8,4),torch.arange(32,dtype=torch.uint8).view(8,4)+50)
    residents=(torch.zeros(6,4,dtype=torch.uint8),torch.zeros(6,4,dtype=torch.uint8))
    first=prepare_decode_step(c,{'r':[0,1]},host_cache=hosts,resident_cache=residents)
    assert not first.can_schedule
    stats=finish_decode_step(first,host_cache=hosts,resident_cache=residents)
    ready=prepare_decode_step(c,{'r':[0,1]},written_tail_pages={'r':(0,)})
    assert ready.can_schedule
    snap=RuntimeState(num_resident_groups=2,max_num_reqs=1,max_pages=2,block_size=2).sync(c).snapshot()
    assert snap.residency[:,0,0].tolist()==[1,1]
    finish_decode_step(ready)
    hot=HotIndexGroup(num_groups=2,state_rows=1,region_stride=2,max_query_rows=1,top_k=2)
    hot.bind(snap)
    for group,source in enumerate(hosts):
        raw=torch.zeros(24,dtype=torch.uint8)
        view=PagedCacheView.bind(raw,dtype=torch.uint8,row_width=4,byte_offset=0,block_stride=8,num_blocks=3,block_size=2)
        indices,_=hot.resolve(group,source,view,torch.tensor([[1]],dtype=torch.int32),
            torch.tensor([[0,1]],dtype=torch.int32),torch.tensor([0],dtype=torch.int32),
            torch.tensor([0],dtype=torch.int32),None,source_block_size=0)
        gathered=hot.gather(group,source,view,1).reshape(-1,4)[indices.long()]
        assert torch.equal(gathered[0],source[:2])
    c.free('r'); assert c.manager.host.free_count==4 and not c.outstanding_transfers
    return dict(status='CPU_PROTOCOL_PASS',device_validation=False,groups=2,
                copied_rows=stats['copied_rows'],freed_host_slots=c.manager.host.free_count,
                exact_selected_bytes=True,leases=0)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True))
