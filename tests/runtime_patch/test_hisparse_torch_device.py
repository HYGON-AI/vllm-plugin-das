"""Explicit GPU-tagged synchronous torch path; default policy remains closed."""
import os
import pytest
import torch

from vllm_hcu.hisparse.device_adapter import DeviceTensorPolicy, PackedRowLayout, HostDeviceRowMap
from vllm_hcu.hisparse.integration.data_movement import apply_device_transfers
from vllm_hcu.hisparse.integration.attention_patch import prepare_layer
from vllm_hcu.hisparse.runtime import PagedCacheView
from vllm_hcu.hisparse.types import SparseKVPageTransfer


def test_hisparse_device_flag_does_not_accept_placement_doubles(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv('VLLM_HCU_HISPARSE_DEVICE','1')
    with pytest.raises(NotImplementedError):
        DeviceTensorPolicy.require_cpu(SimpleNamespace(device=SimpleNamespace(type='cuda')))


@pytest.mark.skipif(os.environ.get('VLLM_HCU_TEST_HISPARSE_GPU')!='1',reason='GPU test requires explicit opt-in')
def test_hisparse_torch_device_round_trip(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY','1')
    monkeypatch.delenv('VLLM_HCU_HISPARSE_DEVICE',raising=False)
    resident=torch.zeros(6,16,dtype=torch.uint8,device='cuda')
    with pytest.raises(NotImplementedError): DeviceTensorPolicy.require_cpu(resident)
    monkeypatch.setenv('VLLM_HCU_HISPARSE_DEVICE','1')
    original=torch.arange(64,dtype=torch.uint8).reshape(4,16)
    host=original.clone()
    ack=[]
    restore=SparseKVPageTransfer(1,0,(2,),True)
    result=apply_device_transfers(host,resident,[restore],{1:'r'},block_size=2,
                                 acknowledge=lambda *args: ack.append(args))
    assert result.copied_rows==2 and len(ack)==1
    assert torch.equal(resident[4:6].cpu(),original[:2])
    pages=resident.view(3,2,16)
    layout=PackedRowLayout.from_paged_view(PagedCacheView(pages,pages,2,2),'fp8_ds_mla')
    mapping=HostDeviceRowMap(layout,2,torch.tensor([0]),torch.tensor([2]))
    source=mapping.host_row_source(host)
    resident[4:6].zero_()
    gathered=prepare_layer(layout,torch.tensor([[0,1,-1]],device='cuda'),torch.tensor([0],device='cuda'),
        torch.tensor([[2]],device='cuda'),block_size=2,host_source=source)
    assert torch.equal(gathered.cache.reshape(-1,16)[gathered.indices[0,:2]].cpu(),original[:2])
    resident[4:6].copy_(original[:2].to('cuda'))
    resident[4:6].add_(7)
    host.zero_()
    spill=SparseKVPageTransfer(2,0,(2,),False)
    apply_device_transfers(host,resident,[spill],{2:'r'},block_size=2)
    assert torch.equal(host[:2],original[:2]+7)
