"""[D] UNTESTED ON DEVICE. Explicitly opt-in, CPU collection never probes hardware."""
import os
import pytest
import torch

pytestmark=pytest.mark.skipif(os.environ.get('VLLM_HCU_TEST_HISPARSE_GPU')!='1',
                             reason='requires separately authorized device verification')


@pytest.mark.parametrize('name',['resolve_residency','invalidate_written_slots','gather_plan','gather_compact'])
def test_hisparse_triton_device_matches_cpu_twin(name):
    from test_hisparse_triton_ops import resolver
    from vllm_hcu.hisparse.triton import get_impl
    if name=='resolve_residency':
        a=resolver(); expected={k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in a.items()}
        get_impl(name,implementation='torch')(**expected)
        device={k:v.to('cuda') if isinstance(v,torch.Tensor) and k!='host_cache' else v for k,v in a.items()}
        get_impl(name,implementation='triton')(**device)
        for k in ('hot_indices','attention_indices','device_global_indices','lru_slots','valid_counts','swap_counts','stats'):
            assert torch.equal(device[k].cpu(),expected[k]), k
        # Tail positions are unspecified upstream; only counts identify commands.
        for row,count in enumerate(expected['swap_counts'].tolist()):
            for k in ('swap_host_physical_rows','swap_device_physical_rows'):
                assert torch.equal(device[k][row,:count].cpu(),expected[k][row,:count])
    elif name=='invalidate_written_slots':
        tables=torch.tensor([[[0,7],[7,3]],[[0,7],[7,3]]],dtype=torch.int32)
        args=[tables,torch.tensor([1,0],dtype=torch.int32),torch.tensor([0,1],dtype=torch.int32),torch.tensor([7,0])]
        expected=[t.clone() for t in args]
        get_impl(name,implementation='torch')(*expected,2,2)
        device=[t.to('cuda') for t in args]
        get_impl(name,implementation='triton')(*device,2,2)
        assert torch.equal(device[0].cpu(),expected[0])
    else:
        host=torch.arange(64,dtype=torch.uint8).view(4,16)
        hot=torch.full((3,2,16),99,dtype=torch.uint8)
        src=torch.tensor([[0,2,99,-1]],dtype=torch.int32)
        dst=torch.tensor([[2,3,4,5]],dtype=torch.int32)
        mask=torch.tensor([[1,0,1,1]],dtype=torch.int32) if name=='gather_plan' else torch.tensor([3],dtype=torch.int32)
        expected=hot.clone()
        get_impl(name,implementation='torch')(host,expected,src,dst,mask)
        actual=hot.to('cuda')
        get_impl(name,implementation='triton')(host,actual,src.to('cuda'),dst.to('cuda'),mask.to('cuda'))
        assert torch.equal(actual.cpu(),expected)
