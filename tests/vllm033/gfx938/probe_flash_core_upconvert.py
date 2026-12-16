"""Check the installed Core upconvert on pitched FP8 DS MLA cache pages."""
import torch
from vllm import _custom_ops as ops

torch.cuda.set_device(0)
for pitched in [False,True]:
    blocks,block,width=8,256,656
    pitch=block*width+(128 if pitched else 0)
    raw=torch.empty(blocks*pitch,device='cuda',dtype=torch.uint8)
    cache=raw.as_strided((blocks,block,width),(pitch,width,1))
    packed=torch.zeros((blocks*block,width),device='cuda',dtype=torch.uint8)
    packed[:,:512]=torch.arange(512,device='cuda').remainder(80).to(torch.uint8)[None]+1
    scales=torch.full((blocks*block,4),.125,device='cuda',dtype=torch.float32)
    packed[:,512:528]=scales.view(torch.uint8)
    rope=torch.arange(blocks*block*64,device='cuda',dtype=torch.float32).reshape(-1,64).remainder(83).bfloat16()
    packed[:,528:]=rope.view(torch.uint8)
    cache.copy_(packed.reshape(blocks,block,width))
    decoded=torch.cat([(packed[:,:512].contiguous().view(torch.float8_e4m3fn).float().reshape(-1,4,128)*scales[:,:,None]).flatten(1).bfloat16(),rope],-1).reshape(blocks,block,576)
    table=torch.tensor([[5,2],[7,1]],device='cuda',dtype=torch.int32)
    starts=torch.tensor([0,369],device='cuda',dtype=torch.int32)
    out=torch.empty((646,576),device='cuda',dtype=torch.bfloat16)
    ops.cp_gather_and_upconvert_fp8_kv_cache(cache,out,table,starts,2)
    expected=torch.cat([decoded[5],decoded[2,:113],decoded[7],decoded[1,:21]],0)
    torch.cuda.synchronize()
    torch.testing.assert_close(out,expected,rtol=0,atol=0)
    print('CORE_FP8_UPCONVERT_PASSED',{'pitched':pitched,'page_pitch':pitch},flush=True)
