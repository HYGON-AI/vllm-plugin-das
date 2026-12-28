#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone synthetic checks. Invoked by reproduce_mqa.py."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys

from reproduce_mqa import PROVIDERS, check_consumer, sha, validate_libraries


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def worker(args):
    import torch
    from deepgemm import fp8_fp4_paged_mqa_logits,get_paged_mqa_logits_metadata
    consumer = load_module('isolated_rank_consumer', args.consumer)
    select_rank_encoded = consumer.select_rank_encoded
    assert torch.cuda.device_count()==1
    prop=torch.cuda.get_device_properties(0)
    assert prop.gcnArchName.split(':')[0]=='gfx938' and prop.multi_processor_count==64
    torch.set_num_threads(1);torch.manual_seed(20261223)
    os.environ['VLLM_HCU_USE_CUSTOM_OPS']='1'
    provider = load_module('hcu_adapter.kernels.hy4_rank_qualification_control',args.topk_provider)
    libraries={r:ctypes.CDLL(str(args.root/r/'kernel.so')) for r in ('raw', 'encoded')}
    launch={r:lib.hy4_mqa_rank for r,lib in libraries.items()}
    for f in launch.values():
        f.restype=ctypes.c_int
        f.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*3+[ctypes.c_void_p]
    records=[]
    with torch.inference_mode():
        # Qualify the consumer's exceptional values independently of MQA's
        # ordinary finite synthetic inputs. Tail values remain poisoned.
        scores=torch.randn(9,576,device='cuda')
        upper=torch.tensor([0,1,510,511,512,576,575,-3,595],device='cuda',dtype=torch.int32)
        scores[:,0]=float('nan')
        scores[:,1]=float('inf');scores[:,2]=float('-inf')
        scores.view(torch.int32)[:,3]=0x80000000-2**32
        scores.view(torch.int32)[:,4]=1
        scores[5]=0.;scores.view(torch.int32)[5,511]=1
        bits=scores.view(torch.int32).long()&0xffffffff
        magnitude=bits&0x7fffffff
        encoded=torch.where(magnitude>0x7f800000,0x7f800000,
            torch.where(magnitude==0,0x80000000,torch.where(bits&0x80000000!=0,bits,bits-1)))
        encoded=encoded.to(torch.int32).view(torch.float32)
        control=provider.select_indexpool_groups(scores,upper,511)
        assert control is not None
        torch.testing.assert_close(select_rank_encoded(encoded,upper,producer_encoded=True),control,rtol=0,atol=0)
        (args.root/'gpu_consumer_edge_cases.json').write_text(json.dumps(dict(
            rows=9,zero_short_full_clipped_prefixes=True,NaN_inf_signed_zero_subnormal=True,
            Top511_exact=True))+'\n')
        # Last two shapes match the current128MiB maximum scorer chunks.
        for rows,width in ((63,576),(64,512),(1294,25920),(437,76672)):
            pages=width//64
            raw=torch.zeros((pages+1,8448),device='cuda',dtype=torch.uint8)
            keys=torch.randn(pages,64,128,device='cuda').to(torch.float8_e4m3fn)
            scales=torch.linspace(.005,.03,width,device='cuda').reshape(pages,64)
            raw[1:,:8192].copy_(keys.view(torch.uint8).reshape(pages,8192))
            raw[1:,8192:].copy_(scales.view(torch.uint8).reshape(pages,256))
            cache=raw.view(pages+1,64,1,132)
            table=torch.arange(1,pages+1,device='cuda',dtype=torch.int32)[None,:].expand(rows,-1).contiguous()
            # The wrapper consumes one shared prefix table as in the service.
            # Keep a contiguous version for the installed control provider.
            shared_table = table[:1].expand(rows, -1)
            assert shared_table.stride(0) == 0
            q=torch.randn(rows,1,16,128,device='cuda').to(torch.float8_e4m3fn)
            weights=torch.rand(rows,16,device='cuda')*.1
            lengths=torch.full((rows,),width,device='cuda',dtype=torch.int32)
            edges=[0,1,15,16,63,64,510,511,512,min(513,width)]
            lengths[:len(edges)]=torch.tensor([min(x,width) for x in edges],device='cuda')
            output={r:torch.full((rows,width),float('nan'),device='cuda') for r in launch}
            selected={r:torch.empty(rows,511,dtype=torch.int32,device='cuda') for r in launch}

            def run(role):
                code=launch[role](q.data_ptr(),raw.data_ptr(),weights.data_ptr(),lengths.data_ptr(),
                    shared_table.data_ptr(),output[role].data_ptr(),rows,width,pages+1,
                    torch.cuda.current_stream().cuda_stream)
                assert code==0,(role,code)
                got=(provider.select_indexpool_groups(output[role],lengths,511) if role=='raw'
                     else select_rank_encoded(output[role],lengths,producer_encoded=True))
                assert got is not None,'Native control declined; no fallback success'
                selected[role].copy_(got)

            def validate():
                # Do not attribute source-version differences to fusion.
                installed=fp8_fp4_paged_mqa_logits((q,None),cache,weights,lengths[:,None],table,
                    get_paged_mqa_logits_metadata(lengths[:,None],64),width,is_prefill=True)
                mask=torch.arange(width,device='cuda')[None,:]<lengths[:,None]
                torch.testing.assert_close(output['raw'][mask],installed[mask],rtol=0,atol=0)
                bits=output['raw'].view(torch.int32).long()&0xffffffff
                magnitude=bits&0x7fffffff
                expected=torch.where(magnitude>0x7f800000,0x7f800000,
                    torch.where(magnitude==0,0x80000000,torch.where(bits&0x80000000!=0,bits,bits-1)))
                got=output['encoded'].view(torch.int32).long()&0xffffffff
                assert torch.equal(got[mask],expected[mask]),'Encoded producer mismatch'
                assert torch.equal(selected['raw'],selected['encoded']),'Top511 mismatch'
                for row in (1,rows-1):
                    count=min(int(lengths[row]),64)
                    ids=table[row,:((count+63)//64)].long()
                    key_bytes=raw[ids,:8192].reshape(-1,128)[:count].view(torch.float8_e4m3fn)
                    k_scales=raw[ids,8192:].contiguous().view(torch.float32).reshape(-1)[:count]
                    reference=((q[row,0].float()@key_bytes.float().T).relu()*weights[row,:,None]).sum(0)*k_scales
                    torch.testing.assert_close(output['raw'][row,:count],reference,rtol=.002,atol=.001)

            for role in launch:run(role)
            torch.cuda.synchronize();validate()
            graphs={}
            for role in launch:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):run(role)
                graphs[role]=graph
            for repeat in range(2):
                q.copy_(torch.randn_like(q,dtype=torch.float32).to(q.dtype))
                weights.mul_(.97)
                raw[1:,8192:].copy_((scales*(.9-repeat*.1)).view(torch.uint8).reshape(pages,256))
                table.copy_(table.flip(1))
                lengths[-1]-=64
                for graph in graphs.values():graph.replay()
                torch.cuda.synchronize();validate()
            samples={r:[] for r in launch}
            for _ in range(3):
                for graph in graphs.values():graph.replay()
            torch.cuda.synchronize()
            for repeat in range(10):
                for role in (('raw','encoded') if repeat%2==0 else ('encoded','raw')):
                    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    a.record();graphs[role].replay();b.record();b.synchronize()
                    samples[role].append(a.elapsed_time(b))
            records.append(dict(rows=rows,width=width,source_version_exact_provider_match=True,
                encoded_bits_exact=True,Top511_exact=True,changed_graph_replays=2,
                sampled_FP32_MQA_passed=True,
                median_ms={r:statistics.median(v) for r,v in samples.items()},timings_ms=samples,
                scope='Paired standalone score+Top511 only; excludes packing/projections/expansion/model'))
            (args.root/'gpu_result.json').write_text(json.dumps(records,indent=2)+'\n')
            print('MQA',rows,width,records[-1]['median_ms'],flush=True)
            graphs.clear()



def main():
    if not __debug__:
        raise RuntimeError("Use a normal Python interpreter with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("consumer", type=Path)
    p.add_argument("--topk-provider", type=Path)
    args = p.parse_args()
    check_consumer(args.consumer)
    validate_libraries(args.root)
    os.environ["HCU_HY4_FLASH_TOP512_FAST4"] = "0"
    os.environ["VLLM_HCU_USE_CUSTOM_OPS"] = "1"
    if not args.topk_provider:
        spec = importlib.util.find_spec("hcu_adapter.kernels.indexer_topk_lightop")
        if not spec or not spec.origin:
            raise RuntimeError("Missing hcu_adapter indexer_topk_lightop")
        args.topk_provider = Path(spec.origin)
    if sha(args.topk_provider) not in PROVIDERS:
        raise ValueError("Unqualified Top511 reference, supply --topk-provider")
    for name in ("gpu_result.json", "gpu_exit.json", "gpu_consumer_edge_cases.json"):
        if (args.root / name).exists():
            raise ValueError("Use a new work directory")
    (args.root / "control.json").write_text(json.dumps({
        "reference_sha": sha(args.topk_provider),
        "consumer_sha": sha(args.consumer)
    }, indent=2))
    worker(args)


if __name__ == "__main__":
    main()
