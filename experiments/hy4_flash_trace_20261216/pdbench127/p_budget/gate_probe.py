"""Offline compile by default. Device mode is a separate single-card diagnostic."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics as st
from importlib.metadata import version

import torch
import triton
from gate_topk import _p_gate_ids, select_ids


WARPS = (1,2,4,8)
SIZES = (296,888,1190,1482,2074,2562,4096)


def aot():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget

    target=GPUTarget('hcu','gfx938',64)
    for w in WARPS:
        src=ASTSource(_p_gate_ids,signature={'Selection':'*fp32','Ids':'*i64'})
        out=triton.compile(src,target=target,options={'num_warps':w,'num_stages':1})
        yield dict(target=target.arch,warps=w,bytes=len(out.kernel),
                   sha256=hashlib.sha256(out.kernel).hexdigest(),shared=out.metadata.shared)


def compare(scores,selection,ref,actual):
    # Host-side diagnostics, all outside timing. Preserve slot and tie checks.
    reference=ref.cpu()
    result=actual.cpu()
    probs=scores.cpu()
    ranks=selection.cpu().topk(17,dim=1).values
    ties=ranks[:,15]==ranks[:,16]
    if (result.min()<0 or result.max()>=512
            or (result.sort(1).values.diff(dim=1)==0).any()):
        raise ValueError('invalid or duplicate router index')
    def weights(ids):
        raw=probs.gather(1,ids)
        return (raw/raw.sum(1,keepdim=True))*3.998
    unequal=(reference.sort(1).values!=result.sort(1).values).any(1)
    return dict(rows=result.shape[0], ties=int(ties.sum()),
                sets_different=int(unequal.sum()), non_tied_sets_different=int((unequal & ~ties).sum()),
                slots_different=int((reference!=result).any(1).sum()),
                weights_different=int((weights(reference)!=weights(result)).any(1).sum()))


def inputs(model):
    from test_gate_topk import gate_examples
    for layer in (1,34,41):
        for rows in SIZES:
            scores,bias = next(gate_examples(model,[layer],rows))
            yield 'layer'+str(layer),scores,bias
    scores=torch.full((32,512),.5)
    yield 'uniform',scores,torch.zeros(512)
    scores=scores.clone()
    scores[:,:15]=.75
    yield 'boundary_ties',scores,torch.zeros(512)


def timed(fn):
    # Avoid dispatch overhead in this isolated operator diagnostic.
    for _ in range(5):
        fn()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        output=fn()
    for _ in range(8):
        graph.replay()
    torch.cuda.synchronize()
    start=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    samples=[]
    for _ in range(7):
        start.record()
        for _ in range(50):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end)*1000/50)
    return output.clone(),dict(median_us=st.median(samples),samples_us=samples)


@torch.no_grad()
def device(model):
    if (os.environ.get('TRITON_INTERPRET')=='1' or torch.cuda.device_count()!=1 or
            torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]!='gfx938'):
        raise ValueError('select one dedicated gfx938 card')
    mismatches=0
    with torch.cuda.stream(torch.cuda.Stream()):
        for name,cpu,bias in inputs(model):
            scores=cpu.cuda()
            selection=(scores+bias.cuda()).contiguous()
            def baseline():
                return torch.topk(selection,16,dim=-1,sorted=False).indices
            ref,timing=timed(baseline)
            reproducibility=compare(scores,selection,ref,baseline())
            yield dict(name=name,warps=None,**timing,**reproducibility)
            if reproducibility['slots_different'] or reproducibility['weights_different']:
                mismatches+=1
            for w in WARPS:
                ids,timing=timed(lambda:select_ids(selection,w))
                comparison=compare(scores,selection,ref,ids)
                yield dict(name=name,warps=w,**timing,**comparison)
                if comparison['slots_different'] or comparison['weights_different']:
                    mismatches+=1
                if comparison['non_tied_sets_different']:
                    raise RuntimeError('non-tied expert set changed')
            torch.cuda.synchronize()
    if mismatches:
        raise RuntimeError('route order, weights or reference reproducibility failed, keep isolated')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',action='store_true')
    parser.add_argument('--model',type=Path)
    args=parser.parse_args()
    if args.device and not args.model:
        parser.error('model path required')
    print(json.dumps(dict(mode='device' if args.device else 'aot',torch=torch.__version__,
                          triton=version('triton'),triton_import=triton.__version__)),flush=True)
    for item in (device(args.model.resolve()) if args.device else aot()):
        print(json.dumps(item),flush=True)


if __name__=='__main__':
    main()
