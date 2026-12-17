"""Check runtime Batch indexing without opening an accelerator. Pass the module file."""
import importlib.util
import os
from pathlib import Path
import sys
import types

def module(path, name):
    import triton
    api = types.ModuleType('vllm.triton_utils')
    api.triton, api.tl = triton, triton.language
    sys.modules['vllm.triton_utils'] = api
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def compare(new, old):
    import torch
    torch.manual_seed(5615)
    torch.set_num_threads(1)
    calls = 0
    for batch in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 31, 32, 33, 64, 129, 256):
        for ratio, three in ((4, True), (8, False)):
            sizes = torch.randint(0, 5, (batch,), dtype=torch.int32)
            if batch:
                sizes[-1] = 3
            if batch > 2:
                sizes[0] = sizes[-2] = 0
            starts = torch.cat((torch.zeros(1, dtype=torch.int32), sizes.cumsum(0,dtype=torch.int32)))
            lengths = sizes + torch.randint(0, 307000, (batch,), dtype=torch.int32)
            n = int(starts[-1])
            if n:
                lengths[-1] = sizes[-1] + ratio - 1
            keys = torch.randn(n, 128)
            tail = torch.randn(batch, 2*ratio, 132)
            table = torch.arange(batch, dtype=torch.int32).view(-1,1)
            positions = torch.arange(n, dtype=torch.int64) + 1000
            if three:
                positions = torch.stack((positions, positions+10, positions+300))
            items=(keys,positions,tail,table,starts,lengths,n,ratio)
            a = old.prepare_pool_groups(*items) + old.prepare_query_metadata(starts,lengths,n,ratio)
            b = new.prepare_pool_groups(*items) + new.prepare_query_metadata(starts,lengths,n,ratio)
            assert len(a)==len(b)==9
            for i,(x,y) in enumerate(zip(a,b)):
                assert x.dtype==y.dtype and x.shape==y.shape and torch.equal(x,y),(batch,ratio,i)
            if n:
                owner=torch.arange(batch).repeat_interleave(sizes.to(torch.long))
                logical=(lengths-sizes).long()[owner]+torch.arange(n)-starts[owner]
                assert torch.equal(b[5], owner) and torch.equal(b[6],logical)
                assert torch.equal(b[7], logical//ratio) and b[8].all()
                assert int(b[4].sum())==int((lengths//ratio-(lengths-sizes)//ratio).sum())
            calls+=1
    print('PASS CPU interpreter',calls,'cases, 9 tensors per case')


def compile_check(mod, backend):
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    import triton
    target=GPUTarget(backend,'gfx938' if backend=='hcu' else 'gfx942',64)
    desc=[(mod._group_prefix, ['*i32']*3+['i32'], (4,16)),
          (mod._gather_groups, ['*bf16','*i64','*bf16','*i32','*i32','*i32','*i32','*bf16','*i64','*i32','*i64','*i1','i32','i32','i32'],
           (4,8,128,1,40960,1,True,1056,132,8)),
          (mod._query_metadata, ['*i32','*i32','*i64','*i64','*i32','*i1','i32','i32'],(4,256,4))]
    for fn,args,constants in desc:
        names = fn.arg_names
        assert len(names)==len(args)+len(constants)
        sig = dict(zip(names,args+['constexpr']*len(constants)))
        src = ASTSource(fn,signature=sig,constexprs=dict(zip(names[len(args):],constants)))
        binary = triton.compile(src,target=target,options={'num_warps':4})
        assert '%BATCH:' in binary.asm['ttir']
        print(target, fn.__name__, len(binary.asm['hsaco']), 'runtime BATCH verified')


if __name__=='__main__':
    mode, path, arg=sys.argv[1:]
    assert os.environ.get('TRITON_INTERPRET')==('1' if mode=='compare' else '0')
    new=module(Path(path),'new_idx')
    if mode=='compare':
        compare(new,module(Path(arg),'ref_idx'))
    elif mode=='compile':
        compile_check(new,arg)
    else:
        raise ValueError(mode)
