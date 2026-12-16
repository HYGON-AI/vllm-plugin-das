"""CPU-only comparison of the exact Core UVA staging methods with CPU stand-ins."""
import argparse
import ast
from functools import partial
import json
import statistics
from pathlib import Path
from random import Random
import time
from types import SimpleNamespace as NS, MethodType

import numpy as np
from hcu_vllm_das.models.hy_v4_flash.packed_ids import _packed_or_original, _packed_copy_to_uva


def trial(core):
    source = (core/'vllm/v1/worker/gpu/buffer_utils.py').read_text()
    def method(cls, name):
        node = next(c for c in ast.parse(source).body if isinstance(c,ast.ClassDef) and c.name==cls)
        fn = next(f for f in node.body if isinstance(f,ast.FunctionDef) and f.name==name)
        env={'torch':NS(Tensor=type(None)), 'np':np, 'Iterable':list}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(core),'exec'),env)
        return env[name]
    class Buf:
        def __init__(self,shape,dtype):
            self.cpu=self.np=np.empty(shape,dtype)
        def uva(self,n):
            return self.np[:n]
    class Pool:
        copy_to_uva=method('UvaBufferPool','copy_to_uva')
        def __init__(self):
            self.dtype=np.int32;self.max_concurrency=2;self._curr=0
            self._buffer_cls=Buf
            self._uva_bufs=[Buf(1,self.dtype) for _ in range(2)]
    class Staged:
        stage_write=method('StagedWriteTensor','stage_write')
        clear_staged_writes=method('StagedWriteTensor','clear_staged_writes')
        def __init__(self,packed):
            self._staged_write_starts=[]
            self._staged_write_indices=[]
            self._staged_write_contents=[]
            self._staged_write_cu_lens=[]
            self._staged_write_max_len=0
            self.pool=Pool()
            if packed:self.pool.copy_to_uva=MethodType(_packed_copy_to_uva,self.pool)
        def run(self,batch):
            for i,row in enumerate(batch):
                self.stage_write(i,0,row)
            out=self.pool.copy_to_uva(self._staged_write_contents)
            self.clear_staged_writes()
            return out
    base,new=Staged(False),Staged(True)
    seed=Random(20261216)
    for row in [[],[1]*8191,[-1]*8192,[1<<31]*8192,[1<<32]*8192,
                [1.5]*8192,[None]*10000, np.array([1,2],np.int32)]:
        assert _packed_or_original(row) is row
    for n in [32,8192,8193,16384,32000,105985,309249]:
        rows=[[seed.randrange(170000) for _ in range(n)]]
        rows[0][0:2]=[0,2**31-1]
        for batch in [rows,rows*3,[[-1],rows[0]]]:
            expected=base.run(batch).copy()
            actual=new.run(batch)
            assert base.pool._curr==new.pool._curr
            assert np.array_equal(actual,expected)
            assert np.array_equal(actual,np.concatenate(batch))
            assert actual.dtype==expected.dtype==np.int32
    print('STAGING_EQ_PASS')
    for n,c in [(105985,1),(309249,1),(105985,8),(309249,2)]:
        batch=[[seed.randrange(170000) for _ in range(n)] for _ in range(c)]
        cases=[('ordinary',base),('packed',new)]
        times={k:[] for k,_ in cases}
        for _ in range(11):
            seed.shuffle(cases)
            for name,case in cases:
                t=time.perf_counter()
                val=case.run(batch)
                times[name].append((time.perf_counter()-t)*1000)
        ms={k:round(statistics.median(v[1:]),3) for k,v in times.items()}
        print('STAGING_RESULT',json.dumps(dict(n=n,requests=c,median_ms=ms)))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('core', type=Path)
    trial(parser.parse_args().core)
