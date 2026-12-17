"""CPU replay of pinned Core staging methods, with NumPy standing in for UVA."""
import argparse
import ast
import csv
from hashlib import sha256
import os
from pathlib import Path
from random import Random
from statistics import median, quantiles
import sys
from time import perf_counter_ns
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
from hcu_vllm_das.models import hy_v4_flash
from hcu_vllm_das.models.hy_v4_flash import packed_ids as hooks

CORE_SHA = 'e8789b87f4185c0805bd8e2a39b50581e882102bc852ab7e6e1963af7115a475'
CASES = ((103680,3),(103680,4),(103680,5),(306688,2),(306688,3))
MODES = ('core','array','native','chunks')


def pinned(core):
    source = core.read_bytes()
    if sha256(source).hexdigest() != CORE_SHA:
        raise ValueError("unreviewed buffer_utils.py")
    classes = {c.name:c for c in ast.parse(source).body if isinstance(c, ast.ClassDef)}
    torch = NS(Tensor=type(None), int32=np.int32)

    def extract(cls,name):
        fn = next(f for f in classes[cls].body if isinstance(f,ast.FunctionDef) and f.name==name)
        scope = {'torch':torch,'np':np,'Iterable':list}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(core),'exec'),scope)
        return scope[name]

    class Buffer:
        def __init__(self, shape, dtype):
            self.cpu = self.np = np.empty(shape,dtype)

        def uva(self, n):
            return self.np[:n]

    class Pool:
        copy_to_uva = extract('UvaBufferPool','copy_to_uva')

        def __init__(self):
            self.dtype = np.int32
            self.max_concurrency = 2
            self._curr = 0
            self._buffer_cls = Buffer
            self._uva_bufs = [Buffer(1,self.dtype) for _ in range(2)]

    class Stage:
        stage_write = extract('StagedWriteTensor','stage_write')
        clear_staged_writes = extract('StagedWriteTensor','clear_staged_writes')

        def __init__(self):
            self.dtype = np.int32
            self._staged_write_starts = []
            self._staged_write_indices = []
            self._staged_write_contents = []
            self._staged_write_cu_lens = []
            self._staged_write_max_len = 0
            self.write_contents = Pool()

        def run(self,batch):
            t0 = perf_counter_ns()
            for i,row in enumerate(batch):
                self.stage_write(i,0,row)
            t1 = perf_counter_ns()
            out = self.write_contents.copy_to_uva(self._staged_write_contents)
            t2 = perf_counter_ns()
            self.clear_staged_writes()
            return out, (t2-t1)/1e6, (perf_counter_ns()-t0)/1e6

    records = Mock()
    return Stage, {'vllm.v1.worker.gpu.buffer_utils':NS(StagedWriteTensor=Stage,UvaBufferPool=Pool),
                   'torch':torch, 'vllm.logger':NS(init_logger=records),
                   'vllm.v1.worker.gpu.model_runner':NS(GPUModelRunner=NS)}


def runner(stage):
    return NS(req_states=NS(all_token_ids=stage))


def setup(stage,mode):
    if mode != 'core':
        if not hooks.bind_packed_ids(runner(stage),native=mode=='native',chunks=mode=='chunks'):
            raise RuntimeError('staging hook rejected')
    return stage


def validate(stage,logger):
    if not __debug__:
        raise RuntimeError('do not disable checks')
    from hcu_vllm_das.models.hy_v4_flash._hy4_ids import pack

    class Other(int):
        pass

    assert pack([]) == b''
    assert pack((123,)) is None
    assert np.frombuffer(pack([0,2**31-1]), np.int32).tolist() == [0,2**31-1]
    for value in (-1,1<<31,1<<32,1<<128,-(1<<128),False,4.5,None,Other(7),np.int32(3)):
        assert pack([1]*8192+[value]) is None
    p = NS(prefill_context_parallel_size=16, data_parallel_size=1,
           tensor_parallel_size=1, enable_expert_parallel=True)
    cfg = NS(use_v2_model_runner=True, parallel_config=p,
             model_config=NS(hf_text_config=NS(model_type='hy_v4_flash')))
    target = stage()
    ctx = NS(vllm_config=cfg,worker=NS(model_runner=runner(target)))
    pool = target.write_contents
    with patch.dict(os.environ, HCU_HY4_FLASH_P_PACKED_IDS='native'):
        with patch.object(p,'prefill_context_parallel_size',8):
            hooks._bind_prefill(ctx)
            assert 'copy_to_uva' not in vars(pool)
        with patch.object(pool,'dtype',np.float32):
            try:
                hooks._bind_prefill(ctx)
            except RuntimeError:
                pass
            else:
                raise AssertionError('unsupported dtype accepted')
        hooks._bind_prefill(ctx)
        hooks._bind_prefill(ctx)
        assert not hooks.bind_packed_ids(runner(target))
    assert not pool._hy4_pack_seen
    baseline = stage()
    for batch in ([],[[1]*8191],[[1]*8191+[-1]],[[1]*8192],[[0,2147483647]*8192],
                  [[3]*4096,[7]*4096],[[8]*17001,[5]*50000],[[False]*8192],[[Other(7)]*9000]):
        first = pool._curr
        expected = baseline.run(batch)[0]
        actual = target.run(batch)[0]
        assert pool._curr == baseline.write_contents._curr == (first+1)%2
        assert np.array_equal(expected,actual) and actual.dtype==np.int32
        assert actual.base is pool._uva_bufs[pool._curr].np
        assert not target._staged_write_contents
    assert pool._hy4_pack_seen and logger.return_value.info.call_count == 1
    untouched = stage().write_contents
    assert 'copy_to_uva' not in vars(untouched)
    staged = setup(stage(),'chunks')
    assert hooks.bind_packed_ids(runner(staged),chunks=True)
    assert not hooks.bind_packed_ids(runner(staged),native=True)
    src = [5]*10000
    staged.stage_write(5,3,src)
    src[0]=777
    assert staged._staged_write_contents.payload()[0]==5
    staged.stage_write(4,11,[7]*9000)
    assert staged._staged_write_contents.payload().tolist()==[5]*10000+[7]*9000
    assert staged._staged_write_cu_lens==[10000,19000]
    assert staged._staged_write_starts==[3,11] and staged._staged_write_indices==[5,4]
    staged._staged_write_contents.append(-1)
    assert staged._staged_write_contents.payload()[-1]==-1
    staged.clear_staged_writes()
    for batch in ([[0]*10000,[1]*9000],[[8]*8193,[3,-7],[9]*8193],[[3]*9000,[False]*9000],
                  [[7]*20000,[Other(6)]*8193],[[5]*8192, [4.2]*9000], [[0,2**31-1]*8192]):
        start = staged.write_contents._curr
        expected = baseline.run(batch)[0]
        actual = staged.run(batch)[0]
        assert np.array_equal(actual,expected) and actual.dtype==np.int32
        assert staged.write_contents._curr==(start+1)%2
        assert not staged._staged_write_contents
    assert staged.write_contents._hy4_pack_seen
    a = target.run([[6]*8192])[0]
    b = target.run([[9]*19000])[0]
    assert not np.shares_memory(a,b) and np.all(a==6) and np.all(b==9)
    with patch.object(type(pool), 'copy_to_uva', side_effect=ValueError('test')) as core:
        try:
            pool.copy_to_uva([4]*8192)
        except ValueError:
            pass
        else:
            raise AssertionError('Core error swallowed')
        core.assert_called_once()


def bench(stage, out):
    rng = np.random.default_rng(1612)
    order = Random(161217)
    w = csv.writer(out,lineterminator='\n')
    w.writerow(['python','numpy','tokens','new_rows','round','order','mode','copy_ms','stage_ms'])
    for n,c in CASES:
        full = rng.integers(0,120000,(c,n),dtype=np.int32)
        batch = full.tolist()
        cases = {m:setup(stage(),m) for m in MODES}
        times = {m:[] for m in MODES}
        for i in range(-3,15):
            seq = list(cases)
            order.shuffle(seq)
            for pos,m in enumerate(seq):
                val,copy,elapsed = cases[m].run(batch)
                assert val.dtype==np.int32 and np.array_equal(val,full.reshape(-1))
                w.writerow([sys.version.split()[0],np.__version__,n,c,i,pos,m,copy,elapsed])
                if i>=0:
                    times[m].append((copy,elapsed))
        for m in MODES:
            stats = [(round(median(v),3),round(quantiles(v,n=100,method='inclusive')[94],3))
                     for v in zip(*times[m])]
            print(c,n,m,stats,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('core',type=Path)
    p.add_argument('extension_dir',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    hy_v4_flash.__path__.insert(0,str(a.extension_dir.resolve()))
    stage,mocks = pinned(a.core)
    with patch.dict(sys.modules, mocks):
        validate(stage,mocks['vllm.logger'].init_logger)
        print('PASS choice, exact dtype and order, fallback, growth, rotation, isolation and no retry')
        with a.output.open('x') as f:
            bench(stage, f)


if __name__=='__main__':
    main()
