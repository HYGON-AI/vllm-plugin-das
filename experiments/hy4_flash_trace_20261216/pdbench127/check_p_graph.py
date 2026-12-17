"""CPU-only validation against the actual vLLM PCP partition methods."""
import ast
import json
import sys
from pathlib import Path
import itertools
import numpy as np

from p_graph_policy import local_extent, OLD, WIDE, wide_argv


def manager(source):
    tree=ast.parse(source.read_text())
    cls,=[x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='PCPManager']
    required={'get_batch_shape_for_dispatch','_iter_rank_chunks','replicated_requests'}
    methods=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in required]
    assert len(methods)==len(required)
    ctx={'np':np}
    exec('from __future__ import annotations\n'+ast.unparse(ast.Module(body=methods,type_ignores=[])),ctx)
    return type('CPUShape',(),{**{k:ctx[k] for k in required},'pcp_world_size':16,
                         'dcp_world_size':1,'shard_decode_requests':False})()


def run(source,command):
    m=manager(source)
    raw=json.loads(command.read_text())
    out=wide_argv(raw)
    assert [x for x,(a,b) in enumerate(zip(raw,out)) if a!=b]==[raw.index('--compilation-config')+1]
    assert WIDE[:len(OLD)]==OLD and max(WIDE)*16==40960 and sorted(set(WIDE))==WIDE
    groups=[[4729],[4744],[17724],[40960],[1024,39936],[42,379,148,40000],[1],[31],[32],[33]]
    hot=0
    for n in range(1,9):
        for lengths in itertools.product((4729,4744),repeat=n):
            groups.append(list(lengths))
    groups.extend([[17724]*n for n in (1,2)])
    for lengths in groups:
        _,v=m.get_batch_shape_for_dispatch(np.array(lengths),np.ones(len(lengths),dtype=bool))
        assert local_extent(lengths)==v
        if min(lengths)>=4729 and max(lengths)<=17724:
            assert v>max(OLD)
            assert min(k for k in WIDE if k>=v)/v <1.04
            hot+=1
    print(len(groups),'PCP16 dispatch comparisons passed;',hot,'representative patterns below 4% padding')
    print('Changed only the capture sizes in the launch arguments:',WIDE)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
