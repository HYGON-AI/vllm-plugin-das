"""Replay the staged P16 leaves against real Core033 PCP layout code, on CPU."""
import ast
from dataclasses import dataclass, replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Iterator
from unittest.mock import patch

import numpy as np
import torch

from dg_mqa_replay import check, run as score_replay


def module(file):
    spec = importlib.util.spec_from_file_location(file.stem, file)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def core_api(folder):
    ns = dict(dataclass=dataclass, replace=replace, Iterator=Iterator, np=np, torch=torch,
              async_tensor_h2d=lambda a, **kw: torch.from_numpy(a))
    for file, pin in [
        ('pcp.py', '1478644dbdfabd1e0e597eb4fc2fa11f7a20b11e7fe6ba1428a72f6a10a695b5'),
        ('pcp_manager.py', '64cfcfc2f037a8ba7b253fbd633ada70179cf12a7d6df8f79558c76a981469f7'),
    ]:
        source = (folder/file).read_bytes()
        check(hashlib.sha256(source).hexdigest() == pin, 'wrong Core revision')
        root = ast.parse(source)
        root.body = [n for n in root.body if getattr(n, 'name', '') in
                     {'PCPTokenMapping', 'pcp_causal_gather', 'RankSegment', 'PCPManager'}]
        for n in root.body:
            if n.name == 'PCPManager':
                n.body = [f for f in n.body if getattr(f, 'name', '') in
                          {'replicated_requests', '_iter_rank_chunks', '_get_rank_segments',
                           '_reorder_segments', '_build_batch_layout'}]
        exec(compile(root, file, 'exec'), ns)
    return ns


def leaf(model, begin, gather):
    source = ast.parse((model/'compressed_indexer.py').read_text())
    cls = next(n for n in source.body if getattr(n, 'name', '') == 'FlashCompressedIndexer')
    fn = next(n for n in cls.body if getattr(n, 'name', '') == 'forward')
    start = next(i for i, x in enumerate(fn.body) if ast.unparse(x) == 'step = None')
    end = next(i for i, x in enumerate(fn.body) if 'prepare_pool_groups(' in ast.unparse(x))
    body = fn.body[start:end]
    branch = next(n for n in body if isinstance(n, ast.If))
    branch.body = [n for n in branch.body if not isinstance(n, ast.ImportFrom)]
    code = ast.parse('def replay(self,context,km,positions,keys): return cache_positions,cache_keys,step')
    code.body[0].body[:0] = body
    ns = dict(begin_index_step=begin, pcp_causal_gather=gather,
              CUDAGraphMode=NS(NONE=0, PIECEWISE=1), torch=torch)
    exec(compile(code, 'staged_pcp', 'exec'), ns)
    return ns['replay']


def exercise(core, model, lens):
    mod = module(model/'pcp_index_step.py')
    manager = core['PCPManager']()
    manager.pcp_world_size, manager.dcp_world_size = 16, 1
    manager.device = 'cpu'
    lengths = np.array(lens, dtype=np.int32)
    starts = np.concatenate(([0], lengths.cumsum())).astype(np.int32)
    _, sizes = manager._build_batch_layout(lengths, np.zeros_like(lengths),
                                           lengths > 0, starts)
    size = max(sizes)
    n = sum(lens)
    mapping = core['PCPTokenMapping'](
        torch.nn.functional.pad(manager._hidden_restore_idx, (0, 11)), torch.arange(n+11) < n)
    group = NS()
    core['get_pcp_group'] = lambda: group
    invoke = leaf(model, mod.begin, core['pcp_causal_gather'])
    cfg = NS(parallel_config=NS(prefill_context_parallel_size=16, enable_expert_parallel=True,
             tensor_parallel_size=1, data_parallel_size=1, pipeline_parallel_size=1,
             decode_context_parallel_size=1), additional_config=dict(
             hy4_flash_supernode16=True, hyv4_flash_dynamic_indexpool=True),
             use_v2_model_runner=True, attention_config=NS(hisparse_config=None),
             kv_transfer_config=NS(kv_role='kv_producer'), cache_config=NS(cache_dtype='fp8_ds_mla'),
             speculative_config=None)
    # W4A8 config.json text_config.layer_types, also matched by the captured CPU leaves.
    indexed = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}
    types = ['deepseek_sparse_attention' if i in indexed else 'sliding_attention' for i in range(42)]
    with patch.dict(os.environ, HY4_P_INDEX_STEP='1'):
        layers = [NS(_index_order=mod.resolve_order(cfg, types, f'model.layers.{i}.self_attn.indexer'))
                  for i, t in enumerate(types) if t != 'sliding_attention']
    check([l._index_order for l in layers] == [(i,12) for i in range(12)], 'wrong index order')
    ctx = NS(additional_kwargs={})
    km = NS(pcp=mapping)
    counts = [0, 0]
    # Distinct coordinates on all axes, non-contiguous slice, same storage
    # reused with different contents on successive forwards.
    pos = torch.empty(16, 3, size+3, dtype=torch.long)[:, :, :size]
    keys = torch.empty(16, size, 2, dtype=torch.bfloat16)
    def gather(x, dim):
        idx = int(x.dtype == torch.long)
        counts[idx] += 1
        src = pos.transpose(1, 2) if idx else keys
        check(dim == 0 and torch.equal(x, src[rank]), 'wrong rank or source')
        return src.flatten(0, 1)
    group.all_gather = gather
    for j, (mode, capture, expected) in enumerate(((0,False,1),(1,False,1),(2,False,12),(1,True,12))):
        ctx.cudagraph_runtime_mode = mode
        xyz = torch.arange(n*3).reshape(n, 3) + j*10**6
        pos.copy_(xyz[manager._padded_gather_idx].view(16, size, 3).transpose(1, 2))
        real = torch.nn.functional.pad(xyz.T, (0, 11))
        counts[:] = [0,0]
        with patch.object(torch.cuda, 'is_current_stream_capturing', return_value=capture), \
                patch.object(torch.cuda, 'current_stream', return_value=NS(cuda_stream=7)):
            for rank in range(16):
                for i, layer in enumerate(layers):
                    keys.fill_(i+1)
                    restored, actual_keys, step = invoke(layer, ctx, km, pos[rank], keys[rank])
                    check(torch.equal(real, restored), 'coordinates or padding changed')
                    check(bool((actual_keys[:n] == i+1).all()) and not actual_keys[n:].any(),
                          'layer keys not refreshed')
                    check((step is not None) == (expected == 1), 'wrong mode')
                check(not ctx.additional_kwargs, 'forward data leaked')
        check(counts == [16*12, 16*expected], 'wrong number of collectives')
    return dict(tokens=n, padded_rows=size, ranks=16, layers=12, modes=4, exact=True)


if __name__ == '__main__':
    variants, core_folder, wheel = map(Path, sys.argv[1:])
    core = core_api(core_folder)
    for trial in ('p4rmap', 'p4drmap'):
        for bucket, cases, width in [('256k', [[4744], [4736, 4736, 4736, 4736, 4737]], 25920),
                                     ('1m', [[17800, 17790, 5370], [1, 0, 13, 40946]], 76672)]:
            model = variants/f'{trial}_{bucket}_ef0832/adapter_extension/src/hcu_vllm_das/models/hy_v4_flash'
            record = dict(trial=trial, bucket=bucket, device='cpu',
                          layouts=[exercise(core, model, lens) for lens in cases])
            if trial == 'p4drmap':
                mod = module(model/'pcp_index_step.py')
                step = mod.IndexStep(torch.arange(9), object(), 0, lambda x, mapping: x)
                record['scores'] = score_replay(model, wheel, width, step=step)
            print(json.dumps(record), flush=True)
