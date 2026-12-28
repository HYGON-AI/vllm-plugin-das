"""Private PCP4 P score-plan adapter for the GPU-qualified rank epilogue."""
import ctypes
from functools import lru_cache
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path

import torch

LIB_SHA='1292cddbb008c0438febdf232a1e33ba858e697ec0a0f9e5e4e7c952b0aba35c'
_reported=False


@lru_cache(maxsize=1)
def _provider():
    root=Path(os.environ['HCU_HY4_FLASH_MQA_RANK_ROOT'])
    if not root.is_absolute():raise ValueError('Absolute qualified MQA library root required')
    if not metadata.version('deepgemm').endswith('g00880b'):
        raise ValueError('Installed DeepGEMM differs from operator qualification')
    if json.loads((root/'gpu_exit.json').read_text())['status']!='passed_operator_only':
        raise ValueError('Missing successful operator qualification')
    cases=json.loads((root/'gpu_result.json').read_text())
    if len(cases)!=4 or not all(all(c[k] is True for k in (
            'source_version_exact_provider_match','encoded_bits_exact','Top511_exact',
            'sampled_FP32_MQA_passed')) and c['changed_graph_replays']==2 for c in cases):
        raise ValueError('Incomplete MQA operator qualification')
    library=root/'encoded/kernel.so'
    if hashlib.sha256(library.read_bytes()).hexdigest()!=LIB_SHA:
        raise ValueError('Qualified MQA encoded library changed')
    lib=ctypes.CDLL(str(library))
    fn=lib.hy4_mqa_rank;fn.restype=ctypes.c_int
    fn.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*3+[ctypes.c_void_p]
    return lib,fn


def encoded_score(q_pair,cache,weights,lengths,table,schedule,width,indices=None,*,is_prefill=False):
    q,scales=q_pair
    rows=q.shape[0]
    if (scales is not None or indices is not None or is_prefill is not True
            or q.shape!=(rows,1,16,128) or q.dtype!=torch.float8_e4m3fn or not q.is_contiguous()
            or not q.is_cuda or not 0<rows<=65535 or not 512<=width<=81920 or width%64
            or cache.ndim!=4 or cache.shape[1:]!=(64,1,132) or cache.dtype!=torch.uint8
            or not cache.is_contiguous() or cache.shape[0]<=0
            or weights.shape!=(rows,16) or weights.dtype!=torch.float32 or not weights.is_contiguous()
            or lengths.shape!=(rows,1) or lengths.dtype!=torch.int32 or not lengths.is_contiguous()
            or table.shape!=(rows,width//64) or table.dtype!=torch.int32 or table.stride(1)!=1
            or rows>1 and table.stride(0)!=0
            or any(t.device!=q.device for t in (cache,weights,lengths,table))):
        raise ValueError('Rank epilogue requires the qualified H16/page64 shared-prefix layout')
    properties=torch.cuda.get_device_properties(q.device)
    if properties.gcnArchName.split(':')[0]!='gfx938' or properties.multi_processor_count!=64:
        raise ValueError('Qualified MQA hardware mismatch')
    _,fn=_provider()
    output=torch.empty((rows,width),device=q.device,dtype=torch.float32)
    with torch.cuda.device(q.device):
        code=fn(q.data_ptr(),cache.data_ptr(),weights.data_ptr(),lengths.data_ptr(),table.data_ptr(),
                output.data_ptr(),rows,width,cache.shape[0],torch.cuda.current_stream(q.device).cuda_stream)
    if code:raise RuntimeError(f'Rank MQA launch failed:HIP{code}')
    global _reported
    if not _reported:
        print(f'HY4 MQA rank epilogue active pid={os.getpid()} rows={rows} width={width}',flush=True)
        _reported=True
    return output


def encoded_select(scores,bounds,budget):
    if budget!=511:raise ValueError('Qualified rank consumer requires Top511')
    from .mqa_rank_top511 import select_rank_encoded
    return select_rank_encoded(scores,bounds,producer_encoded=True)


def paired_api(api,select):
    mode=os.environ.get('HCU_HY4_FLASH_MQA_RANK_EPILOGUE','0')
    if mode not in ('0','1'):raise ValueError('MQA rank epilogue flag must be0or1')
    if mode=='0':return api,select
    return (api[0],encoded_score),encoded_select
