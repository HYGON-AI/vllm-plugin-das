"""Standalone consumer for rank-encoded MQA output; GPU UNQUALIFIED.

Use only with the paired encoded producer. Raw logits need the original
mapping and must never be passed to this consumer. No runtime registration.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=('WIDTH','XROW'),
            do_not_specialize_on_alignment=('WIDTH','XROW'))
def _encoded_top511(X, Indices, Lengths, Out, WIDTH, XROW):
    row=tl.program_id(0).to(tl.int64)
    lane=tl.arange(0,512)
    idx=tl.load(Indices+row*512+lane)
    length=tl.load(Lengths+row)
    in_prefix=(idx>=0)&(idx<WIDTH)&(idx<length)
    value=tl.load(X+row*XROW+idx.to(tl.int64),in_prefix,other=-float('inf'))
    valid=in_prefix&(value!=-float('inf'))
    bits=value.to(tl.uint32,bitcast=True)
    # Rank packets contain no NaNs and already canonicalized original zeros.
    # Do not collapse encoded +0 (original +min-subnormal) with encoded -0.
    key=tl.where((bits&0x80000000)!=0,~bits,bits^0x80000000)
    packed=(key.to(tl.uint64)<<32)|(~idx.to(tl.uint32)).to(tl.uint64)
    ranked=tl.sort(tl.where(valid,packed,0),descending=True)
    selected=(~(ranked&0xffffffff).to(tl.uint32)).to(tl.int32)
    keep=(lane<511)&((ranked>>32)!=0)
    ordered=tl.sort(tl.where(keep,selected,2147483647),descending=False)
    tl.store(Out+row*511+lane,tl.where(ordered==2147483647,-1,ordered),lane<511)


def select_rank_encoded(scores, upper, *, producer_encoded=False):
    if producer_encoded is not True:
        raise ValueError('Explicit paired encoded-producer contract required')
    if (not scores.is_cuda or scores.ndim!=2 or scores.dtype!=torch.float32
            or scores.stride(1)!=1 or scores.stride(0)<scores.shape[1]
            or scores.shape[0]<=0 or scores.shape[1]<512
            or scores.shape[0]*scores.stride(0)>=2**31
            or upper.shape!=scores.shape[:1] or upper.device!=scores.device
            or upper.dtype not in (torch.int32,torch.int64) or not upper.is_contiguous()):
        raise ValueError('Unsupported encoded score layout; no raw-score fallback')
    properties=torch.cuda.get_device_properties(scores.device)
    if properties.gcnArchName.split(':')[0]!='gfx938' or properties.multi_processor_count!=64:
        raise ValueError('Standalone candidate targets gfx938/64CU')
    from lightop.fuse_topk_transform import topk_transform_ragged_v2
    rows,width=scores.shape
    lengths=upper.clamp(min=0,max=width).to(torch.int32)
    offsets=torch.zeros_like(lengths)
    indices=torch.empty((rows,512),device=scores.device,dtype=torch.int32)
    output=torch.empty((rows,511),device=scores.device,dtype=torch.int32)
    if _try_fast4(scores,lengths,offsets,indices,output,topk_transform_ragged_v2):
        return output
    topk_transform_ragged_v2(scores,lengths,out_offsets=offsets,out_indices=indices)
    _encoded_top511[(rows,)](scores,indices,lengths,output,width,scores.stride(0),num_warps=4)
    return output


import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path

_FAST4 = os.getenv('HCU_HY4_FLASH_TOP512_FAST4') == '1'
_FAST4_SHA = 'c6135fff90740b61345f95f2965aabf73d849ca40e129721c3a4631748eaad0a'
_FAST4_SEEN = set()
_FAST4_COUNTS = {}
_FAST4_SKIPS = {}


def _log_hit(reason, x, count):
    try:
        from vllm.distributed import get_pcp_group
        rank = get_pcp_group().rank_in_group
    except (ImportError, RuntimeError, AssertionError, AttributeError):
        rank = x.device.index
    print(f'HY4_TOP512_FAST4 {reason} pid={os.getpid()} rank={rank} '
          f'device={x.device.index} rows={x.shape[0]} width={x.shape[1]} count={count}',
          flush=True)


@lru_cache(maxsize=1)
def _native_fast4():
    p = Path(__file__).with_name('libhy4_top512_qualified.so')
    try:
        if hashlib.sha256(p.read_bytes()).hexdigest() != _FAST4_SHA:
            return None
        lib = ctypes.CDLL(str(p))
        fn = lib.hy4_topk
    except (OSError, AttributeError):
        return None
    vp = ctypes.c_void_p
    fn.argtypes = [ctypes.c_int, vp, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
                   vp, vp, vp, vp, vp]
    fn.restype = ctypes.c_int
    return lib, fn


def _try_fast4(x, lengths, offsets, ids, out, original):
    if not _FAST4:
        return False
    rows, width = x.shape
    def skip(reason):
        n = _FAST4_SKIPS.get(reason, 0) + 1
        _FAST4_SKIPS[reason] = n
        if n == 1:
            _log_hit('fallback=' + reason, x, n)
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if (not x.is_contiguous() or x.data_ptr() % 16 or not lengths.is_contiguous()
            or rows > 2048 or width < 16384 or width > 81920 or width % 64
            or torch.cuda.current_device() != x.device.index):
        return skip('layout')
    provider = _native_fast4()
    if provider is None:
        return skip('library')
    from .top511_single import _encoded_top511_single
    # No host readback of lengths or scratch in the steady state. All
    # buffers are allocated, written and consumed on the current stream.
    try:
        work = torch.empty((rows, 6147), dtype=torch.int32, device=x.device)
    except torch.OutOfMemoryError:
        return skip('scratch_oom')
    status = provider[1](3, x.data_ptr(), x.stride(0), rows, width,
                         lengths.data_ptr(), offsets.data_ptr(), ids.data_ptr(),
                         work.data_ptr(), torch.cuda.current_stream(x.device).cuda_stream)
    if status != 0:
        raise RuntimeError('HY4 Top512 fast4 HIP launch error %d' % status)
    _encoded_top511_single[(rows,)](x, ids, lengths, out, width, x.stride(0), 1, num_warps=4)
    key = (x.device.index, width >= 32768)
    count = _FAST4_COUNTS.get(key, 0) + 1
    _FAST4_COUNTS[key] = count
    # Validate both the first call and the first full chunk for each bucket.
    # Validate the final ordered packet, not an unordered set of 512 IDs.
    first = (key, rows >= 512)
    if first not in _FAST4_SEEN:
        check = torch.empty_like(out)
        original(x, lengths, out_offsets=offsets, out_indices=ids)
        _encoded_top511[(rows,)](x, ids, lengths, check, width, x.stride(0), num_warps=4)
        if not torch.equal(check, out):
            _log_hit('check=False', x, count)
            raise RuntimeError('HY4 Top512 fast4 ordered Top511 mismatch')
        _FAST4_SEEN.add(first)
        _log_hit('check=True', x, count)
    elif count == 1024 or count % 16384 == 0:
        _log_hit('active', x, count)
    return True
