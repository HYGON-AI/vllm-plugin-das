# SPDX-License-Identifier: Apache-2.0
"""Prepare an isolated copy of the qualified MQA path for scratch tests."""
import hashlib
from pathlib import Path
import shutil
import sys

FILES = {
    'indexpool_prefix_plan.py':'cdf72bd52bd71030e685429a8ef414ad6422e46f0a857a989851167ecc0c7f2c',
    'mqa_rank_adapter.py':'e57c2f70fa6fdb9240e1cac2cc69141650cf2374b2b8eb9b8fcf7b1e3e61d6c4',
    'mqa_rank_top511.py':'8592d300f0e6ac5b24e850528306e3a68cbed109f9dc536ae01ef24b5bb45e0c',
}


def change(src, old, new):
    if src.count(old) != 1:
        raise ValueError(old)
    return src.replace(old, new)


def stage(src, dest):
    if dest.exists():
        raise FileExistsError(dest)
    for name, sha in FILES.items():
        if hashlib.sha256((src/name).read_bytes()).hexdigest() != sha:
            raise ValueError(name)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns('__pycache__'))
    path = dest/'indexpool_prefix_plan.py'
    code = change(path.read_text(), '    metadata, score = api', '''    metadata, score = api
    from .mqa_rank_adapter import encoded_score, encoded_select
    mode = os.environ.get("HY4_MQA_SCRATCH", "off")
    if mode not in ("off", "meta", "reuse"):
        raise ValueError("invalid HY4_MQA_SCRATCH")
    fast = (score is encoded_score and select is encoded_select and mode != "off"
            and q.is_cuda and not torch.cuda.is_current_stream_capturing())
    scratch = None
    if fast and mode == "reuse":
        # No reuse across layers, devices or streams. Preserve empty owner holes.
        plan = tuple(plan)
        peak = max((min(chunk, b-a) for _, spans in plan for a,b,_ in spans), default=0)
        if 0 < peak <= 2048 and 16384 <= width <= 81920:
            from .mqa_rank_top511 import select_rank_encoded
            scratch = (torch.empty((peak,width), device=q.device, dtype=torch.float32),
                       upper.new_zeros(peak), upper.new_empty((peak,512)),
                       upper.new_empty((peak,6147)))''')
    code = change(code, 'metadata(lens, 64),', 'None if fast else metadata(lens, 64),')
    code = change(code, 'width, is_prefill=True)', '''width, is_prefill=True,
                               **({"_buffer": scratch[0][:lens.shape[0]]} if scratch else {}))''')
    code = change(code, '                groups[sl].copy_(select(logits, bounds, 511))', '''                if scratch:
                    select_rank_encoded(logits, bounds, producer_encoded=True,
                                        _scratch=scratch, _dest=groups[sl])
                else:
                    groups[sl].copy_(select(logits, bounds, 511))''')
    path.write_text(code)
    path = dest/'mqa_rank_adapter.py'
    code = change(path.read_text(), '*,is_prefill=False):', '*,is_prefill=False,_buffer=None):')
    code = change(code, '    output=torch.empty((rows,width),device=q.device,dtype=torch.float32)', '''    if _buffer is None:
        output=torch.empty((rows,width),device=q.device,dtype=torch.float32)
    else:
        if (_buffer.shape!=(rows,width) or _buffer.dtype!=torch.float32
                or _buffer.device!=q.device or not _buffer.is_contiguous() or _buffer.data_ptr()%16):
            raise ValueError('invalid MQA scratch')
        output=_buffer''')
    path.write_text(code)
    path = dest/'mqa_rank_top511.py'
    code = change(path.read_text(), '*, producer_encoded=False):','*, producer_encoded=False, _scratch=None, _dest=None):')
    code = change(code, '''    offsets=torch.zeros_like(lengths)
    indices=torch.empty((rows,512),device=scores.device,dtype=torch.int32)
    output=torch.empty((rows,511),device=scores.device,dtype=torch.int32)
    if _try_fast4(scores,lengths,offsets,indices,output,topk_transform_ragged_v2):''','''    work=None
    if _scratch is None:
        offsets=torch.zeros_like(lengths)
        indices=torch.empty((rows,512),device=scores.device,dtype=torch.int32)
        output=torch.empty((rows,511),device=scores.device,dtype=torch.int32)
    else:
        offsets, indices, work = (t[:rows] for t in _scratch[1:])
        output=_dest
        for t, shape in ((offsets,(rows,)),(indices,(rows,512)),(work,(rows,6147)),(output,(rows,511))):
            if t.shape!=shape or t.dtype!=torch.int32 or t.device!=scores.device or not t.is_contiguous():
                raise ValueError('invalid Top511 scratch')
    if _try_fast4(scores,lengths,offsets,indices,output,topk_transform_ragged_v2,work):''')
    code = change(code, 'ids, out, original):','ids, out, original, work=None):')
    code = change(code, '        work = torch.empty(', '        if work is None:\n            work = torch.empty(')
    path.write_text(code)
    for name in FILES:
        compile((dest/name).read_text(), name, 'exec')


if __name__ == '__main__':
    stage(*map(Path, sys.argv[1:]))
