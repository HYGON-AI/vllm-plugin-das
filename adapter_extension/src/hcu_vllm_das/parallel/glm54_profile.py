# SPDX-License-Identifier: Apache-2.0
"""Optional rank-local C4 suffix profile. Never include this replay in benchmark data."""
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path

import torch

_active = None
_gemms = []


def grouped(ids,counts):
    if _active is not None:
        _gemms.append((len(ids),list(counts),(ids>=0).sum()))


def region(kind, *shape):
    if _active is None:
        return nullcontext()
    return torch.profiler.record_function("C4/" + kind + "/" + "/".join(map(str,shape)))


def receipt(ids, counts, mask, rank):
    if _active is not None:
        # Exclude the local peer from the outbound link payload. Keep the
        # reduction on the device and fetch the scalar only after profiling.
        _active.append((len(ids), list(counts), (ids>=0).sum(),
                        mask.sum(),mask[:,rank].sum()))


@contextmanager
def capture(rank, rows):
    global _active
    root = Path(os.environ["GLM54_C4_TRACE"])
    path = root / f"prefill-{rows}-rank{rank}"
    if _active is not None or path.with_suffix(".json.gz").exists():
        raise RuntimeError("refusing to overwrite a profile")
    device = torch.cuda.current_device()
    torch.cuda.synchronize()
    _active = []
    _gemms.clear()
    try:
        with torch.profiler.profile(record_shapes=True, with_stack=False) as prof:
            with region("prefill",rows,rank):
                yield
                torch.cuda.synchronize()
        prof.export_chrome_trace(str(path.with_suffix(".json.gz")))
        info = dict(rows=rows,rank=rank,device=device,pid=os.getpid(),torch=torch.__version__,
                    hip=torch.version.hip,receipts=[
                        dict(received=m,aligned=counts,valid=int(n),outbound=int(sent)-int(local),local=int(local))
                        for m,counts,n,sent,local in _active])
        info["groups"] = [dict(received=m,aligned=counts,valid=int(n)) for m,counts,n in _gemms]
        path.with_suffix(".meta.json").write_text(json.dumps(info))
        print(f"GLM54_C4 TRACE rank={rank} rows={rows} receipts={len(_active)}",flush=True)
    finally:
        _active = None
        _gemms.clear()
