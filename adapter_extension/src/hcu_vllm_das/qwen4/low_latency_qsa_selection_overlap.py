# SPDX-License-Identifier: Apache-2.0
"""Explicit idle-worker export of persistent per-layer selected-index buffers.

No inference hook, cached result, extra graph kernel, or steady-path work. The
caller supplies the target/draft row counts after a known BS1 learned-MTP run.
Compare pointers and hashes across real requests before qualifying snapshots.
"""
from pathlib import Path
import hashlib
import json
import time
import torch


def snapshot(worker, directory, target_rows=3, draft_rows=1):
    if target_rows not in (1,2,3,4) or draft_rows not in (1,2,3,4):
        raise ValueError('Explicit row counts must be between one and four')
    root = Path('/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112').resolve()
    destination = Path(directory).resolve()
    if not destination.is_relative_to(root):
        raise ValueError('Qwen4 snapshot directory must be within this experiment root')
    destination.mkdir(parents=True, exist_ok=False)
    runner = worker.model_runner
    models = [('target',runner.get_model(),target_rows)]
    draft = runner.get_draft_model()
    if draft is not None:
        models.append(('draft',draft,draft_rows))
    rows = []
    pointers = set()
    for scope,model,count in models:
        for name,layer in model.named_modules():
            tensor = getattr(layer,'topk_indices_buffer',None)
            if not isinstance(tensor,torch.Tensor):
                continue
            if tensor.ndim != 2 or tensor.shape[1] != 2051 or tensor.shape[0] < count:
                raise ValueError(f'Unexpected selection buffer {scope}/{name}: {tensor.shape}')
            pointer = tensor.data_ptr()
            if pointer in pointers:
                raise ValueError('Per-layer selection buffers alias; source attribution needs review')
            pointers.add(pointer)
            cpu = tensor[:count].detach().to('cpu',copy=True).contiguous()
            digest = hashlib.sha256(cpu.numpy().tobytes()).hexdigest()
            path = destination/(str(len(rows))+'-'+scope+'.pt')
            torch.save(dict(scope=scope,name=name,indices=cpu,source_ptr=pointer,
                            rows_copied=count,sha256=digest),path)
            valid = [set(int(x) for x in row if x >= 0) for row in cpu.tolist()]
            pairs = []
            for a in range(count):
                for b in range(a+1,count):
                    intersection = len(valid[a]&valid[b]); union = len(valid[a]|valid[b])
                    pairs.append(dict(a=a,b=b,ordered_equal=bool(torch.equal(cpu[a],cpu[b])),
                        set_equal=valid[a]==valid[b],intersection=intersection,union=union,
                        overlap_of_smaller=intersection/max(1,min(len(valid[a]),len(valid[b]))),
                        jaccard=intersection/max(1,union)))
            rows.append(dict(scope=scope,name=name,source_ptr=pointer,buffer_shape=list(tensor.shape),
                rows_copied=count,sha256=digest,path=str(path),valid_unique=[len(s) for s in valid],pairs=pairs))
    report = dict(time=time.strftime('%F %T'),buffers=rows,
        scope='Read-only persistent per-layer selected-index buffers, explicit rows after known completed BS1 request. Hash changes and caller workload establish provenance; no claim about every decode step or arbitrary request distributions.')
    (destination/'manifest.json').write_text(json.dumps(report,indent=2))
    return report
