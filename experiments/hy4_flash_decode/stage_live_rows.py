# SPDX-License-Identifier: Apache-2.0
"""Stage per-EP masks in the TP2 graph, independent of the scalar DP activity flag."""

import shutil
import sys
from pathlib import Path

from stage_d8_peer import LIB, OWNER, ROOT, change, checked

PHASE = "6c90adea23d55b8134281868e870692ae0552e4703e906a7f3e0d86a3388c841"
D65 = "9ef7265d7cd7f59d3bb36e1dae64fdcbb75ca6780ebdf7cbcd275504b72d0e42"
OWN = "99c37fc0bbceb616b05251cb5c02297fa2b9cb867fb841c581d227f87ea3d169"
COUNTS = """def live_rows(actual, padded, rank):
    if rank not in (0,1) or not 0 <= actual <= padded <= 128:
        raise ValueError((actual,padded,rank))
    per_peer = (padded + 1)//2
    return max(0,min(per_peer, actual - rank*per_peer))
"""


def patch(source, target):
    checked(source / LIB, D65)
    phase = "deepep1536_phase.py"
    s = checked(source / ROOT / phase, PHASE).decode()
    s = change(
        s,
        "        for method in methods:\n            method._active_mask = mask",
        """        from vllm.distributed import get_tensor_model_parallel_rank
        tp_rank = get_tensor_model_parallel_rank()
        row_mask = torch.ones((64,1),dtype=torch.bool,device=runner.device)
        for method in methods:
            method._active_mask = mask
            method._tp2_valid_rows = row_mask""",
    )
    s = change(
        s,
        "                previous_mask = mask.clone()",
        """                previous_mask = mask.clone()
                old_rows = row_mask.clone()
                row_mask.zero_()""",
    )
    s = change(
        s,
        "                    mask.copy_(previous_mask)",
        """                    mask.copy_(previous_mask)
                    row_mask.copy_(old_rows)""",
    )
    s = change(
        s,
        "            mask.fill_(not dummy or profile)",
        """            mask.fill_(not dummy or profile)
            if dummy:
                row_mask.fill_(profile)""",
    )
    s = change(
        s,
        "            mask.fill_(batch.num_reqs > 0)",
        """            mask.fill_(batch.num_reqs > 0)
            n=live_rows(batch.num_tokens,batch.num_tokens_after_padding,tp_rank)
            row_mask.zero_()
            if n:
                row_mask[:n].fill_(True)""",
    )
    s += "\n\n" + COUNTS
    own = checked(source / ROOT / OWNER, OWN).decode()
    own = change(
        own,
        "rows = active.expand(x.shape[0], 1)",
        """if x.shape[0] > self._tp2_valid_rows.shape[0]:
                    raise RuntimeError('Unexpected local MoE row count')
                rows = self._tp2_valid_rows[:x.shape[0]]""",
    )
    mega = source / ROOT / "d8mega.py"
    if mega.resolve() != mega:
        raise ValueError(mega)
    m = change(mega.read_text(), repr(str(source / LIB)), repr(str(target / LIB)))
    m = change(
        m,
        "self.logged=False",
        """self.logged=False
        self.diag = str(ep.rank_in_group) + ' ' + str(getattr(layer,'layer_name','?'))""",
    )
    m = change(
        m,
        '"D8 nonfinite dispatch"',
        'f"T2 live-row nonfinite rank layer {self.diag} rows {n}"',
    )
    return {phase: s, OWNER: own, "d8mega.py": m}


def stage(work, src, dest):
    if any(not t.isidentifier() or t.startswith("_") for t in (src, dest)):
        raise ValueError((src, dest))
    a, b = work / src, work / dest
    files = patch(a, b)
    for n, t in files.items():
        compile(t, n, "exec")
    shutil.copytree(
        a, b, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    for n, t in files.items():
        p = b / ROOT / n
        if p.resolve() != p:
            raise ValueError(p)
        p.write_text(t)


if __name__ == "__main__":
    stage(Path(sys.argv[1]).resolve(), *sys.argv[2:])
