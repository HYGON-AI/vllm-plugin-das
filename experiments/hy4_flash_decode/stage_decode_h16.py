# SPDX-License-Identifier: Apache-2.0
"""Build a standalone EP8 diagnostic with the operator team's local 16-head scorer."""

import shutil
import sys
from pathlib import Path

from stage_d8_peer import LIB, ROOT, change, checked

SCORES = "861dd75f075162559de6d29f67bbb7a554efbbe6d250c9158e0952ece98e28a8"
FINISH = "6166416d4bebc436d79bcc353ac62fa5ab27da572143aaa3fa85a12267c02470"
HIP = "fa8404125d7276866ce93df11380cf14e6e51ec4670fe16ffb80f88736239e2b"
INDEX = "b43eec63d50d012a19e6e7a96d8801efb3ee91f52c7bb22cb1fbf082b3f72ea5"
MEGA = "2ceafcf080e0d5a5cc1fb3819e62d752518754d33287eb820e8ad4d4baaa37fb"
SHELL = "5ef4ef83e78ea5dcd80f920bcd07882c886bf78f04f09fa82ab0c7568604f0b4"

BRANCH = """        # Bound the score width by the existing graph bank, including replay.
        # No use of current request lengths on the host. Preserve cache writes.
        capture16 = torch.cuda.is_current_stream_capturing()
        full16 = capture16 and context.cudagraph_runtime_mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)
        if capture16 and not hasattr(self,"_h16_mode_seen"):
            self._h16_mode_seen = True
            print("HY4_H16_LAYOUT", os.getpid(), tokens, context.cudagraph_runtime_mode,
                  self.num_heads, self.group_budget, self.ratio, self.use_mx_scales, km.pcp is None,
                  cache.shape, cache.stride(), km.block_table.shape, quant_q.dtype, owner.dtype,
                  logical.dtype, live.dtype, output.shape, output.dtype, self.logits_budget, flush=True)
        if (self.num_heads == 16 and self.ratio == 4 and self.group_budget == 511
                and not self.use_mx_scales and km.pcp is None
                and full16 and self._hcu_fullgraph_capture_bound is None
                and 0 < tokens <= 96 and tokens % 6 == 0
                and output[:tokens].shape == (tokens, 2048)
                and output[:tokens].is_contiguous() and output.dtype == torch.int32
                and logical.is_contiguous() and live.is_contiguous()):
            bound = scoring_max_seq_len(self, self.max_model_len)
            width16 = cdiv(bound, self.ratio * POOL_PAGE_SIZE) * POOL_PAGE_SIZE
            if (0 < bound <= self.max_model_len and width16 >= 512
                    and self.logits_budget >= tokens * width16):
                from ._h16_scores import supports, score
                from ._h16_finish import choose
                query16 = quant_q.reshape(tokens, 16, 128)
                weights16 = self.head_weight_projection(hidden_states)[0][:tokens].float()
                weights16 = weights16 * (self.num_heads**-0.5 * 128**-0.5)
                weights16 = weights16 * scales_q.reshape(tokens, 16)
                arguments = (query16, cache, weights16, upper, km.block_table, owner, width16, 3)
                if supports(*arguments):
                    scores = score(*arguments)
                    choose(scores, upper, logical, live, output[:tokens])
                    if torch.cuda.is_current_stream_capturing():
                        print("HY4_H16_FULL", os.getpid(), tokens, width16, cache.stride(0), flush=True)
                    return output
"""


def stage(work, tree="d8index19"):
    if not tree.isidentifier() or tree.startswith("_"):
        raise ValueError(tree)
    src = work / "d8verified"
    dst = work / tree
    peer = work.parent / "peer30"
    vendor = peer / "s7/ep8pack46/adapter_extension/src" / ROOT
    lib = peer / "s7full/mqa19/index19.so"
    checked(lib, HIP)
    checked(src / LIB, MEGA)
    output = work / f"go{tree}.sh"
    if any(p.exists() or p.is_symlink() for p in (output, dst)):
        raise FileExistsError(dst)
    script = change(
        checked(work / "god8native30.sh", SHELL).decode(),
        "$PWD/d8verified",
        f"$PWD/{tree}",
    )
    model = src / ROOT
    mega = (model / "d8mega.py").read_text()
    index = checked(model / "compressed_indexer.py", INDEX).decode()
    marker = "        heads = 32 if self.num_heads <= 32 else 64\n"
    files = {
        "compressed_indexer.py": change(index, marker, BRANCH + marker),
        "_h16_scores.py": change(
            checked(vendor / "scores.py", SCORES).decode(),
            repr("/workspace/mqa19/index19.so"),
            repr(str(lib)),
        ),
        "_h16_finish.py": checked(vendor / "finish.py", FINISH).decode(),
        "d8mega.py": change(mega, repr(str(src / LIB)), repr(str(dst / LIB))),
    }
    for name, code in files.items():
        path = model / name
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError(path)
        if name.startswith("_h16") and path.exists():
            raise FileExistsError(path)
        compile(code, name, "exec")
    shutil.copytree(src, dst, symlinks=True)
    for name, code in files.items():
        (dst / ROOT / name).write_text(code)
    with output.open("x") as f:
        f.write(script)


if __name__ == "__main__":
    stage(Path(sys.argv[1]).resolve())
