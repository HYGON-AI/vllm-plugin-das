# SPDX-License-Identifier: Apache-2.0
"""Prepare a four-card, full-graph W4A8 DFly5 IndexPool A/B variant."""

import shutil
import sys
from pathlib import Path

from stage_d8_peer import ROOT, change, checked
from stage_decode_h16 import FINISH, HIP, SCORES

BASE = "f527ddfa28d574756f35d2fa020be9b69e0135738c41e05e656c0b642aa54f3b"
OPS = "ef3cebf4198759ccee0e7db7b2a124a71942e0bc4924504f602f8e3fb7204cf5"
NAME = {"rtw304": "q16w304", "rt304s": "q16m304"}
ANCHOR = "        heads = 32 if self.num_heads <= 32 else 64\n"
FUSED = """        # Only change a scored decode graph. Preserve cache writes, logical
        # positions, step length and the scoring bound selected by the runner.
        if (self.num_heads == 16 and self.ratio == 4 and self.group_budget == 511
                and not self.use_mx_scales and km.pcp is None and not use_g4
                and not use_aiter and not use_lightop
                and self._hcu_fullgraph_capture_bound is None
                and context.cudagraph_runtime_mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)
                and 0 < tokens <= 192 and tokens % 6 == 0
                and 0 < score_max_seq_len <= self.max_model_len
                and 512 <= width <= 262144 and self.logits_budget >= min(tokens, 96)*width
                and output[:tokens].shape == (tokens, 2048)
                and output[:tokens].is_contiguous() and output.dtype == torch.int32
                and logical.is_contiguous() and live.is_contiguous()
                and torch.cuda.is_current_stream_capturing()):
            from ._tp_index import try_score
            weights16 = self.head_weight_projection(hidden_states)[0][:tokens].float()
            weights16 = weights16 * (self.num_heads**-0.5 * 128**-0.5)
            weights16 = weights16 * scales_q.reshape(tokens, 16)
            if try_score(quant_q.reshape(tokens,16,128),cache,weights16,upper,km.block_table,
                         owner,width,logical,live,output[:tokens]):
                print("TP4_H16_FULL", os.getpid(), tokens, width, cache.stride(0), flush=True)
                return output
"""


def patch(code):
    code = change(code, "\nimport torch\n", "\nimport os\nimport torch\n")
    return change(code, ANCHOR, FUSED + ANCHOR)


def main(root, name):
    src = root / name
    dest = root / NAME[name]
    script = root / f"go{NAME[name]}.sh"
    if any(p.exists() or p.is_symlink() for p in (dest, script)):
        raise FileExistsError(name)
    vendor = root.parent / "peer30" / "s7/ep8pack46/adapter_extension/src" / ROOT
    lib = root.parent / "peer30" / "s7full/mqa19/index19.so"
    checked(lib, HIP)
    checked(src / ROOT / "indexpool_ops.py", OPS)
    out = {
        "compressed_indexer.py": patch(
            checked(src / ROOT / "compressed_indexer.py", BASE).decode()
        ),
        "_h16_scores.py": change(
            checked(vendor / "scores.py", SCORES).decode(),
            repr("/workspace/mqa19/index19.so"),
            repr(str(lib)),
        ),
        "_h16_finish.py": checked(vendor / "finish.py", FINISH).decode(),
        "_tp_index.py": Path(__file__).with_name("tp_index.py").read_text(),
    }
    for key, body in out.items():
        if (src / ROOT / key).is_symlink() or (
            key.startswith("_") and (src / ROOT / key).exists()
        ):
            raise FileExistsError(key)
        compile(body, key, "exec")
    command = change(
        (root / f"go{name}.sh").read_text(), "$PWD/" + name, "$PWD/" + NAME[name]
    )
    shutil.copytree(
        src,
        dest,
        symlinks=True,
        ignore=shutil.ignore_patterns("triton_tmp_dir", "__pycache__", "*.pyc"),
    )
    for key, body in out.items():
        (dest / ROOT / key).write_text(body)
    with script.open("x") as f:
        f.write(command)
    print(name, dest.name)


if __name__ == "__main__":
    main(Path.cwd(), sys.argv[1])
