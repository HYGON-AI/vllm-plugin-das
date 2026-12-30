# SPDX-License-Identifier: Apache-2.0
"""Enable the local DFly5 DP metadata sum without replacing the graph mask hook."""

import json
import shutil
from pathlib import Path

from stage_d8_peer import LIB, ROOT, change, checked
from stage_mega94 import NEW, PIN

PHASE = "6c90adea23d55b8134281868e870692ae0552e4703e906a7f3e0d86a3388c841"
BASE = "870bd0756e05f60c58328ac815e2d4a610eaca8d043fdbae5d49aee44c1006b0"
PEER = "c81325327fd5da180b2cd5f12c99b3c36b95315ecd45edf63792cae580bfbdb1"
D8 = "a7fd13a52c16df32cec456143df835a389de87d889a8d7cb5a5a44568da44e74"
ANCHOR = "    @wraps(native_execute)\n    def execute(this, *args, **kwargs):"
ATTACH = """    if config is not None and graph and os.environ.get('HCU_HY4_FLASH_DP_METADATA_SHM') == '1':
        from .flash_dp_metadata import compose
        native_execute = compose(runner, native_execute, config)

"""


def qualify(meta):
    if not (
        meta["ranks"] == 8
        and meta["checks"] >= 64
        and 0 < meta["median_us"]["shared"] < meta["median_us"]["native"]
        and all(len(meta["samples_us"][kind]) >= 10 for kind in ("native", "shared"))
    ):
        raise ValueError("DP8 CPU metadata validation failed")


def compose(body):
    body = change(
        body,
        "def bind_runner(runner, native_class, *, graph=False):",
        "def bind_runner(runner, native_class, *, graph=False, config=None):",
    )
    body = change(body, ANCHOR, ATTACH + ANCHOR)
    return change(
        body,
        "graph=ep_dfly_graph(context.vllm_config))",
        "graph=ep_dfly_graph(context.vllm_config),config=context.vllm_config)",
    )


def stage(root):
    source = root / "mls94"
    dest = root / "sm94"
    out = root / "gosm94.sh"
    launcher = root / "sm94_candidate.py"
    if any(t.exists() or t.is_symlink() for t in (dest, out, launcher)):
        raise FileExistsError("sm94")
    qualify(json.loads((root.parent / "cpuVote30/stats.json").read_text()))
    checked(source / LIB, NEW)
    checked(source / "hcu_vllm_das" / "hy4_dp_metadata.py", BASE)
    peer = root.parent / "peer30/s7/ep8pack46/adapter_extension/src" / ROOT
    metadata = checked(peer / "flash_dp_metadata.py", PEER).decode()
    phase = compose(checked(source / ROOT / "deepep1536_phase.py", PHASE).decode())
    mls = change(
        checked(source / ROOT / "d8mega.py", D8).decode(),
        repr(str(source / LIB)),
        repr(str(dest / LIB)),
    )
    # Keep every host and worker environment explicit in trial.json.
    code = change(
        checked(root / "lm301q_candidate.py", PIN).decode(),
        '        env.update(HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY="1")',
        '        env.update(HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY="1",HY41_D8_LOCAL_SUM="1",HCU_HY4_FLASH_DP_METADATA_SHM="1")',
    )
    sh = change((root / "gomls94.sh").read_text(), "$PWD/mls94", "$PWD/sm94")
    sh = change(sh, " lm301q_candidate.py ", " sm94_candidate.py ")
    files = {
        "d8mega.py": mls,
        "deepep1536_phase.py": phase,
        "flash_dp_metadata.py": metadata,
    }
    for name, value in files.items():
        if (source / ROOT / name).is_symlink():
            raise ValueError("Refusing to replace symbolic file")
        compile(value, name, "exec")
    compile(code, "sm94_candidate.py", "exec")
    shutil.copytree(
        source,
        dest,
        symlinks=True,
        ignore=shutil.ignore_patterns("triton_tmp_dir", "__pycache__", "*.pyc"),
    )
    for name, value in files.items():
        (dest / ROOT / name).write_text(value)
    with launcher.open("x") as f:
        f.write(code)
    with out.open("x") as f:
        f.write(sh)
    print("Staged", dest)


if __name__ == "__main__":
    stage(Path.cwd())
