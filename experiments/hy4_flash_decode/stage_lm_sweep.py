# SPDX-License-Identifier: Apache-2.0
"""Prepare separate BF16 -> FP32 LM-head probes for DP and TP vocabulary shards."""

import argparse
from pathlib import Path

from stage_d8_peer import change, checked

PINS = {
    "probe.py": "ffd73de9e7cf06402e3e5dbc602cc782f13c6658bec80543c87a80154af8493b",
    "bind76.py": "cb792bd53c90ed4b6c684348cdc726427482650096eae75b39d423faeec64b7c",
    "roc.cpp": "8bbc5ab40a6770e35aae22ea5f786bde320cb7e0651eedba63862da841868645",
    "lt.cpp": "04b9b26085a966c38c464e584cf749df2eff0af4943a8026c9a762ba5d336bb5",
}


def stage(root, tp):
    if tp not in (1, 2, 4):
        raise ValueError(tp)
    files = {
        name: checked(root / "seed" / name, digest).decode()
        for name, digest in PINS.items()
    }
    for name in ("probe.py", "roc.cpp", "lt.cpp"):
        files[name] = change(files[name], "120832", str(120832 // tp))
    files["probe.py"] = change(
        files["probe.py"],
        '    with safe_open("/weights/model-00065-of-00132.safetensors",framework="pt",device="cpu") as f:\n        w=f.get_tensor(\'lm_head.weight\').cuda()',
        """
    from pathlib import Path
    root=Path(os.environ["HY4_MODEL_ROOT"])
    index=json.loads((root/"model.safetensors.index.json").read_text())
    file=(root/index["weight_map"]["lm_head.weight"]).resolve(strict=True)
    if file.parent!=root.resolve() or file.suffix!=".safetensors":
        raise ValueError(file)
    with safe_open(file,framework="pt",device="cpu") as f:
        full=f.get_tensor("lm_head.weight")
        assert full.shape==(120832,K) and full.dtype==torch.bfloat16
        w=full[:N].contiguous().cuda()""",
    )
    for name, code in files.items():
        if name.endswith(".py"):
            compile(code, name, "exec")
    target = root / f"tp{tp}"
    target.mkdir(exist_ok=False)
    for name, code in files.items():
        (target / name).write_text(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    for t in (1, 2, 4):
        stage(args.root.resolve(), t)
