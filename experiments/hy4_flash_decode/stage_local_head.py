# SPDX-License-Identifier: Apache-2.0
"""Stage local LM-head solutions in an isolated Flash tree with fixed draft semantics."""

import hashlib
import json
import shutil
from pathlib import Path

from head_policy import collect, digest
from stage_d8_peer import LIB, ROOT, change, checked

CORE = "30c4042b4b13aa1b99818d126b1d6dbe7370841b7669da1186bb1526065ece8f"
DRAFT_TP = "632be9f6f4720c12421dae2d40679dc2e26078501a1a285c631e3d893b9b7969"
DRAFT_EP = "f607ae0e86f231b92704c909d061cd20fd870397e8043561b972c9ac9ccbd564"
RUNTIME = "ea36425e08f3978e7ccf86e8651a8872d7dd2258de6a7dd35a5b36f9d986ed3b"
OWNER = "from vllm.model_executor.layers.logits_processor import LogitsProcessor"
REPLACEMENT = "from .local_head import build_processor as LogitsProcessor"


def rewrite(source, dest, tp, local_max):
    root = source / ROOT
    files = {
        "core_model.py": change(
            checked(root / "core_model.py", CORE).decode(), OWNER, REPLACEMENT
        ),
        "dfly.py": change(
            checked(root / "dfly.py", DRAFT_TP if tp == 4 else DRAFT_EP).decode(),
            OWNER,
            REPLACEMENT,
        ),
        "local_head.py": Path(__file__).with_name("local_head.py").read_text(),
    }
    if local_max and tp > 1:
        f = change(
            files["dfly.py"],
            "and 8 <= hidden_states.shape[0] <= 16",
            "and 1 <= hidden_states.shape[0] <= 16",
        )
        if tp == 2:
            f = change(
                f,
                "and head is not None and head.tp_size == 4",
                "and head is not None and head.tp_size == 2",
            )
            f = change(
                f,
                "== 4 * head.num_embeddings_per_partition",
                "== 2 * head.num_embeddings_per_partition",
            )
        files["dfly.py"] = f
    if tp != 4:
        f = root / "d8mega.py"
        if f.resolve() != f:
            raise ValueError(f)
        files["d8mega.py"] = change(
            f.read_text(), repr(str(source / LIB)), repr(str(dest / LIB))
        )
    return files


def prepare_runtime(root, tp):
    folder = root / f"tp{tp}"
    table = collect(folder, tp)
    data = json.dumps(table, sort_keys=True).encode()
    runtime = checked(root / "seed/runtime76.py", RUNTIME).decode()
    runtime = change(runtime, "N,K=120832,3072", f"N,K={120832 // tp},3072")
    # Each stream gets its own handle and scratch. One immutable transpose on this
    # worker is reused only after synchronizing the original preflight completion.
    runtime = change(
        runtime, "    def __init__(self,w):", "    def __init__(self,w,packed=None):"
    )
    runtime = change(
        runtime,
        "self.packed=w.t().contiguous() if any(r['layout']=='NN' for r in self.table.values()) else None",
        "self.packed=packed if packed is not None else w.t().contiguous()",
    )
    runtime = change(
        runtime,
        "self.preflight()",
        "self.preflight()\n        torch.cuda.current_stream().synchronize()",
    )
    runtime = change(
        runtime,
        "if m not in self.seen:",
        "key=(m,torch.cuda.is_current_stream_capturing())\n        if key not in self.seen:",
    )
    runtime = change(runtime, "self.seen.add(m)", "self.seen.add(key)")
    runtime = change(
        runtime,
        'print(f"D76_HIT m={m}',
        'print(f"D76_HIT capture={torch.cuda.is_current_stream_capturing()} m={m}',
    )
    runtime = (
        runtime[: runtime.index("    state=getattr(head,'_d76',None)")]
        + """    stream=torch.cuda.current_stream().cuda_stream
    states=getattr(head,'_d76_local',None)
    capturing=torch.cuda.is_current_stream_capturing()
    if states is None and not capturing:
        with _GUARD:
            states=getattr(head,'_d76_local',None)
            if states is None:
                first=Head(w)
                states={stream:first}
                head._d76_local=states
    if states:
        first=next(iter(states.values()))
        if w is not first.source or w.data_ptr()!=first.ptr or version(w)!=first.ver:
            raise RuntimeError("Reloading LM weights requires a fresh worker")
        if stream not in states and not capturing and len(states)<3:
            with _GUARD:
                if stream not in states:
                    states[stream]=Head(w,first.packed)
        state=states.get(stream)
        if state is not None and x.shape[0] in state.plans and state.compatible(x,w):
            return state.project(x)
    return torch.mm(x,w.t(),out_dtype=torch.float32)
"""
    )
    outputs = {"table.json": data, "runtime76.py": runtime.encode(), "__init__.py": b""}
    for n in ["bind76.py", "probe.py", "roc.so", "lt.so"]:
        p = folder / n
        if not p.is_file() or p.resolve() != p:
            raise ValueError(p)
        outputs[n] = p.read_bytes()
    hashes = {
        k: hashlib.sha256(v).hexdigest()
        for k, v in outputs.items()
        if k != "table.json"
    }
    pin = {"files": sorted(hashes), "digest": digest(hashes)}
    outputs["pin.py"] = (
        f"TABLE_SHA={hashlib.sha256(data).hexdigest()!r}\nCODE_SHA={pin!r}\n".encode()
    )
    return outputs


def stage(work, tree, tp, local_max=False, long_context=False):
    source = work / {1: "d8tuned", 2: "tx48c", 4: "tp_ar6q"}[tp]
    dest = work / tree
    if (
        not tree.isidentifier()
        or tree.startswith("_")
        or dest.exists()
        or dest.is_symlink()
    ):
        raise ValueError(tree)
    if (source / ROOT / "lm76").exists() or (source / ROOT / "local_head.py").exists():
        raise ValueError("Already staged")
    files = rewrite(source, dest, tp, local_max)
    if long_context:
        if tp != 4:
            raise ValueError("Use a separate EP8 config for the 1M profile")
        current = checked(
            source / ROOT / "dfly_config.py",
            "f720d573e1fc1721d01fc99983fe0d77a088b75fcff6577fef80c56d6f4b0d6b",
        ).decode()
        reference = checked(
            work / "tp_q1m" / ROOT / "dfly_config.py",
            "737119da0446581f3fabf6dac9893a3930b3afcedf147183440a104b43a4831b",
        ).decode()
        if current.replace("4.4575", "4.042") != reference:
            raise ValueError("Unexpected 1M gate changes")
        files["dfly_config.py"] = reference
    extras = prepare_runtime(work.parent / "head30", tp)
    for name, code in {**files, **extras}.items():
        if name.endswith(".py"):
            compile(code, name, "exec")
    shutil.copytree(
        source,
        dest,
        symlinks=True,
        ignore=shutil.ignore_patterns("*.pyc", "__pycache__"),
    )
    for name, code in files.items():
        path = dest / ROOT / name
        if path.resolve() != path:
            raise ValueError(path)
        path.write_text(code)
    target = dest / ROOT / "lm76"
    target.mkdir()
    for name, blob in extras.items():
        with (target / name).open("xb") as f:
            f.write(blob)
    return dest


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("tree")
    p.add_argument("tp", type=int, choices=[1, 2, 4])
    p.add_argument("--local-max", action="store_true")
    p.add_argument("--long-context", action="store_true")
    args = p.parse_args()
    print(
        stage(
            args.work.resolve(), args.tree, args.tp, args.local_max, args.long_context
        )
    )
