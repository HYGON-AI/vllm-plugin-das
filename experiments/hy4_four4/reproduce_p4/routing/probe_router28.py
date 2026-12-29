#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-card synthetic probe. Reads four small tensors from a local checkpoint."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys

from stage_router28 import CHECKS, FILE, GATE, CANDIDATE, HERE, require, sha

WEIGHTS = {
    1: ("2c845bb706a33c53ad30d13e1aaba1446bd128d5c3c4c534aa14852e9fc149eb",
        "09b1cb3d83565db69518f1d6e281d65e6fecc222c03368aad95cd70d0ffaa734"),
    20: ("27b97d1dc9e4e8286ef0a041c8ffdabc4f77ea35d91e04b300ba6d073ffa5d77",
         "6898ef3bbd90a457bf7e9156e99c940390715141e729fa7c58820c6d2c929926"),
}


def layer_inputs(model, layer):
    from safetensors import safe_open
    import torch
    mapping = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = []
    for name, expected in zip(("weight", "e_score_correction_bias"), WEIGHTS[layer]):
        key = f"model.layers.{layer}.mlp.gate.{name}"
        shard = (model / mapping[key]).resolve(strict=True)
        require(shard.parent == model, "Unexpected shard outside model directory")
        with safe_open(shard, framework="pt", device="cpu") as f:
            t = f.get_tensor(key).contiguous()
        raw = t.view(torch.uint8).numpy().tobytes()
        require(hashlib.sha256(raw).hexdigest() == expected, f"Wrong weight for {key}")
        tensors.append(t.to("cuda"))
    w, b = tensors
    require(w.shape == (512, 3072) and w.dtype == torch.bfloat16, "Unexpected router matrix")
    require(b.shape == (512,) and b.dtype == torch.float32, "Unexpected correction bias")
    return w, b


def baseline(src):
    path = src / FILE
    require(sha(path) == GATE and path.resolve() == path, "Use the unchanged prepare.py output")
    spec = importlib.util.spec_from_file_location("route28_original", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m._flash_sigmoid_gate


def graph(fn, stream):
    import torch
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        fn()
    return g


def elapsed(g):
    import torch
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    g.replay()
    start.record()
    for _ in range(12):
        g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 12


def run(layer, n, scale, w, bias, ref, stream):
    import torch
    from candidate import _sigmoid28
    x = torch.randn((n, 3072), device="cuda", dtype=torch.bfloat16)
    # Keep exactly the existing FP32 projection; only benchmark the Top16 gate.
    logits = torch.nn.functional.linear(x.float(), w.float())
    original_bias = bias
    bias = bias.clone()
    rw = torch.empty((n, 16), device="cuda", dtype=torch.float32)
    ri = torch.empty_like(rw, dtype=torch.int32)
    cw = torch.empty_like(rw)
    ci = torch.empty_like(ri)
    control = graph(lambda: ref[(n,)](logits, bias, rw, ri, scale, False,
                                     num_warps=4, enable_fp_fusion=False), stream)
    candidate = graph(lambda: _sigmoid28[(n,)](logits, bias, cw, ci, scale, False,
                                               num_warps=1, enable_fp_fusion=False), stream)
    checks = []
    for step in ("projected", "ties", "nonfinite"):
        if step == "ties":
            logits[:32].zero_()
            logits[32:48].round_()
            logits[48:64].fill_(0.125)
            bias.zero_()
        if step == "nonfinite":
            logits[:8].fill_(-float("inf"))
            logits[8:16, 3] = float("inf")
            logits[16:32, 5] = float("nan")
        ci.fill_(-1)
        cw.fill_(-1.)
        control.replay()
        candidate.replay()
        checks.append(dict(case=step,
            diff_expert_ids=int((ri != ci).count_nonzero().item()),
            diff_weights=int((rw.view(torch.int32) != cw.view(torch.int32)).count_nonzero().item())))
    # Time ordinary data, separate from the boundary comparisons above.
    logits.copy_(torch.nn.functional.linear(x.float(), w.float()))
    bias.copy_(original_bias)
    samples = {"base": [], "reload_w1": []}
    for rep in range(5):
        order = [("base", control), ("reload_w1", candidate)]
        for k, g in order[::1 if rep % 2 == 0 else -1]:
            samples[k].append(elapsed(g))
    ms = {k: statistics.median(v) for k, v in samples.items()}
    print("layer", layer, "rows", n, "scale", scale, "ms", ms, "checks", checks, flush=True)
    return dict(layer=layer, rows=n, scale=scale, checks=checks, median_ms=ms, samples_ms=samples)


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    require(not args.report.exists() and not args.report.is_symlink(), "Use a new report")
    require(sha(HERE / "candidate.py") == CANDIDATE, "Candidate changed")
    require(torch.cuda.device_count() == 1, "Expose exactly one isolated HCU")
    prop = torch.cuda.get_device_properties(0)
    require(prop.gcnArchName.split(":")[0] == "gfx938" and prop.multi_processor_count == 64,
            "Requires gfx938 64 CU")
    torch.manual_seed(3072)
    ref = baseline(args.src.resolve(strict=True))
    results = dict(complete=False, source_sha=GATE, candidate_sha=CANDIDATE,
                   probe_sha=sha(Path(__file__)), torch=str(torch.__version__),
                   arch=prop.gcnArchName, cu=prop.multi_processor_count,
                   scope="operator only, real checkpoint weights and synthetic activations",
                   cases=[])
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.inference_mode():
        cache = {}
        for layer, n, scale in CHECKS:
            if layer not in cache:
                cache[layer] = layer_inputs(args.model.resolve(strict=True), layer)
            item = run(layer, n, scale, *cache[layer], ref, stream)
            results["cases"].append(item)
            args.report.write_text(json.dumps(results, indent=2))
            require(all(c["diff_expert_ids"] == c["diff_weights"] == 0 for c in item["checks"]),
                    "Gate mismatch; inspect report")
    results["complete"] = True
    args.report.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
