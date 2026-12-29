# SPDX-License-Identifier: Apache-2.0
"""Replay the Flash residual chain with checkpoint weights and synthetic activations."""

import argparse
import json
from pathlib import Path
from statistics import median


def error(torch, result, reference):
    if result.shape != reference.shape or result.dtype != reference.dtype:
        raise ValueError("Unexpected geometry or dtype")
    diff = result.float() - reference.float()
    return {
        "max": diff.abs().max().item(),
        "relative_l2": (diff.norm() / reference.float().norm().clamp_min(1e-12)).item(),
        "different": (result != reference).sum().item(),
    }


def ref(torch, args):
    x, r, g, w, s, b, norm, m, eps, rms = args
    residual = (x.float()[:, None, :] * g[:, :, None] + r.float()).to(x.dtype)
    flat = residual.flatten(1).float()
    mixes = torch.nn.functional.linear(flat, w) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + rms
    )
    pre = torch.sigmoid(mixes[:, :4] * s[0] + b[:4]) + eps
    post = m * torch.sigmoid(mixes[:, 4:] * s[1] + b[4:]) + eps
    mid = (pre[:, :, None] * residual).sum(1).to(x.dtype)
    y = mid.float()
    # Core's native RMSNorm casts the normalized row before the affine.
    result = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + rms)).to(
        x.dtype
    ) * norm
    return result, post, residual


def inputs(torch, model, layer, rows, entry="mlp"):
    from safetensors import safe_open

    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    cfg = json.loads((model / "config.json").read_text())["text_config"]

    def read(key):
        key = f"model.layers.{layer}." + key
        with safe_open(str(model / index[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key).cuda()

    w, s, b = [
        read(f"hc_{entry}_layer.hc_pre." + k) for k in ("hc_fn", "hc_scale", "hc_base")
    ]
    norm = read(
        "input_layernorm.weight"
        if entry == "attn"
        else "post_attention_layernorm.weight"
    )
    x = torch.randn(rows, 3072, dtype=torch.bfloat16, device="cuda")
    r = torch.randn(rows, 4, 3072, dtype=torch.bfloat16, device="cuda")
    g = torch.rand(rows, 4, device="cuda", dtype=torch.float32) * 2
    return (
        x,
        r,
        g,
        w,
        s,
        b,
        norm,
        cfg["hc_magnitude"],
        cfg["hc_eps"],
        cfg["rms_norm_eps"],
    )


def run(a):
    import torch
    from hcu_vllm_das.models.hy_v4_flash import flash_ihc_backend as h
    from vllm.entrypoints.cli import main as cli
    from vllm.models.hy_v4.amd.triton_ihc import triton_ihc_post, triton_ihc_pre

    if not cli or not Path(h.__file__).resolve().is_relative_to(a.src.resolve()):
        raise RuntimeError("Unexpected adapter")
    prop = torch.cuda.get_device_properties(0)
    if prop.gcnArchName.split(":")[0] != "gfx938" or prop.multi_processor_count != 64:
        raise RuntimeError("Unqualified device")
    torch.manual_seed(938)

    def separate(x, r, g, w, s, b, n, m, eps, rms):
        residual = triton_ihc_post(x, r, g)
        y, post = triton_ihc_pre(residual, w, s, b, m, eps, rms)
        y = y.float()
        return (
            (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + rms)).to(x.dtype) * n,
            post,
            residual,
        )

    def chain(*args):
        return torch.ops.vllm.hcu_hy4_d_ihc_chain(*args)

    cases = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        for layer, m in [
            (1, 32),
            (1, 4),
            (1, 16),
            (1, 64),
            (8, 32),
            (41, 32),
            (1, 512),
        ]:
            args = inputs(torch, a.model, layer, m, a.entry)
            target = ref(torch, args)
            record = {"layer": layer, "tokens": m}
            cases.append(record)
            for name, fn in [("separate", separate), ("chain", chain)]:
                for _ in range(3):
                    value = fn(*args)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = fn(*args)
                graph.replay()
                for t, z in zip(captured, value, strict=True):
                    torch.testing.assert_close(t, z, rtol=0, atol=0)
                vals = []
                for _ in range(9):
                    begin, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    begin.record()
                    for _ in range(40):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    vals.append(begin.elapsed_time(end) * 1000 / 40)
                record[name] = {
                    "median_us": median(vals),
                    "times_us": vals,
                    "error": [
                        error(torch, y, z)
                        for y, z in zip(captured, target, strict=True)
                    ],
                }
                a.out.write_text(json.dumps(cases, indent=2, allow_nan=False))
                print(
                    layer,
                    m,
                    name,
                    record[name]["median_us"],
                    record[name]["error"],
                    flush=True,
                )
                torch.testing.assert_close(captured[2], target[2], rtol=0, atol=0)
                torch.testing.assert_close(
                    captured[1], target[1], rtol=1.0e-4, atol=1.0e-5
                )
                if record[name]["error"][0]["relative_l2"] > 0.0002:
                    raise RuntimeError("RMS output normalized L2 error above 0.02%")
            args[0].zero_()
            graph.replay()
            for x, y in zip(captured, chain(*args), strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
    print("PASS", len(cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("model", "src", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--entry", choices=["mlp", "attn"], default="mlp")
    run(p.parse_args())
