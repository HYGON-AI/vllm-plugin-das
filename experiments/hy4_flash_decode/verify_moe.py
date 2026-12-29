# SPDX-License-Identifier: Apache-2.0
"""Check an assembled table on one assigned gfx938 device."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import torch

from stage_moe import TABLE, install


def verify(inter=384, src=None):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Assign a single free device before starting Python")
    props = torch.cuda.get_device_properties(0)
    if (props.gcnArchName.split(":")[0], props.multi_processor_count) != ("gfx938", 64):
        raise RuntimeError("Check device")
    ref_path = (
        Path(__file__).resolve().parents[2]
        / "tests/models/hy_v4/qualify_flash_w4a8_native.py"
    )
    spec = importlib.util.spec_from_file_location("reference", ref_path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    table = Path(__file__).with_name(TABLE)
    if inter == 384:
        if src is not None:
            raise ValueError("Use the reference N384 table")
        install()
    else:
        from stage_moe import verify as check_digest
        from stage_small import BASE, DIGESTS

        table = src / BASE / TABLE
        check_digest(table, DIGESTS[inter])
        loader = importlib.util.spec_from_file_location(
            "trial_selector", table.with_name(f"hy4_n{inter}.py")
        )
        selector = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(selector)
        selector.install()
    from aiter.moe import (
        MoeQuantType,
        MoeSolutionType,
        aiter_moe,
        aiter_moe_shfl_weight,
        get_aiter_moe_config,
    )

    def config(m):
        ok, cfg = get_aiter_moe_config(
            m,
            512,
            2 * inter,
            1536,
            1536,
            16,
            0,
            torch.bfloat16,
            MoeQuantType.W4A8,
            activation="silu",
            gated=True,
            spec_sol_type=MoeSolutionType.MOE_C,
        )
        if not (
            ok
            and cfg.need_shuffle
            and not cfg.need_shuffle_scale
            and cfg.dtype == torch.bfloat16
            and cfg.solution_type == MoeSolutionType.MOE_C
            and cfg.quant_type == MoeQuantType.W4A8
        ):
            raise RuntimeError((m, cfg))
        return cfg

    def pack(ct):
        return (((ct << 4) | (ct >> 4)) ^ 0x88).contiguous().view(torch.int8)

    torch.manual_seed(20261218)
    ct1 = torch.randint(0, 256, (512, 2 * inter, 768), dtype=torch.uint8, device="cuda")
    ct2 = torch.randint(
        0, 256, (512, 1536, inter // 2), dtype=torch.uint8, device="cuda"
    )
    w1, w2 = aiter_moe_shfl_weight(pack(ct1), pack(ct2), config(1))
    s1, s2 = [
        (torch.rand(512, n, 1, device="cuda") * 0.05 + 0.03).bfloat16()
        for n in (2 * inter, 1536)
    ]
    q1, q2 = s1.float() / 16, s2.float() / 16
    with table.open() as f:
        rows = list(csv.DictReader(f))
    if inter != 384:
        rows = [row for row in rows if int(row["token"]) <= 512]
        rows.extend(
            {"token": str(m)}
            for m in (4, 6, 12, 24, 32, 48, 64, 80, 96, 512)
            if all(int(row["token"]) != m for row in rows)
        )
    for row in rows:
        m = int(row["token"])
        cfg = config(m)
        if "sol_id" in row and int(cfg.config["MODE"]) != int(
            row["sol_id"].split("+")[0]
        ):
            raise RuntimeError((m, cfg, row))
        x = (torch.randn(m, 1536, device="cuda") * 2).bfloat16()
        ids = torch.randn(m, 512, device="cuda").topk(16).indices.int()
        w = torch.softmax(torch.randn(m, 16, device="cuda"), -1)

        def run(x=x, w=w, ids=ids, cfg=cfg):
            return aiter_moe(
                x,
                w1,
                w2,
                w,
                ids,
                moe_config=cfg,
                activation="silu",
                w1_scale=q1,
                w2_scale=q2,
                use_weight_shuffle=True,
                output_dtype=torch.bfloat16,
                gemm1_limit=10.0,
            )

        y = run()
        if not bool(y.isfinite().all()):
            raise RuntimeError(f"Non-finite output at M={m}")
        sample = torch.linspace(0, m - 1, min(m, 8), device=x.device).long()
        expected, clip = ref.torch_reference(
            x[sample], w[sample], ids[sample], ct1, ct2, s1, s2
        )
        errors = ref.checked(y[sample], expected)
        print(
            json.dumps(
                {
                    "m": m,
                    "sampled": len(sample),
                    "inter": inter,
                    "selected_mode": int(cfg.config["MODE"]),
                    "clip": clip,
                    "us": ref.latency(run),
                    **errors,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inter", type=int, choices=(192, 384, 768, 1536), default=384)
    parser.add_argument("--src", type=Path)
    args = parser.parse_args()
    if args.inter != 384 and not args.src:
        parser.error("Alternate TP checks need staged --src")
    with torch.inference_mode():
        verify(args.inter, args.src)
