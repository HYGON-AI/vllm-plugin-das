# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Direct BF16 GEMM numerical/Graph/compile qualification, without a model."""
import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("tuned_gemm_results.json"))
    args = parser.parse_args()
    from boltops.utility.arch_info import get_device_info
    from vllm_hcu.ops import qwen3_vl_attn_gemm_tuned as attention
    from vllm_hcu.ops import qwen3_vl_down_splitk as down

    device = get_device_info(torch.device("cuda:0"))
    if not down.supports_device(device):
        raise SystemExit("Qualification requires the tuned gfx946 / 96-CU device")
    down.activate()
    attention.activate()
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    torch.manual_seed(20261211)
    rows = []
    compile_rows = []
    for family, k, n in [("down", 12288, 4096), ("attn_o", 4096, 4096), ("attn_qkv", 4096, 6144)]:
        if family == "down":
            def op(x, weight):
                return torch.ops.hcu_qwen3_vl_gemm.down_projection(x, weight)
        else:
            def op(x, weight):
                return torch.ops.hcu_qwen3_vl_gemm.attention_projection(x, weight, family)

        weight = torch.empty(k, n, device="cuda", dtype=torch.bfloat16).normal_(0, .02)
        cpu_weight = weight.cpu().float()
        for m in [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]:
            x = torch.randn(m, k, device="cuda", dtype=weight.dtype)
            reference = x.cpu().float() @ cpu_weight
            result = op(x, weight)
            torch.testing.assert_close(result.cpu().float(), reference, rtol=.016, atol=.032)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    result = op(x, weight)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = op(x, weight)
            result.fill_(float("nan"))
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(result.cpu().float(), reference, rtol=.016, atol=.032)
            rows.append({"family": family, "M": m, "cpu_fp32_pass": True,
                         "max_abs": (result.cpu().float() - reference).abs().max().item()})
            print("GRAPH_PASS", family, m, flush=True)
            del graph
        compiled = torch.compile(op, fullgraph=True, dynamic=True)
        for m in [1, 16, 32, 64]:
            x = torch.randn(m, k, device="cuda", dtype=weight.dtype)
            reference = x.cpu().float() @ cpu_weight
            torch.testing.assert_close(compiled(x, weight).cpu().float(), reference, rtol=.016, atol=.032)
            compile_rows.append({"family": family, "M": m, "passed": True})
            print("COMPILE_PASS", family, m, flush=True)
        del weight, cpu_weight, compiled
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"passed": True, "rows": rows,
                                      "compile_rows": compile_rows,
                                      "scope": "Synthetic FP32 reference; not dataset accuracy"}, indent=2))
    print("TUNED_GEMM_QUALIFICATION_PASSED", flush=True)


if __name__ == "__main__":
    main()
