# SPDX-License-Identifier: Apache-2.0
"""Isolate local shared-expert compute on the Core aux stream, TP4 only."""

import argparse
import hashlib
import shutil
from pathlib import Path

from stage_ihc import ROOT, check
from stage_marks import PINS as ORIGINAL
from stage_score_bank import once

PINS = {
    **ORIGINAL,
    "core_moe.py": "64a0e268b24942f3ae062cf3c2b21a45319c382922cc814da44a08ae307e615b",
}

PRE = """            from vllm import envs
            from vllm.model_executor.layers.linear import UnquantizedLinearMethod

            if (self._late_latent_reduce or self.tp_size != 4
                    or parallel.data_parallel_size != 1
                    or parallel.pipeline_parallel_size != 1
                    or parallel.enable_expert_parallel or parallel.enable_dbo
                    or parallel.prefill_context_parallel_size != 1
                    or parallel.decode_context_parallel_size != 1
                    or parallel.use_sequence_parallel_moe or parallel.enable_eplb
                    or current.lora_config is not None
                    or current.kernel_config.moe_backend != "aiter"
                    or envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM
                    or envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD < 64
                    or config.num_shared_experts <= 0
                    or (latent, config.hidden_size, config.num_experts,
                        config.num_experts_per_tok) != (1536, 3072, 512, 16)
                    or getattr(self.routed_expert_up_proj, "reduce_commutative", False)
                    or self.routed_expert_up_proj.bias is not None
                    or not isinstance(self.routed_expert_up_proj.quant_method,
                                      UnquantizedLinearMethod)):
                raise ValueError("Expected TP4 AITER early reduction with shared stream")
            # Core waits on local shared work before reducing both branches
            # on the main stream. Keep the latent sum before the projection.
            transform_options = {"routed_output_transform": self.routed_expert_up_proj}
"""
POST = """            if (self.shared_experts.down_proj.reduce_results
                    or self.experts._shared_experts is None
                    or self.experts._shared_experts._stream is None
                    or self.experts.routed_output_transform is not self.routed_expert_up_proj):
                raise RuntimeError("Unexpected Core shared-expert binding")
"""
CALL = """            result = self.experts(
                hidden_states=latent,
                router_logits=router_logits,
                shared_experts_input=flat,
            )
"""
VERIFY = """        if x.shape[0] <= 64 and torch.cuda.is_current_stream_capturing():
            if (shared_experts is None or shared_experts_input is None
                    or shared_experts_input.shape != (x.shape[0], 3072)
                    or shared_experts._output[shared_experts._output_idx] is None
                    or shared_experts._stream == torch.cuda.current_stream()):
                raise RuntimeError("No async shared result during routed capture")
            if x.shape[0] == 32 and not getattr(self, "_hy4_aux_seen", False):
                self._hy4_aux_seen = True
                print("HY4 shared expert aux captured", x.shape[0],
                      torch.cuda.current_stream().cuda_stream,
                      shared_experts._stream.cuda_stream, flush=True)
"""


def between(s, start, end, new):
    if s.count(start) != 1 or s.count(end) != 1:
        raise ValueError("Expected single latent branch")
    i = s.index(start)
    return s[:i] + new + s[s.index(end, i) :]


def edits(load):
    s = between(
        load("core_moe.py"),
        "            transform_options = {}",
        "            self.shared_experts = (",
        PRE,
    )
    s = once(s, "reduce_results=not self._late_latent_reduce,", "reduce_results=False,")
    s = once(
        s,
        "shared_experts=self.shared_experts if self._late_latent_reduce else None,",
        "shared_experts=self.shared_experts,",
    )
    s = once(
        s,
        "                **transform_options,\n            )\n",
        "                **transform_options,\n            )\n" + POST,
    )
    s = between(
        s,
        "            if self._late_latent_reduce:\n                # Dispatch",
        "            result = result.reshape(orig_shape)",
        CALL,
    )
    m = load("aiter_w4a8_moe.py")
    a = "    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):\n"
    return {"core_moe.py": s, "aiter_w4a8_moe.py": once(m, a, a + VERIFY)}


def stage(src, dst):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Need a fresh destination")
    check(src / ROOT, PINS)
    files = edits(lambda f: (src / ROOT / f).read_text())
    for path, body in files.items():
        compile(body, path, "exec")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    for path, body in files.items():
        (dst / ROOT / path).write_text(body)
        print(path, hashlib.sha256(body.encode()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    args = p.parse_args()
    stage(args.src, args.dst)
