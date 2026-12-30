# SPDX-License-Identifier: Apache-2.0
"""Join iHC across adjacent decoder layers except at Engram and final boundaries."""

import argparse
import hashlib
import shutil
from pathlib import Path

from stage_ihc import ROOT, check

PIN = {
    "model.py": "d4ddf0c8304a06a7032980669c41324407c93461c0d1d956cbbc793d77d47423",
    "flash_ihc_backend.py": "0ffaa509cf57990a97d016fa475f38d356c6ea9f85d5b459be93d396241b38f3",
    "_d_rms_chain.py": "9fdad2889d42cef1a03e64096d90ee5a1cf6d60ae00ce067b2666462c33dd3ad",
}

OLD = """        for index, layer in enumerate(self.layers):
            if index in hash_indices:
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                hidden = layer.engram_layer(hidden, hashes[hash_indices[index]])
            hidden, _ = layer(positions, hidden, None)
        return self.norm(self.hc_head(hidden))"""

NEW = """        carry = None
        for index, layer in enumerate(self.layers):
            a, b = layer.hc_attn_layer, layer.hc_mlp_layer
            if carry is None:
                if index in hash_indices:
                    hidden = a.prepare_input(hidden)
                    hidden = layer.engram_layer(hidden, hashes[hash_indices[index]])
                x, gates, residual = a.pre(a.prepare_input(hidden))
                x = layer.input_layernorm(x)
            else:
                h = a.hc_pre
                x, gates, residual = torch.ops.vllm.hcu_hy4_d_ihc_chain(
                    *carry, h.hc_fn.weight, h.hc_scale, h.hc_base, layer.input_layernorm.weight,
                    h.magnitude, h.hc_eps, h.layernorm_epsilon
                )
            x = layer.self_attn(positions=positions, hidden_states=x)
            h = b.hc_pre
            x, gates, residual = torch.ops.vllm.hcu_hy4_d_ihc_chain(
                x, residual, gates, h.hc_fn.weight, h.hc_scale, h.hc_base,
                layer.post_attention_layernorm.weight, h.magnitude, h.hc_eps, h.layernorm_epsilon
            )
            x = layer.mlp(x)
            if index + 1 in hash_indices or index + 1 == len(self.layers):
                hidden = b.post(x, residual, gates)
                carry = None
            else:
                carry = (x, residual, gates)
        return self.norm(self.hc_head(hidden))"""


def rewrite(text):
    if text.count(OLD) != 1:
        raise ValueError("Expected one Engram loop")
    old = "        validate_trial(vllm_config, self)\n"
    if text.count(old) != 1:
        raise ValueError("Requires prior TP4 iHC qualification")
    new = (
        old
        + """        if (not self.enable_ihc or not self.hc_attn_layer.enable_ihc
                or not self.hc_mlp_layer.enable_ihc
                or self.hc_attn_layer.hc_pre.layernorm_epsilon != self.input_layernorm.variance_epsilon):
            raise RuntimeError("Expected matching iHC input norm")
"""
    )
    text = text.replace(old, new).replace(OLD, NEW)
    compile(text, "model.py", "exec")
    return text


def stage(src, dst):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Choose a fresh sibling output")
    check(src / ROOT, PIN)
    text = rewrite((src / ROOT / "model.py").read_text())
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    (dst / ROOT / "model.py").write_text(text)
    print("model.py", hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    stage(args.src, args.dst)
