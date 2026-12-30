# SPDX-License-Identifier: Apache-2.0
"""Isolate the ROCm iHC chain on the pinned TP4 or TP8 HY4 Flash base."""

import argparse
import hashlib
import shutil
from pathlib import Path

ROOT = Path("hcu_vllm_das/models/hy_v4_flash")
PINS = {
    "model.py": "77953c83b3164e9008041e0d286003277683f6b07a187b87e59375589a587880",
    "flash_ihc_backend.py": "9919cc955af02e63ff332a903965f1bd7a85cc6120cf1a62bfd140aed2c2a3b6",
}
CORE = {
    "nvidia/model.py": "3431dd1f8762736602e692481b5e19c6eeb3797812e4866be032f3c1c333140f",
    "nvidia/hc.py": "742fb87af9d74a53de1b94238c58f7d96e8e11830691d8d9a5fbcad42033d1ca",
    "amd/triton_ihc.py": "d6071448dc41cb3c7807b04c4c43c495f1f371b62ddce7302397242c9e14d93b",
}

# All changes are scoped to a private copy. Never patch the Core class.
CHAIN = """

def _d_chain(x: torch.Tensor, residual: torch.Tensor, gates: torch.Tensor,
             weight: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
             norm_weight: torch.Tensor, magnitude: float, eps: float,
             norm_eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ._d_rms_chain import rounded_chain
    if x.dtype != torch.bfloat16 or norm_weight.dtype != torch.bfloat16:
        raise RuntimeError("HY4 chain expects BF16 outputs and norm weights")
    return rounded_chain(
        x, residual, gates, weight, scale, base, norm_weight, magnitude, eps, norm_eps
    )


def _d_fake(x, residual, gates, weight, scale, base, norm_weight, magnitude, eps, norm_eps):
    return x.new_empty(x.shape), gates.new_empty(gates.shape), residual.new_empty(residual.shape)


direct_register_custom_op("hcu_hy4_d_ihc_chain", _d_chain, fake_impl=_d_fake)


def validate_trial(cfg, layer):
    from .runtime import is_hcu_platform
    p = cfg.parallel_config
    spec = cfg.speculative_config
    prop = torch.cuda.get_device_properties(torch.cuda.current_device())
    c = layer.config
    a = layer.hc_attn_layer
    b = layer.hc_mlp_layer
    if not (
        is_hcu_platform() and prop.gcnArchName.split(":")[0] == "gfx938"
        and prop.multi_processor_count == 64 and cfg.use_v2_model_runner
        and cfg.model_config.dtype == torch.bfloat16 and c.enable_ihc
        and c.hidden_size == 3072 and c.hc_mult == 4
        and _flag(_MASTER_SWITCH, default=True) and not envs.VLLM_BATCH_INVARIANT
        and (p.tensor_parallel_size, p.data_parallel_size, p.pipeline_parallel_size,
             p.prefill_context_parallel_size, p.decode_context_parallel_size) == (4, 1, 1, 1, 1)
        and not p.enable_expert_parallel and cfg.kv_transfer_config is None
        and spec is not None and spec.method == "dfly" and spec.num_speculative_tokens == 3
        and spec.rejection_sample_method == "standard"
        and all(h.hc_pre.hpc_op is None and h.hc_post.hpc_op is None for h in (a, b))
        and b.hc_pre.layernorm_epsilon == layer.post_attention_layernorm.variance_epsilon
    ):
        raise RuntimeError("Unqualified HY4 TP4 DFly3 iHC trial")
    logger.info_once("HY4 gfx938 TP4 D iHC chain selected")
"""

FORWARD = """
        from .flash_ihc_backend import validate_trial
        validate_trial(vllm_config, self)

    def _forward_ihc(self, positions, hidden_states):
        a, b = self.hc_attn_layer, self.hc_mlp_layer
        hidden_states = a.prepare_input(hidden_states)
        x, gates, residual = a.pre(hidden_states)
        x = self.self_attn(positions=positions, hidden_states=self.input_layernorm(x))
        h = b.hc_pre
        x, gates, residual = torch.ops.vllm.hcu_hy4_d_ihc_chain(
            x, residual, gates, h.hc_fn.weight, h.hc_scale, h.hc_base,
            self.post_attention_layernorm.weight, h.magnitude, h.hc_eps, h.layernorm_epsilon
        )
        return b.post(self.mlp(x), residual, gates), None
"""


def check(root, pins):
    for filename, expected in pins.items():
        p = root / filename
        if p.resolve() != p or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Requalify {p}")


TP8_PINS = {
    "hy4_n192.py": "59f9574c5cdd8dff34e057073f999271c5a3a86d4c4eae35fa05a38e77ef4358",
    "aiter_w4a8_moe.py": "838d3cc656a304d88f5c93c9efa73f89d6e9a6a081e63c2b5f2c5f645067210e",
    "fused_routing.py": "4240c5937008fa51e5610587da86de573934bfb0840b0f92714394152d59b413",
    "quantization.py": "31ffc323abbbfa983372b686baba19ac02849719d1580d9fb314506821a335cb",
}


def rewrite(model, backend, tp=4, drafts=3):
    if tp not in (4, 8):
        raise ValueError("Unsupported TP")
    chain = CHAIN.replace("(4, 1, 1, 1, 1)", f"({tp}, 1, 1, 1, 1)").replace(
        "TP4", f"TP{tp}"
    )
    if type(drafts) is not int or drafts not in ((2, 3, 5) if tp == 4 else (3,)):
        raise ValueError("Unsupported TP and DFly combination")
    chain = chain.replace(
        "spec.num_speculative_tokens == 3", f"spec.num_speculative_tokens == {drafts}"
    ).replace("DFly3", f"DFly{drafts}")
    anchor = "\n\n# The pinned Core HYV4 backbone"
    device = (
        'and torch.cuda.get_device_properties().gcnArchName.split(":")[0] == "gfx936"):'
    )
    if model.count(anchor) != 1 or backend.count(device) != 1:
        raise ValueError("Unexpected Flash source")
    model = model.replace(anchor, FORWARD + anchor)
    backend = backend.replace(device, device.replace("gfx936", "gfx938")) + chain
    compile(model, "model.py", "exec")
    compile(backend, "flash_ihc_backend.py", "exec")
    return model, backend


def rms_chain(source):
    """Match native RMSNorm's BF16 cast before affine, on an isolated kernel."""
    start = source.index("@triton.jit\ndef _ihc_post_pre_rms_norm_stage2(")
    end = source.index("def triton_ihc_post_pre_rms_norm(", start)
    body = source[start:end]
    old = "(output * reciprocal_rms * norm_weight)"
    new = "((output * reciprocal_rms).to(output_ptr.dtype.element_ty).to(tl.float32) * norm_weight)"
    if body.count(old) != 1:
        raise ValueError("Review RMSNorm affine")
    script = (
        """# SPDX-License-Identifier: Apache-2.0
# Derived from the upstream vLLM triton_ihc.py at staging time.
from vllm.triton_utils import tl, triton
from vllm.models.hy_v4.amd.triton_ihc import triton_ihc_post_pre_rms_norm
from ...hy4_constructor import bind_constructor

"""
        + body.replace(old, new)
        + """
rounded_chain = bind_constructor(triton_ihc_post_pre_rms_norm, {
    "_ihc_post_pre_rms_norm_stage2": _ihc_post_pre_rms_norm_stage2,
})
"""
    )
    compile(script, "_d_rms_chain.py", "exec")
    return script


def stage(src, dst, core, tp=4, drafts=3):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Fresh independent output required")
    check(core.resolve(strict=True), CORE)
    check(src / ROOT, PINS)
    if tp == 8:
        from stage_small import DIGESTS, TABLE

        check(src / ROOT, {**TP8_PINS, TABLE: DIGESTS[192]})
    model, backend = rewrite(
        *((src / ROOT / f).read_text() for f in PINS), tp=tp, drafts=drafts
    )
    rms = rms_chain((core / "amd/triton_ihc.py").read_text())
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    with (dst / ROOT / "_d_rms_chain.py").open("x") as file:
        file.write(rms)
    print("_d_rms_chain.py", hashlib.sha256(rms.encode()).hexdigest())
    for name, data in zip(PINS, (model, backend), strict=True):
        (dst / ROOT / name).write_text(data)
        print(name, hashlib.sha256(data.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument(
        "--core",
        type=Path,
        default=Path("/usr/local/lib/python3.12/site-packages/vllm/models/hy_v4"),
    )
    parser.add_argument("--tp", type=int, choices=(4, 8), default=4)
    parser.add_argument("--drafts", type=int, choices=(2, 3, 5), default=3)
    a = parser.parse_args()
    stage(a.src, a.dst, a.core, a.tp, a.drafts)
