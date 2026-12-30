# SPDX-License-Identifier: Apache-2.0
"""Install only in an isolated EP8 Inductor target plugin."""

from pathlib import Path

from ep8_rotary_plan import parse
from stage_d8_peer import change
from stage_ep8_act import ATTN


def attention(code):
    at = "        self.indexer_rope_emb = self.rotary_emb"
    code = change(
        code,
        at,
        """        from .ep8_rotary import configure as configure_ep8_rotary
        self._ep8_rotary_plan = configure_ep8_rotary(vllm_config,self)
"""
        + at,
    )
    return change(
        code,
        "        if positions.ndim == 2:",
        """        if positions.ndim == 2 and torch.compiler.is_compiling():
            from .ep8_rotary import apply as apply_ep8_rotary
            cache = self.rotary_emb._match_cos_sin_cache_dtype(q)
            k_pe = apply_ep8_rotary(positions, q, k_pe, cache, self._ep8_rotary_plan)
        elif positions.ndim == 2:""",
    )


def additions(spec):
    parse(spec)

    def cli(src):
        key = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
        return change(src, key, f'    env["HY4_EP8_ROTARY"]="{spec}"\n' + key)

    return (
        {"attention.py": (ATTN, attention)},
        {
            name: Path(__file__).with_name(name).read_text()
            for name in ["ep8_rotary.py", "ep8_rotary_plan.py"]
        },
        cli,
    )
