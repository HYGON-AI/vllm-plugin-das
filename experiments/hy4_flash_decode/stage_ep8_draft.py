# SPDX-License-Identifier: Apache-2.0
"""Create a DFly-only small-head experiment. Never change the target K2048 branch."""

import argparse
from pathlib import Path

from ep8_variant import create
from stage_d8_peer import change
from stage_ep8_events import BASES
from stage_ep8_slots import SPARSE

DRAFT = "8d0cc0f9417d44a1fcf8ae5499d8bd51b7afc3d54da6d18e2dbc413bf90a9105"


def patch_draft(code):
    at = "        self._bind_attention_compile_boundary(vllm_config)\n"
    return change(
        code,
        at,
        """        from .ep8_draft_heads import attach as attach_draft
        attach_draft(self, vllm_config, config)
"""
        + at,
    )


def patch_sparse(code):
    at = "    def _use_fp8_small_heads(self, q, cache, indices):\n"
    code = change(
        code,
        at,
        at
        + """        if hasattr(self, "_ep8_draft_id"):
            from .ep8_draft_heads import accepts
            return accepts(self,q,cache,indices,torch)
""",
    )
    at = "        return result[:, :, :heads], lse[:, :heads]"
    return change(
        code,
        at,
        """        if hasattr(self,"_ep8_draft_id") and torch.cuda.is_current_stream_capturing():
            from .ep8_draft_heads import record
            record(self,q,kv_c_and_k_pe_cache,private_indices,padded)
"""
        + at,
    )


def cli(code):
    at = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
    return change(code, at, '    env["HY4_EP8_DRAFT_HEADS"]="32"\n' + at)


def extensions():
    f = Path(__file__).with_name("ep8_draft_heads.py")
    return {f.name: f.read_text()}


def modifications(_):
    return {
        "dfly.py": (DRAFT, patch_draft),
        "sparse_backend.py": (SPARSE, patch_sparse),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", choices=BASES)
    a = p.parse_args()
    print(
        create(
            Path.cwd(),
            a.base,
            {"sm98": "hs98", "lr98": "hl98"}[a.base],
            modifications(a.base),
            extensions(),
            cli,
        )
    )
