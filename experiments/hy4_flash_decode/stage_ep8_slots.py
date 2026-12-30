# SPDX-License-Identifier: Apache-2.0
"""Build an isolated EP8 slot-mapping candidate from the validated decode plugin."""

import argparse
from pathlib import Path

from ep8_variant import create
from stage_d8_peer import change
from stage_ep8_events import BASES

SPARSE = "d56c6b4852f6651d9588eb373c50587b6c5e84262f184f84585428b1d476f440"


def rewrite(code):
    pin = "            self._hcu_d_h32 = self.num_heads == 32\n"
    code = change(
        code,
        pin,
        pin
        + """            self._ep8_slots = os.environ.get("HY4_EP8_SLOTS") == "1"
""",
    )
    old = "        fp8_fallback = super()._forward_fp8_kv_mixed_batch\n"
    code = change(
        code,
        old,
        old
        + """        if kernel_metadata is None and getattr(self, "_ep8_slots", False):
            from .ep8_slots import run
            slot_output = run(self, q, kv_c_and_k_pe_cache, topk_indices, attn_metadata,
                              FlashMLASparseMetadata.FP8KernelMetadata, _fp8_kv_pages)
            if slot_output is not None:
                return slot_output
""",
    )
    kw = "        kernel_metadata: FlashMLASparseMetadata.FP8KernelMetadata | None,\n"
    code = change(code, kw, kw + "        *, owned_slots=None,\n")
    clone = """        private_indices = (
            topk_indices.clone(memory_format=torch.contiguous_format)
            if use_window_prefix and heads == 64 else topk_indices.clone()
        )"""
    return change(
        code,
        clone,
        """        if owned_slots is not None:
            if not (owned_slots.shape == topk_indices.shape and owned_slots.is_contiguous()
                    and owned_slots.device == q.device and owned_slots.dtype == torch.int32
                    and (use_window_prefix or use_small_heads)):
                raise RuntimeError("Bad private EP8 indices")
            private_indices = owned_slots
        else:
"""
        + "\n".join("    " + l for l in clone.splitlines()),
    )


def cli(code):
    anchor = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
    return change(code, anchor, '    env["HY4_EP8_SLOTS"]="1"\n' + anchor)


def modifications(_):
    return {"sparse_backend.py": (SPARSE, rewrite)}


def extensions():
    return {
        n: Path(__file__).with_name(n).read_text()
        for n in ("ep8_slots.py", "ep8_slot_op.py")
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", choices=BASES)
    a = p.parse_args()
    print(
        create(
            Path.cwd(),
            a.base,
            {"sm98": "ps98", "lr98": "pl98"}[a.base],
            modifications(a.base),
            extensions(),
            cli,
        )
    )
