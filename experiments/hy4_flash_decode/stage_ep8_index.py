# SPDX-License-Identifier: Apache-2.0
"""Build an isolated graph-only IndexPool variant, retaining all original slow paths."""

import argparse
from pathlib import Path
from textwrap import indent

from ep8_variant import create
from stage_d8_peer import change
from stage_ep8_events import BASES
from stage_ep8_score import INDEX

PINS = {
    "indexpool_triton.py": "d7c5ece4fbc58d25b3a4be4e5f5a35a7f70fe9c3aaa45273f0bfa1fc83505205",
    "indexpool_ops.py": "83bee758d2f2fcbf1cb7e927fb341f81dd377d13ded67c9c1ad958f2da1b1b15",
    "indexpool_prepare.py": "8c884cdb4c8b22b014c544e501b107e56da7e4cf409b3bac2a1d521da7e7554a",
}


def rewrite(code):
    marker = "        self._hcu_fullgraph_capture_bound = None\n"
    code = change(
        code,
        marker,
        marker
        + """        self._ep8_index = (os.environ.get("HY4_EP8_INDEX_FUSED") == "1"
            and vllm_config.parallel_config.data_parallel_size == 8
            and vllm_config.parallel_config.tensor_parallel_size == 1
            and vllm_config.parallel_config.enable_expert_parallel
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
            and vllm_config.parallel_config.decode_context_parallel_size == 1
            and getattr(vllm_config.speculative_config, "method", None) == "dfly"
            and getattr(vllm_config.speculative_config, "num_speculative_tokens", 0) == 5)
""",
    )
    anchor = "        write_km, write_tm = km.write_metadata or km, tm.write_metadata or tm\n"
    code = change(
        code,
        anchor,
        anchor
        + """        d8 = None
        if self._ep8_index:
            from .ep8_index_plan import plan
            d8 = plan(self,context,km,tm,tokens)
""",
    )
    a = code.index("            quant, scales = fwht_quantize(")
    b = code.index("        write_tails(", a)
    fallback = code[a:b]
    if "write_pool(" not in fallback:
        raise ValueError("Unexpected index layout")
    code = change(
        code,
        fallback,
        """            if d8 is None or not d8.write(
                    pooled, group_positions, cache, write_km.block_table,
                    group_owner, groups, group_live):
"""
        + indent(fallback, "    "),
    )
    marker = "            owner, logical, upper, live = step.query(prepare_query_metadata, km, self.ratio)\n"
    code = change(
        code,
        marker,
        marker
        + """        elif d8 is not None:
            owner, logical, upper, live = d8.metadata(km, prepare_query_metadata)
""",
    )
    a = code.index("        query = rotate_indexer(")
    b = code.index("        if (self._dg_mqa is not None", a)
    fallback = code[a:b]
    if "quant_q, scales_q = fwht_quantize(" not in fallback:
        raise ValueError("Unexpected index projection")
    return change(
        code,
        fallback,
        """        q8 = d8.score_query(query, positions[..., :tokens]) if d8 is not None else None
        if q8 is not None:
            quant_q, scales_q = q8
        else:
"""
        + indent(fallback, "    "),
    )


def cli(code):
    anchor = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
    return change(code, anchor, '    env["HY4_EP8_INDEX_FUSED"]="1"\n' + anchor)


def modifications(_):
    return {
        "compressed_indexer.py": (INDEX, rewrite),
        **{k: (v, str) for k, v in PINS.items()},
    }


def extensions():
    return {
        n: Path(__file__).with_name(n).read_text()
        for n in ("ep8_index_plan.py", "ep8_index_op.py")
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", choices=BASES)
    a = p.parse_args()
    print(
        create(
            Path.cwd(),
            a.base,
            {"sm98": "xs98", "lr98": "xl98"}[a.base],
            modifications(a.base),
            extensions(),
            cli,
        )
    )
