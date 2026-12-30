# SPDX-License-Identifier: Apache-2.0
"""Replace only an identified Inductor pointwise activation + INT8 quant pair."""

import argparse
from pathlib import Path

from ep8_act_config import DEFAULT, selection
from ep8_variant import create
from stage_d8_peer import change
from stage_ep8_chain import MODEL
from stage_ep8_events import BASES

ATTN = "a88ce5c472984159af9113074bbf460bc0fafe3468f7452ba645cd94c28ee2e5"
MLP = "11ff9d544aacd39ac4b6a2ef9461357af26e5ef39519a86c652475ae5f5b81aa"


def model(code):
    marker = "        bind(self.layers)\n"
    return change(
        code,
        marker,
        marker
        + """        from .ep8_act_runtime import prepare as prepare_act
        prepare_act(self.layers)
""",
    )


def attention(code):
    mark = '        if getattr(self, "_gate_quant", False):'
    return change(
        code,
        mark,
        """        if getattr(self, "_ep8_gate", False) and torch.compiler.is_compiling():
            from .ep8_act_runtime import projection as activated_projection
            projected = activated_projection(self.o_proj,out,gate)
        elif getattr(self, "_gate_quant", False):""",
    )


def mlp(code):
    mark = "                result = result + self.shared_experts(flat)"
    return change(
        code,
        mark,
        """                if getattr(self, "_ep8_silu", False) and torch.compiler.is_compiling():
                    from .ep8_act_runtime import projection as activated_projection
                    both = self.shared_experts.gate_up_proj(flat)[0]
                    result = result + activated_projection(self.shared_experts.down_proj,both,None)
                else:
    """
        + mark,
    )


def additions(spec):
    selection(spec)

    def cli(code):
        mark = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
        return change(code, mark, '    env["HY4_EP8_ACT"]=' + repr(spec) + "\n" + mark)

    return (
        {
            "model.py": (MODEL, model),
            "attention.py": (ATTN, attention),
            "core_moe.py": (MLP, mlp),
        },
        {
            name: Path(__file__).with_name(name).read_text()
            for name in ("ep8_act_op.py", "ep8_act_runtime.py", "ep8_act_config.py")
        },
        cli,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", choices=BASES)
    p.add_argument("dest")
    p.add_argument("--widths", default=DEFAULT)
    a = p.parse_args()
    print(create(Path.cwd(), a.base, a.dest, *additions(a.widths)))
