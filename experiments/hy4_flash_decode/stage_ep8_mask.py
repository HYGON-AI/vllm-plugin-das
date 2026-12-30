# SPDX-License-Identifier: Apache-2.0
"""Preserve logical expert order, applying the live MRv2 padding flag at output."""

import argparse
from pathlib import Path

from ep8_variant import create
from stage_d8_peer import change
from stage_ep8_events import BASES

ROUTER = "5b289fa838d73e2f7c43ec9d82228508144fe06fcf304eab30e2e364061457c3"
SIGMOID = "4728681d49aacf8fac59f4c6751f55d968fd2c8930f958c70124916381ca2397"


def gate(code):
    code = change(
        code,
        "PRECOMPUTED: tl.constexpr = False):",
        "PRECOMPUTED: tl.constexpr = False, Padding=None):",
    )
    before = "    tl.store(Indices + row * 16 + slot, ids)"
    code = change(
        code,
        before,
        """    if Padding is not None:
        inactive = tl.load(Padding + row)
        ids = tl.where(inactive, -1, ids)
        weights = tl.where(inactive, 0., weights)
"""
        + before,
    )
    code = change(
        code,
        "scale, *, precomputed=False):",
        "scale, *, precomputed=False, padding=None):",
    )
    return change(
        code,
        "weights, indices, scale, precomputed,",
        "weights, indices, scale, precomputed, padding,",
    )


ENTRY = """
_ep8_masks_seen = set()


def _route_masked(logits: torch.Tensor, bias: torch.Tensor, scale: float,
                  use_int64: bool, padding: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
    from .sigmoid_gate import flash_sigmoid_gate

    rows = logits.shape[0]
    weights, ids = _native_ll_route_fake(logits, bias, scale, use_int64)
    # Keep the original FP32 sigmoid kernel to preserve near-tie expert order.
    flash_sigmoid_gate(torch.sigmoid(logits), bias, weights, ids, scale,
                       precomputed=True, padding=padding)
    if torch.cuda.is_current_stream_capturing() and rows not in _ep8_masks_seen:
        print('EP8_MASKED_OUTPUT',os.getpid(),rows,flush=True)
        _ep8_masks_seen.add(rows)
    return weights, ids


def _route_masked_fake(logits,bias,scale,use_int64,padding):
    return _native_ll_route_fake(logits,bias,scale,use_int64)


direct_register_custom_op('hcu_hyv4_flash_ep8_masked', _route_masked, fake_impl=_route_masked_fake)


"""

USE = """        if (getattr(self, "_ep8_mask_out", False)
                and rows in (6,12,18,24,30,36,42,48) and is_forward_context_available()):
            pad = get_forward_context().is_padding
            if (pad is not None and pad.ndim == 1 and pad.shape[0] >= rows
                    and pad.device == router_logits.device and pad.is_contiguous()
                    and pad.dtype == torch.bool):
                return torch.ops.vllm.hcu_hyv4_flash_ep8_masked(
                    router_logits,self.e_score_correction_bias,float(self.routed_scaling_factor),
                    indices_type is None or indices_type == torch.int64,pad[:rows])
"""


def router(code):
    anchor = "def _routing_contract(router):"
    code = change(code, anchor, ENTRY + anchor)
    marker = "        weights, ids = torch.ops.vllm.hcu_hyv4_flash_ll_routing("
    code = change(code, marker, USE + marker)
    old = "    router._hcu_flash_native_ll = native_ll"
    return change(
        code,
        old,
        old
        + """
    router._ep8_mask_out = (native_ll and p.data_parallel_size == 8
        and os.getenv("HY4_EP8_MASK_OUT") == "1" and envs.VLLM_MOE_SKIP_PADDING
        and extra.get("hy4_decode_ep8_trial") is True
        and getattr(cfg.speculative_config, "num_speculative_tokens", 0) == 5)""",
    )


def modifications(_):
    return {"fused_routing.py": (ROUTER, router), "sigmoid_gate.py": (SIGMOID, gate)}


def cli(code):
    anchor = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
    return change(code, anchor, '    env["HY4_EP8_MASK_OUT"]="1"\n' + anchor)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", choices=BASES)
    a = p.parse_args()
    print(
        create(
            Path.cwd(),
            a.base,
            {"sm98": "ms98", "lr98": "ml98"}[a.base],
            modifications(a.base),
            {},
            cli,
        )
    )
