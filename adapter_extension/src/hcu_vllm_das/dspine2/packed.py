# SPDX-License-Identifier: Apache-2.0
"""Translate vLLM's gathered QSA and GDN inputs for Tencent's packed b8 draft."""

from importlib.util import find_spec

import torch
from torch.nn import functional as F


def pack(config, weights, embedding, head, *, max_batch=8):
    if find_spec(f"{__package__}.dspine_local") is None:
        return None
    from .dspine_local.model import Qwen4DSpine2DraftModel

    draft = Qwen4DSpine2DraftModel(config)
    # The imported kernels use fixed b8 geometry and packed rows. Never let
    # a different checkpoint layout or padded vocabulary reach them.
    if not embedding.is_contiguous() or not head.is_contiguous():
        return None
    if draft.cfg != type(draft.cfg)():
        return None
    draft.load_weights(weights.items())
    draft.bind_target_vocab_and_pack(embedding, head, use_fp8=False, max_bs=max_batch)
    return draft


def compact(prefix, valid):
    # Slot numbers are offsets into this layer's [B * T, 2, 512] view.
    # Each row can have holes before its local window. Counts alone are
    # insufficient, and a padded short row must never borrow the next row.
    n, width = valid.shape
    if not (0 < width <= 2048 and prefix.shape == (n, width, 2, 512)):
        raise ValueError("Unexpected DSpine2 QSA memory layout")
    k, v = prefix.flatten(0, 1).chunk(2, -1)
    ids = torch.arange(valid.numel(), device=valid.device, dtype=torch.int32).view_as(
        valid
    )
    sentinel = 2147483647
    keep = torch.where(valid, ids, sentinel).sort(-1).values
    slots = torch.where(keep == sentinel, 0, keep)
    return k, v, F.pad(slots, (0, 2048 - width)), valid.sum(-1, dtype=torch.int32)


def propose(draft, layers, input_ids, positions, last, aux, qsa_memory, gdn_memory):
    n = len(input_ids)
    # The graph holds workspace addresses. Never grow that workspace after capture.
    if not (1 <= n <= 8 or n == 16) or n > draft._ws.max_bs:
        raise ValueError(
            "DSpine2 batch must fit the packed workspace and be 1..8 or 16"
        )
    k, v, slots, counts = {}, {}, {}, {}
    for j in layers:
        k[j], v[j], slots[j], counts[j] = compact(*qsa_memory(j))
    output, _, _ = draft.forward_draft_step(
        anc_tok=input_ids,
        anc_pos=positions,
        valid_prev=positions > 0,
        h_prev=last,
        aux_prev=aux,
        qsa_k_pools=k,
        qsa_v_pools=v,
        qsa_sel_slots=slots,
        qsa_sel_cnts=counts,
        gdn_ssm_pools={j: r[0] for j, r in gdn_memory.items()},
        gdn_mamba_slots=None,
        gdn_bnd_x={j: r[1] for j, r in gdn_memory.items()},
        gdn_bnd_valid=positions[:, None] + torch.arange(-2, 1, device=positions.device)
        > 0,
        gdn_k_last=True,
    )
    # The packed backend returns a view of its reusable token buffer.
    return output.clone()
