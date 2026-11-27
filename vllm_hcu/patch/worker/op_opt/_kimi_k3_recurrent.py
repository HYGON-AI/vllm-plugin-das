# SPDX-License-Identifier: Apache-2.0
"""Default-on tuned KDA recurrence for the tested K3 TP4 decode contract."""
from __future__ import annotations

import functools
import importlib
import os

import torch
from vllm.logger import init_logger
from vllm_hcu.platforms import envs as henvs
from ._common import require_callable, require_exact_signature

logger = init_logger("vllm.hcu.k3_recurrent")
_MARKER = "_vllm_hcu_k3_boltops_recurrent"
_ARGS = ("q", "k", "v", "raw_g", "raw_beta", "A_log", "dt_bias",
         "lower_bound", "initial_state", "cu_seqlens", "ssm_state_indices",
         "num_accepted_tokens", "out", "fuse_gate")


def install(target):
    backend = os.environ.get("VLLM_HCU_K3_KDA_RECURRENT_BACKEND", "boltops").lower()
    if backend not in ("native", "boltops"):
        raise ValueError("VLLM_HCU_K3_KDA_RECURRENT_BACKEND must be native or boltops")
    if backend == "native" or not henvs.optional_custom_op_enabled():
        return False
    original = require_callable(target, "fused_recurrent_kda", "Kimi K3 fused_recurrent_kda")
    if getattr(original, _MARKER, False):
        return False
    provider = importlib.import_module("boltops.fla.kda")
    candidate = require_callable(provider, "fused_recurrent_kda", "boltops.fla.kda")
    require_exact_signature(
        candidate, "boltops.fla.kda.fused_recurrent_kda",
        positional=(*_ARGS, "null_state_index"),
        defaults={"num_accepted_tokens": None, "out": None, "fuse_gate": None,
                  "null_state_index": 0},
    )

    @functools.wraps(original)
    def recurrent(q, k, v, raw_g, raw_beta, A_log, dt_bias, lower_bound,
                  initial_state, cu_seqlens, ssm_state_indices,
                  num_accepted_tokens=None, out=None, fuse_gate=None):
        eligible = (
            henvs.optional_custom_op_enabled()
            and q.is_cuda and q.dtype == torch.bfloat16 and q.ndim == 4
            and q.shape[0] == 1 and q.shape[-2:] == (24, 128)
            and initial_state.dtype == torch.float32
            and ssm_state_indices.ndim == 2
            and num_accepted_tokens is not None and out is not None
            and dt_bias is not None and fuse_gate is not False
            and 1 <= cu_seqlens.numel() - 1 <= 16
        )
        kwargs = dict(q=q, k=k, v=v, raw_g=raw_g, raw_beta=raw_beta, A_log=A_log,
                      dt_bias=dt_bias, lower_bound=lower_bound,
                      initial_state=initial_state, cu_seqlens=cu_seqlens,
                      ssm_state_indices=ssm_state_indices,
                      num_accepted_tokens=num_accepted_tokens, out=out,
                      fuse_gate=fuse_gate)
        if not eligible:
            return original(**kwargs)
        logger.info_once("Kimi K3 TP4 decode uses tuned BoltOPs KDA (NULL_BLOCK_ID=0)")
        return candidate(**kwargs, null_state_index=0)

    setattr(recurrent, _MARKER, True)
    target.fused_recurrent_kda = recurrent
    return True
