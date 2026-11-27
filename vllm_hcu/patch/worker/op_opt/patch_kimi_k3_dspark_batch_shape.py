# SPDX-License-Identifier: Apache-2.0
"""Keep DSpark's padded token and metadata-row counts rectangular."""
from __future__ import annotations

import functools
from inspect import signature
from types import ModuleType

from ._common import PatchCompatibilityError, load_exact_module, require_class

TARGET_MODULE = "vllm.v1.worker.gpu.spec_decode.dspark.speculator"
PATCH_ID = "worker.op_opt.kimi_k3.dspark_batch_shape"
TARGETS = (f"{TARGET_MODULE}.DSparkSpeculator._build_draft_attn_metadata",)
_MARKER = "_vllm_hcu_dspark_batch_shape_applied"


def _uniform_padded_rows(num_reqs, num_reqs_padded, num_tokens_padded,
                         query_len, max_num_reqs, max_num_tokens):
    if not (0 <= num_reqs <= num_reqs_padded <= max_num_reqs):
        raise RuntimeError("DSpark invalid request counts/capacity")
    if query_len <= 0 or not (0 <= num_tokens_padded <= max_num_tokens):
        raise RuntimeError("DSpark invalid query length/token capacity")
    if num_tokens_padded == 0 and num_reqs == 0:
        return num_reqs_padded
    rows, remainder = divmod(num_tokens_padded, query_len)
    if remainder or not (num_reqs_padded <= rows <= max_num_reqs):
        raise RuntimeError(
            f"DSpark non-rectangular dispatch: tokens={num_tokens_padded}, "
            f"query_len={query_len}, live_rows={num_reqs}, "
            f"descriptor_rows={num_reqs_padded}, capacity={max_num_reqs}"
        )
    return rows


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    if getattr(target, _MARKER, False):
        return False
    cls = require_class(target, "DSparkSpeculator", TARGETS[0])
    original = cls._build_draft_attn_metadata
    sig = signature(original)
    expected = (
        "self", "num_reqs", "num_reqs_padded", "num_tokens_padded",
        "seq_lens_cpu_upper_bound", "step", "num_query_per_req", "causal",
        "query_start_loc_np", "dcp_local_seq_lens",
    )
    if tuple(sig.parameters) != expected:
        raise PatchCompatibilityError(f"unexpected DSpark metadata signature: {sig}")

    @functools.wraps(original)
    def build(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        # This hook repairs only the fixed-size DSpark query block. Preserve
        # the inherited contract/error for explicit or variable-length layouts.
        if (self.draft_attn_layer_names
                and values["query_start_loc_np"] is None
                and values["num_query_per_req"] is None):
            values["num_reqs_padded"] = _uniform_padded_rows(
                values["num_reqs"], values["num_reqs_padded"],
                values["num_tokens_padded"], self.num_query_per_req,
                self.max_num_reqs, self.max_num_tokens,
            )
        # The existing prepare-inputs kernel has already set padded seq_lens
        # to zero, padded query starts to the final real offset and slots to
        # PAD_SLOT_ID. Do not change the DP token budget or any real request.
        return original(*bound.args, **bound.kwargs)

    cls._build_draft_attn_metadata = build
    setattr(target, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
