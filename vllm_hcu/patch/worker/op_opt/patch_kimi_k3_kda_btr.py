# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Share KDA metadata between same-kv-group sibling builds (0.28.1).

Why: 0.28.1's ``build_attn_metadata`` loops kv-cache groups and, for each,
runs the full KDA/GDN metadata build for EVERY attention group in that
group. The night trace measured ~2.2 ms per build and 69 builds in one
decode window. For two attention groups that share one kv-cache group the
build input is literally the same ``CommonAttentionMetadata`` object, and
the deployed 0.28.1 build body (``v1/attention/backends/gdn_attn.py:build``,
read from the nmz16 container on 2026-11-18) derives every field of
``GDNAttentionMetadata`` from:

- that ``CommonAttentionMetadata`` (block table, query lengths, seq lens,
  ``num_reqs``, ``compute_num_computed_tokens``), and
- builder configuration only. Grepping the build body for ``self.*`` yields
  exactly ``kv_cache_spec``, ``num_spec``, ``use_spec_decode``,
  ``use_full_cuda_graph``, ``decode_cudagraph_max_bs``, ``_build_chunk_metadata``
  and ``vllm_config.cache_config.mamba_cache_mode`` -- every one of them is
  part of the config fingerprint below (``_build_chunk_metadata`` is a class
  method, covered by the class-identity check).

There is no layer-specific input: two sibling builds with the SAME common
metadata object and matching config produce identical metadata. This patch
therefore reuses the *object* (bit-exact, no dataclass surgery) instead of
re-running the build — it never re-derives indices, so there is no index
math to get wrong.

The fork's ``update_block_table`` route is deliberately NOT ported: 0.28.1
has no ``supports_update_block_table`` / ``update_block_table`` routing,
and the fork's wrapper gate (``fast_prefill``/``req_idx`` parameters)
cannot even install on this base.

Engagement is feature-detected, never assumed, and DEFAULT-ON (team ruling;
the reuse is the exact same object the stock build returned, so enabling it
cannot change any consumer's view of the metadata):

- ``VLLM_HCU_K3_KDA_BLOCK_TABLE_REUSE=0`` disarms the wrapper;
- only pure decode steps, only non-capture calls;
- a build is reused only when the call-level inputs prove equivalence:
  same ``CommonAttentionMetadata`` object, same builder class, equal
  ``kv_cache_spec`` / ``num_spec`` / ``use_spec_decode`` /
  ``mamba_cache_mode`` / ``use_full_cuda_graph`` /
  ``decode_cudagraph_max_bs``; any mismatch runs the untouched original
  build;
- the interception point is a per-call, per-instance ``build`` shim on the
  KDA builders installed by the ``build_attn_metadata`` wrapper, so the
  later builds are genuinely skipped (not replaced after the fact).

Signature anchoring: the registration guard pins the deployed base's flat
21-parameter POSITIONAL_OR_KEYWORD surface (``vllm 0.28.1+das.77acaf6`` has
no ``*`` marker) and also accepts the fork's ``*``-separated declaration, so
a base swap between the two can never crash worker init at patch
registration. Optional tail arguments are folded back from positional calls
before the decode gate, so a caller that passes them positionally is gated
exactly like one that passes them by keyword.

Quality data: the enable probe logs one bounded INFO line per process for
every diagnostic outcome, so a serving log distinguishes "never engaged"
from "engaged, no duplicate siblings":

- ``HCU KDA btr28 probe: armed on ...`` -- registration happened;
- ``first call gated out (capture=..., step switch=...)`` -- the decoder
  gate refused the first call it saw;
- ``first decode call saw N KDA builder(s) (need >=2); all builder
  classes=[...]`` -- decode was recognised but the call has no sibling
  KDA builders (the patch is a no-op there);
- ``HCU KDA btr28: builders=N built=B reused=R distinct=D`` -- the first
  genuinely engaged call, logged even when ``reused == 0``.

``btr28_stats()`` exposes the counters of the last engaged call, and
``python -m vllm_hcu.patch.worker.op_opt.patch_kimi_k3_kda_btr`` dumps the
last engaged call's probe.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
from dataclasses import fields as dc_fields
from dataclasses import is_dataclass
from types import ModuleType
from typing import Any

from ._common import (
    PatchCompatibilityError,
    already_applied,
    load_exact_module,
    require_callable,
    require_exact_signature,
)

# The "vllm." prefix keeps the mandatory armed/reuse INFO lines visible in a
# serve log: vLLM's dictConfig only attaches its handler to the vllm logger,
# so a plain logging.getLogger(__name__) record is silently dropped
# (patch_kimi_k3_eager_ar.py documents the same failure mode).
_logger = logging.getLogger("vllm.hcu.k3_kda_btr")

UTILS_MODULE = "vllm.v1.worker.gpu.attn_utils"
KDA_MODULE = "vllm.models.kimi_k3.amd.kda_metadata"
BUILDER_NAME = "KimiK3ROCmKDAMetadataBuilder"
PATCH_ID = "worker.op_opt.kimi_k3.kda_decode_block_table_reuse"
TARGET_MODULE = UTILS_MODULE
# Only build_attn_metadata is patched. The KDA builder class is the
# interception *surface*, not a patched target: builders are detected at
# call time by exact ``type(builder).__name__``. If the class is renamed or
# moved in a future base, the builder list comes back empty and every build
# runs stock -- fail-safe, no crash, and the enable probe shows reused == 0.
TARGETS = (f"{UTILS_MODULE}.build_attn_metadata",)
_MARKER = "_vllm_hcu_kimi_kda_btr28_applied"
_WRAPPER = "_vllm_hcu_kimi_kda_btr28_wrapper"

_ENV = "VLLM_HCU_K3_KDA_BLOCK_TABLE_REUSE"

# Audited ``build_attn_metadata`` surface. The deployed nmz base
# (``vllm 0.28.1+das.77acaf6``) declares the tail parameters
# POSITIONAL_OR_KEYWORD -- its source carries no ``*`` marker -- so the
# anchoring contract is one flat 21-name row. The fork base separates the
# same tail with ``*``; both declarations are accepted so a base swap never
# latently breaks worker init at patch-registration time.
_REQUIRED_NAMES = (
    "attn_groups",
    "num_reqs",
    "num_tokens",
    "query_start_loc_gpu",
    "query_start_loc_cpu",
    "max_query_len",
    "seq_lens",
    "max_seq_len",
    "block_tables",
    "slot_mappings",
    "kv_cache_config",
)
_TAIL_NAMES = (
    "seq_lens_cpu_upper_bound",
    "dcp_local_seq_lens",
    "positions",
    "is_prefilling",
    "mm_req_doc_ranges",
    "model_specific_attn_metadata",
    "for_cudagraph_capture",
    "causal",
    "rswa_prefix_lens",
    "ubatch_idx",
)
_TAIL_DEFAULTS = {
    "seq_lens_cpu_upper_bound": None,
    "dcp_local_seq_lens": None,
    "positions": None,
    "is_prefilling": None,
    "mm_req_doc_ranges": None,
    "model_specific_attn_metadata": None,
    "for_cudagraph_capture": False,
    "causal": True,
    "rswa_prefix_lens": None,
    "ubatch_idx": 0,
}
_FLAT_NAMES = _REQUIRED_NAMES + _TAIL_NAMES
#: Positional index of each optional name in the deployed flat row, used to
#: fold positionally passed tail arguments back into a keyword view.
_TAIL_POSITION = {
    name: len(_REQUIRED_NAMES) + index
    for index, name in enumerate(_TAIL_NAMES)
}
_SIGNATURE_VARIANTS = (
    (_FLAT_NAMES, ()),  # deployed 0.28.1+das.77acaf6: no '*' marker
    (_REQUIRED_NAMES, _TAIL_NAMES),  # fork base: '*' before the tail
)

_STATE = threading.local()


def reset_probe_state() -> None:
    """Drop stashed counters/probe objects (test isolation helper)."""

    _STATE.__dict__.clear()


def last_probe() -> Any:
    """Metadata object reused by the last engaged call (probe only)."""

    return getattr(_STATE, "last_probe", None)


def _enabled() -> bool:
    # Default ON (team ruling): the reuse returns the stock build's own
    # object, so it cannot alter any consumer; =0 is the kill switch.
    return os.environ.get(_ENV, "1").strip().lower() != "0"


def _require_build_attn_metadata_signature(original: Any) -> None:
    """Pin the audited surface across the flat and star declarations."""

    last_error: Exception | None = None
    for positional, keyword_only in _SIGNATURE_VARIANTS:
        try:
            require_exact_signature(
                original,
                TARGETS[0],
                positional=positional,
                keyword_only=keyword_only,
                defaults=_TAIL_DEFAULTS,
            )
            return
        except PatchCompatibilityError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def _call_view(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keyword view of one call, folding positionally passed tail args."""

    view = dict(kwargs)
    for name, index in _TAIL_POSITION.items():
        if name not in view and len(args) > index:
            view[name] = args[index]
    return view


def _log_probe_once(key: str, message: str, *args: Any) -> None:
    """Emit one bounded INFO line per diagnostic outcome (enable probe)."""

    seen = getattr(_STATE, "probe_seen", None)
    if seen is None:
        seen = _STATE.probe_seen = set()
    if key in seen:
        return
    seen.add(key)
    _logger.info(message, *args)


def _builder_class_names(attn_groups: Any, ubatch_idx: int) -> list[str]:
    """Class names of every metadata builder in this call (probe only)."""

    names: set[str] = set()
    try:
        for group_list in attn_groups:
            for attn_group in group_list:
                builder = attn_group.get_metadata_builder(ubatch_idx)
                names.add(type(builder).__name__)
    except Exception:  # pragma: no cover - probe must never break a build
        pass
    return sorted(names)


def _step_switch_repr(view: dict[str, Any]) -> str:
    """Which step-switch input this call carries (probe diagnostics only)."""

    if view.get("is_prefilling") is not None:
        return "is_prefilling kwarg"
    model_specific = view.get("model_specific_attn_metadata")
    if getattr(model_specific, "is_prefilling", None) is not None:
        return "model_specific.is_prefilling"
    return "none"


def _step_is_decode_only(kwargs: dict[str, Any]) -> bool:
    """True when this call builds metadata for a pure decode step.

    The hybrid K3.1 state carries the step switch either on the
    ``is_prefilling`` kwarg or on its ``model_specific_attn_metadata``
    (``MambaHybridAttnMetadata.is_prefilling``). Capture calls never
    participate.
    """
    if kwargs.get("for_cudagraph_capture", False):
        return False
    model_specific = kwargs.get("model_specific_attn_metadata")
    is_prefilling = kwargs.get("is_prefilling")
    if is_prefilling is None:
        is_prefilling = getattr(model_specific, "is_prefilling", None)
    if is_prefilling is None:
        return False
    if isinstance(is_prefilling, bool):
        return not is_prefilling
    try:
        if bool(is_prefilling.any().item()):
            return False
        return is_prefilling.numel() > 0
    except Exception:  # pragma: no cover - defensive, stock wins
        return False


def _find_common_attention_metadata(*args, **kwargs) -> Any | None:
    """Locate the CommonAttentionMetadata argument (duck-typed)."""

    candidates = list(args) + list(kwargs.values())
    for value in candidates:
        if value is None:
            continue
        if hasattr(value, "block_table_tensor") and hasattr(
            value, "query_start_loc"
        ):
            return value
    return None


def _mamba_cache_mode(builder: Any) -> Any:
    vllm_config = getattr(builder, "vllm_config", None)
    cache_config = getattr(vllm_config, "cache_config", None)
    return getattr(cache_config, "mamba_cache_mode", None)


def _config_matches(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["type"] is not b["type"]:
        return False
    for name in (
        "num_spec",
        "use_spec_decode",
        "mamba_cache_mode",
        "use_full_cuda_graph",
        "decode_cudagraph_max_bs",
    ):
        if a[name] != b[name]:
            return False
    spec_a, spec_b = a["kv_cache_spec"], b["kv_cache_spec"]
    if spec_a is spec_b or (spec_a is None and spec_b is None):
        return True
    try:
        return bool(spec_a == spec_b)
    except Exception:  # pragma: no cover - defensive: never reuse unsure
        return False


def _builder_config(builder: Any) -> dict[str, Any]:
    # Covers every ``self.<attr>`` the deployed 0.28.1 build body reads
    # (verified by grepping that function), so equal fingerprints imply an
    # identical build result for the same common-metadata object.
    return {
        "type": type(builder),
        "num_spec": getattr(builder, "num_spec", None),
        "use_spec_decode": getattr(builder, "use_spec_decode", None),
        "kv_cache_spec": getattr(builder, "kv_cache_spec", None),
        "mamba_cache_mode": _mamba_cache_mode(builder),
        "use_full_cuda_graph": getattr(builder, "use_full_cuda_graph", None),
        "decode_cudagraph_max_bs": getattr(
            builder, "decode_cudagraph_max_bs", None
        ),
    }


def probe_structure(metadata: Any) -> dict[str, Any]:
    """Summarize a metadata object for the enable review (host only)."""

    if metadata is None:
        return {"present": False}
    return {
        "present": True,
        "type": type(metadata).__name__,
        "dataclass": is_dataclass(metadata),
        "fields": (
            [f.name for f in dc_fields(metadata)]
            if is_dataclass(metadata)
            else None
        ),
        "last_state": btr28_stats(),
    }


def _kda_builders(attn_groups: Any, ubatch_idx: int) -> list[Any]:
    """KDA-class builder instances participating in this call."""

    builders: list[Any] = []
    try:
        for group_list in attn_groups:
            for attn_group in group_list:
                builder = attn_group.get_metadata_builder(ubatch_idx)
                if type(builder).__name__ == BUILDER_NAME:
                    builders.append(builder)
    except Exception:  # pragma: no cover - defensive, stock wins
        return []
    return builders


def _shim_builder(builder: Any, state: dict[str, Any]) -> tuple[Any, Any]:
    """Install a per-call ``build`` shim on one builder instance.

    ``state["shared"]`` maps ``id(common_metadata)`` to the metadata built
    for that kv-cache group plus its config fingerprint. A sibling build
    with the same common-metadata object and a matching config returns that
    very object; anything else calls the untouched original build.

    Returns ``(builder, previous_attribute)`` so the caller can restore.
    """

    original_build = builder.build
    config = _builder_config(builder)

    @functools.wraps(original_build)
    def shared_build(*args, **kwargs):
        common = _find_common_attention_metadata(*args, **kwargs)
        if common is None:
            state["unproven"] += 1
            return original_build(*args, **kwargs)
        key = id(common)
        entry = state["shared"].get(key)
        if entry is not None:
            metadata, entry_config, source = entry
            if source is not builder and _config_matches(entry_config, config):
                state["reused"] += 1
                if state["reused"] == 1:
                    _STATE.last_probe = metadata
                return metadata
            state["distinct"] += 1
            return original_build(*args, **kwargs)
        metadata = original_build(*args, **kwargs)
        state["built"] += 1
        # Keep the object alive so its id cannot be recycled mid-call.
        state["shared"][key] = (metadata, config, builder)
        return metadata

    previous = builder.__dict__.get("build", None)
    builder.build = shared_build
    return builder, previous


def _restore_builder(builder: Any, previous: Any) -> None:
    try:
        if previous is None:
            del builder.build
        else:
            builder.build = previous
    except Exception:  # pragma: no cover - defensive
        pass


def apply_to_module(module: ModuleType) -> bool:
    utils = load_exact_module(UTILS_MODULE, module)
    wrapped = ((utils, "build_attn_metadata", TARGETS[0], _WRAPPER),)
    if already_applied(utils, _MARKER, wrapped):
        return False

    original = require_callable(utils, "build_attn_metadata", TARGETS[0])
    _require_build_attn_metadata_signature(original)

    @functools.wraps(original)
    def btr28_build_attn_metadata(*args, **kwargs):
        if not _enabled():
            return original(*args, **kwargs)
        view = _call_view(args, kwargs)
        if not _step_is_decode_only(view):
            _log_probe_once(
                "gated",
                "HCU KDA btr28 probe: first call gated out (capture=%s, "
                "step switch=%s)",
                bool(view.get("for_cudagraph_capture", False)),
                _step_switch_repr(view),
            )
            return original(*args, **kwargs)
        attn_groups = args[0] if args else view.get("attn_groups")
        ubatch_idx = int(view.get("ubatch_idx") or 0)
        builders = _kda_builders(attn_groups, ubatch_idx)
        if len(builders) < 2:
            _log_probe_once(
                "few_builders",
                "HCU KDA btr28 probe: first decode call saw %d KDA builder(s) "
                "(need >=2); all builder classes=%s",
                len(builders),
                _builder_class_names(attn_groups, ubatch_idx),
            )
            return original(*args, **kwargs)
        state: dict[str, Any] = {
            "shared": {},
            "built": 0,
            "reused": 0,
            "distinct": 0,
            "unproven": 0,
        }
        installed: list[tuple[Any, Any]] = []
        try:
            for builder in builders:
                installed.append(_shim_builder(builder, state))
            return original(*args, **kwargs)
        finally:
            for builder, previous in installed:
                _restore_builder(builder, previous)
            state["shared"] = len(state["shared"])
            _STATE.last_state = dict(state)
            if not getattr(_STATE, "logged_once", False):
                _STATE.logged_once = True
                _logger.info(
                    "HCU KDA btr28: builders=%d built=%d reused=%d "
                    "distinct=%d",
                    len(builders),
                    state["built"],
                    state["reused"],
                    state["distinct"],
                )

    setattr(btr28_build_attn_metadata, _WRAPPER, True)
    utils.build_attn_metadata = btr28_build_attn_metadata
    setattr(utils, _MARKER, True)
    _log_probe_once(
        "armed",
        "HCU KDA btr28 probe: armed on %s (need >=2 %s builders in one "
        "decode call)",
        TARGETS[0],
        BUILDER_NAME,
    )
    return True


def btr28_stats() -> dict[str, int]:
    """Counters of the last engaged call (empty dict when never engaged)."""

    return dict(getattr(_STATE, "last_state", {}))


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


if __name__ == "__main__":  # pragma: no cover - worker-process probe
    print(probe_structure(last_probe()))


__all__ = [
    "PATCH_ID",
    "TARGETS",
    "TARGET_MODULE",
    "apply_to_module",
    "btr28_stats",
    "last_probe",
    "probe_structure",
    "reset_probe_state",
]
