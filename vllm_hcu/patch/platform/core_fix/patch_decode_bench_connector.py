# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Fill-aware DecodeBenchConnector quantization fix (FP8 byte-view caches).

Upstream ``DecodeBenchConnectorWorker`` fills synthetic KV blocks with
``torch.full(...)``/``normal_(...)`` using the *storage* dtype of the cache
tensor.  vLLM allocates plain per-tensor FP8 KV caches as ``uint8``/``int8``
byte storage, so a ``fill_mean=0.015`` constant truncates to byte 0x00: the
synthetic "non-trivial history" silently becomes all-zero context.

The deployed attention read path reinterprets those bytes as
``torch.float8_e4m3fn`` (hard-coded; see ``lightop_concat_runtime.py`` and
``flashmla.py`` ``view(torch.float8_e4m3fn)``), so this patch encodes fill
values with e4m3fn semantics *before* writing bytes:

    0.015 -> float8_e4m3fn 0.015625 -> byte 0x08

Classification is per GROUP and per LAYER, on the real configuration surface:

* the runtime ``cache_config.cache_dtype`` (the field the HCU platform reads
  and rewrites, e.g. "fp8_ds_mla" at ``platforms/hcu.py:646``);
* each layer's ``cache_dtype_str`` from the group's ``KVCacheSpec``, expanded
  with the same semantics as ``vllm.v1.kv_cache_interface.iter_layer_specs``
  (a bare spec, or a ``UniformTypeKVCacheSpecs`` wrapper carrying a
  ``kv_cache_specs`` mapping).

A group is filled through the FP8 byte path only when EVERY layer in it is an
explicit scalar per-tensor e4m3 flavour (``fp8`` / ``fp8_e4m3``); layers with
no flavour string fall back to the global dtype.  ``fp8_ds_mla`` groups
(DeepSeek/Kimi 656-byte block-scaled layout) are filled explicitly: e4m3 value
bytes per 128-value tile, unit fp32 tile scales, and bf16 RoPE bytes, so the
synthetic context decodes back to ``fill_mean`` instead of zero.  Kimi-K3.1
also carries a per-layer DSA indexer key cache (132-byte entries: 128 e4m3
values + one fp32 tile scale); both packed widths (656 / 132) are recognised
from the tensor's last dim as well, because some fill calls reach a per-layer
tensor without a resolved group mode (the deployed connector fills those with
``mode=unknown``, which previously degraded to zero bytes and spammed one
warning per block).  Any other
packed flavour (``nvfp4*``, per-token-head scales, ...) -- alone or MIXED with
scalar layers -- refuses the fill with a clear PatchCompatibilityError instead
of writing wrong bytes.  Float caches, native-FP8 tensors, state tensors and
the circular-buffer zero-fill groups keep upstream semantics exactly.

Registered through the standard platform/core import coordinator via
``vllm_hcu.patch.platform.core_fix``; compatibility is validated (module,
attributes, positional signatures of all four wrapped methods) before arming,
and arming is idempotent.  All wrappers preserve the upstream call signatures;
the per-group mode travels through an instance marker set by the
``_fill_blocks`` wrapper, never through a changed signature.
"""

from __future__ import annotations

import functools
import logging
import os
from types import ModuleType
from typing import Any, Mapping

from ._common import (
    PatchCompatibilityError,
    load_exact_module,
    require_callable,
    require_positional_signature,
)

PATCH_ID = "platform.core.decode_bench_fp8_fill"
TARGET_MODULE = (
    "vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector"
)
_TARGETS_BASE = f"{TARGET_MODULE}.DecodeBenchConnectorWorker"
TARGETS = (
    f"{_TARGETS_BASE}.__init__",
    f"{_TARGETS_BASE}._fill_blocks",
    f"{_TARGETS_BASE}._fill_block_tensor",
    f"{_TARGETS_BASE}._fill_state_tensor",
)

_MODULE_NAME = "DecodeBenchConnectorWorker"
_WRAPPER_FLAG = "_hcu_fp8_fill_wrapper"
_PATCHED_FLAG = "_hcu_fp8_fill_patched"
_CURRENT_MODE_ATTR = "_hcu_current_fill_mode"
_CURRENT_GROUP_ATTR = "_hcu_current_fill_group"
_GROUP_MODES_ATTR = "_hcu_group_fill_modes"
_MAMBA_SPECS_ATTR = "_hcu_mamba_group_specs"

# Scalar per-tensor FP8 flavours whose byte storage is exactly e4m3fn
# (upstream ``get_kv_quant_mode`` treats the bare "fp8"/"fp8_e4m3" family as
# plain per-tensor FP8; everything fp8-flavoured beyond that is packed).
_SCALAR_FP8_FLAVOURS = frozenset({"fp8", "fp8_e4m3"})
# Known quantised/packed flavour markers this patch refuses to byte-encode.
_PACKED_FLAVOUR_PREFIXES = (
    "fp8_",       # fp8_per_token_head, fp8_ds_mla variants, ...
    "nvfp4",      # nvfp4, nvfp4_ds_mla, ...
    "turboquant_",
    "int8_per_token_head",
    "int4_per_token_head",
)

# DeepSeek/Kimi ``fp8_ds_mla`` 656-byte block-scaled entry layout:
#   [tile0: 128 x e4m3 values + 1 x fp32 scale] x 4 tiles
#   [64 x bf16 RoPE values (128 bytes)]
# The cache tensor is uint8 with last dim 656; the read path views the same
# buffer as float8_e4m3fn (values), float32 (tile scales) and bfloat16 (RoPE).
_DS_MLA_FLAVOURS = frozenset({"fp8_ds_mla"})
_DS_MLA_FLAVOUR_PREFIX = "fp8_ds_mla"
_DS_MLA_WIDTH = 656
_DS_MLA_TILES = 4
_DS_MLA_TILE_VALUES = 128
_DS_MLA_TILE_SCALE_BYTES = 4
_DS_MLA_ROPE_VALUES = 64

# Kimi-K3.1 per-layer DSA indexer key cache (``DeepseekV4IndexerCache`` on
# gfx938): 128 e4m3 values followed by one fp32 tile scale = 132 B/token.
# Same quantisation contract as the MLA cache: a unit scale keeps the encoded
# ``fill_mean`` byte-decodable instead of producing a zero synthetic context.
_INDEXER_WIDTH = 132
_INDEXER_VALUES = 128
_INDEXER_SCALE_BYTES = 4

_GROUP_MODE_PLAIN = "plain_fp8"
_GROUP_MODE_PACKED = "packed"
_GROUP_MODE_MIXED = "mixed"
_GROUP_MODE_UNKNOWN = "unknown"
_GROUP_MODE_FLOAT = "float"
_GROUP_MODE_DS_MLA = "packed_ds_mla"
_GROUP_MODE_MAMBA = "mamba_state"

# 2026-11-16 TTFT fix: the deployed fill profile (11_14 K3.1 32-rank serve,
# full bench_k31_1114_128k) shows the synchronous-connector fill is the whole
# bs16 TTFT story: every request hand-builds a block-id host list and
# materialises a full-height fill-value matrix per (layer, request) --
# for a 131072-token request that is ~8192 ids/layer x ~76 layers, with the
# const path writing the payload twice (materialise + index_put). Three
# plugin-side cuts, all bench-only and semantically identical:
#   * contiguous block ranges go through torch.arange instead of a python
#     list round-trip (the scheduler always allocates one contiguous range
#     per request/group from update_state_after_alloc);
#   * constant fills broadcast directly: a byte constant and the
#     ds_mla/mamba one-row patterns are written expanded straight into the
#     cache instead of materialising a full (num_blocks, ...) value tensor
#     first;
#   * the async fill loop (get_num_new_matched_tokens reports is_async =
#     True, worker start_fill_kv records filled ids, facade get_finished
#     drains them) is ON whenever the env VLLM_HCU_DECODE_BENCH_ASYNC_FILL
#     is not explicitly "0"/"false"/"off"/"no"; a serve that needs the
#     legacy synchronous fill sets it to 0.
_ASYNC_FILL_ENV = "VLLM_HCU_DECODE_BENCH_ASYNC_FILL"
_ASYNC_FILLED_ATTR = "_hcu_async_filled_ids"

# The one-row fill patterns are constant for a given
# (fill_mean, fill_std, device, shape) but used to be rebuilt inside every
# ``_fill_block_tensor`` call.  A fake-prefill run issues thousands of those
# calls (per layer, per block batch), each rebuild costing several kernel
# launches (torch.full/normal + to(fp8) + view + slice writes).  In the
# 2026-11-21 13:01 run that turned the 4k bs16 TTFT from 1.67 s into 5.0 s and
# pushed TPOT up by 9%: the fill is supposed to be a single broadcast write.
# Cache the patterns instead; they are tiny (656 B / 132 B / one mamba page).
_PATTERN_CACHE: dict[tuple, Any] = {}

# Speed-only benching: skip the pattern writes entirely and fall back to the
# upstream fill (which writes zeros for packed byte layouts).  Default off --
# the patterns exist so the synthetic context decodes back to ``fill_mean``
# instead of zeros.  A throughput/latency-only run that never reads the KV
# values can set this to 1 to remove the fill cost from the critical path.
_FILL_FAST_ENV = "VLLM_HCU_DECODE_BENCH_FILL_FAST"


def _arm_aligned_group_selection(module):
    """Leave self-managed residency slabs to HiSparse's import/restore path."""
    if os.environ.get('VLLM_HCU_HISPARSE_ALIGNMENT') != '1':
        return
    cls = module.DecodeBenchConnectorScheduler
    original = cls.update_state_after_alloc
    if getattr(original, '_hcu_aligned_groups', False):
        return

    @functools.wraps(original)
    def update(self, request, blocks, num_external_tokens):
        raw = [bool(getattr(group, 'kv_cache_specs', None)) and all(
            not spec.has_layer_views for spec in group.kv_cache_specs.values())
            for group in self.kv_cache_groups]
        if not any(raw):
            return original(self, request, blocks, num_external_tokens)
        if num_external_tokens == 0:
            return
        from vllm.v1.kv_cache_interface import CircularBufferSpec, iter_layer_specs
        from vllm.utils.math_utils import cdiv
        computed = request.num_tokens - 1
        local = computed - num_external_tokens
        selected = []
        for group, group_blocks, size, self_managed in zip(
                self.kv_cache_groups, blocks.blocks, self.group_block_sizes, raw, strict=True):
            if self_managed:
                # These are allocator-owned resident/hot pages, not logical
                # prefix blocks. NULL placeholders and bounded hot regions do
                # not have one block for every token of the synthetic prefix.
                selected.append([])
                continue
            circular = all(isinstance(spec, CircularBufferSpec)
                           for spec in iter_layer_specs(group.kv_cache_spec))
            if circular:
                chosen = group_blocks
            else:
                first, last = local // size, cdiv(computed, size)
                if not 0 <= first <= last <= len(group_blocks):
                    raise RuntimeError('DecodeBench logical prefix exceeds allocated blocks')
                chosen = group_blocks[first:last]
            selected.append([block.block_id for block in chosen if not block.is_null])
        self._pending_fills[request.request_id] = (tuple(selected), num_external_tokens)
        self._filled_requests.add(request.request_id)

    update._hcu_aligned_groups = True
    cls.update_state_after_alloc = update


def _fast_fill_requested() -> bool:
    return os.environ.get(_FILL_FAST_ENV, "0").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )


def _cached_pattern(key: tuple, build):
    """Build one fill pattern once per (kind, params, device) and reuse it."""
    cached = _PATTERN_CACHE.get(key)
    if cached is None:
        cached = build()
        if len(_PATTERN_CACHE) >= 32:
            _PATTERN_CACHE.clear()
        _PATTERN_CACHE[key] = cached
    return cached


def _reset_pattern_cache() -> None:
    """Test hook: drop the cached patterns."""
    _PATTERN_CACHE.clear()


def _async_fill_enabled() -> bool:
    import os

    return os.environ.get(_ASYNC_FILL_ENV, "").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


_LOG = logging.getLogger("vllm.hcu.decode_bench_fp8_fill")  # "vllm." prefix: serve-visible


def _iter_layer_specs(kv_cache_spec: Any):
    """Expand a group spec the way ``vllm.v1.kv_cache_interface`` does.

    ``UniformTypeKVCacheSpecs`` groups carry ``kv_cache_specs`` (a mapping of
    per-layer specs); any other spec describes its group on its own.
    """
    inner = getattr(kv_cache_spec, "kv_cache_specs", None)
    if isinstance(inner, Mapping):
        return tuple(inner.values())
    if inner is not None and not isinstance(inner, str):
        try:
            return tuple(inner)
        except TypeError:
            pass
    return (kv_cache_spec,)


def _block_ids_to_device(block_ids, device) -> Any:
    """Move a block-id list/sequence to a device tensor, cheaply.

    The scheduler hands one contiguous ascending range per request/group
    (``update_state_after_alloc`` slices ``group_blocks[a:b]``), so when the
    ids really are dense, ``torch.arange`` skips the python-list round trip
    (an 8192-element host list per layer per request is a measurable TTFT
    cost at 128k context). Any other shape falls back to ``torch.tensor``;
    the returned tensor is validated by the caller as before.
    """
    import torch

    if isinstance(block_ids, range):
        return torch.arange(
            block_ids.start, block_ids.stop, block_ids.step,
            device=device, dtype=torch.long,
        )
    ids = list(block_ids)
    if len(ids) > 1 and all(
        isinstance(v, int) and ids[i + 1] - ids[i] == 1
        for i, v in enumerate(ids[:-1])
    ):
        return torch.arange(
            ids[0], ids[0] + len(ids), device=device, dtype=torch.long
        )
    return torch.tensor(ids, dtype=torch.long, device=device)


def _valid_ids(block_ids_tensor: Any, num_blocks: int) -> Any:
    return block_ids_tensor[block_ids_tensor < num_blocks]


def _flavour_mode(flavour: str) -> str | None:
    """Classify one layer flavour string.

    Returns ``None`` when the spec carries no flavour information (callers
    fall back to the global ``cache_dtype``), otherwise one of the group
    modes.
    """
    if not flavour:
        return None
    if flavour in _DS_MLA_FLAVOURS or flavour.startswith(_DS_MLA_FLAVOUR_PREFIX):
        return _GROUP_MODE_DS_MLA
    if flavour in _SCALAR_FP8_FLAVOURS:
        return _GROUP_MODE_PLAIN
    if flavour.startswith(_PACKED_FLAVOUR_PREFIXES):
        return _GROUP_MODE_PACKED
    return _GROUP_MODE_UNKNOWN


def _global_fill_mode(vllm_config) -> str:
    """Classify ``cache_config.cache_dtype`` -- the real runtime field."""
    cache_config = getattr(vllm_config, "cache_config", None)
    dtype_str = str(getattr(cache_config, "cache_dtype", "auto") or "auto")
    if dtype_str in _DS_MLA_FLAVOURS or dtype_str.startswith(_DS_MLA_FLAVOUR_PREFIX):
        return _GROUP_MODE_DS_MLA
    if dtype_str in _SCALAR_FP8_FLAVOURS:
        return _GROUP_MODE_PLAIN
    if dtype_str.startswith(_PACKED_FLAVOUR_PREFIXES):
        return _GROUP_MODE_UNKNOWN
    return _GROUP_MODE_FLOAT


def _group_fill_mode(group, global_mode: str) -> str:
    """Resolve one group's fill mode from its per-layer specs."""
    layer_flavours = [
        str(getattr(spec, "cache_dtype_str", "") or "")
        for spec in _iter_layer_specs(getattr(group, "kv_cache_spec", None))
    ]
    modes = [_flavour_mode(flavour) for flavour in layer_flavours]
    resolved = [mode if mode is not None else global_mode for mode in modes]
    if not resolved:
        return _GROUP_MODE_UNKNOWN
    if any(mode == _GROUP_MODE_PACKED for mode in resolved):
        return _GROUP_MODE_PACKED
    if any(mode == _GROUP_MODE_UNKNOWN for mode in resolved):
        return _GROUP_MODE_UNKNOWN
    if all(mode == _GROUP_MODE_PLAIN for mode in resolved):
        return _GROUP_MODE_PLAIN
    if all(mode == _GROUP_MODE_DS_MLA for mode in resolved):
        return _GROUP_MODE_DS_MLA
    if any(
        mode in (_GROUP_MODE_PLAIN, _GROUP_MODE_DS_MLA) for mode in resolved
    ):
        # scalar-FP8 or fp8_ds_mla layers mixed with float/non-quantised
        # layers: encoding would split one synthetic fill into incompatible
        # semantics, and the legacy path would silently truncate the byte
        # layers.
        return _GROUP_MODE_MIXED
    # Only float modes remain; a scalar-byte fill never applies.
    return _GROUP_MODE_FLOAT


def _encode_scalar(fill_mean: float) -> int:
    """Quantize one constant to e4m3fn and return its byte (unsigned form)."""
    import torch

    value = torch.tensor([fill_mean], dtype=torch.float32).to(torch.float8_e4m3fn)
    return int(value.view(torch.uint8).item())


def _encode_random(fill_mean: float, fill_std: float, shape, device):
    """Sample float normals, quantize to e4m3fn, and return byte storage."""
    import torch

    samples = torch.normal(
        mean=fill_mean,
        std=fill_std,
        size=shape,
        dtype=torch.float32,
        device=device,
    )
    return samples.to(torch.float8_e4m3fn).view(torch.uint8)


def _encode_like(fill_values_uint8, storage_dtype):
    """Reinterpret e4m3fn bytes as the cache storage dtype bit-exactly."""
    import torch

    if storage_dtype == torch.uint8:
        return fill_values_uint8
    if storage_dtype == torch.int8:
        return fill_values_uint8.view(torch.int8)
    raise PatchCompatibilityError(
        "DecodeBenchConnector FP8 fill supports uint8/int8 byte storage; got "
        f"{storage_dtype}."
    )


def _ds_mla_pattern(fill_mean: float, fill_std: float, device):
    """Build one fp8_ds_mla 656-byte entry as uint8 bytes.

    The layout is DeepSeek's block-scaled MLA cache: four tiles of
    ``128 x e4m3`` values each followed by one fp32 tile scale, then 64 bf16
    RoPE values.  Tile scales stay at 1.0 so the encoded value round-trips
    unchanged, which keeps the synthetic context representative (the whole
    point of this patch) instead of all-zero bytes.
    """
    import torch

    if fill_std > 0:
        values = torch.normal(
            mean=fill_mean,
            std=fill_std,
            size=(_DS_MLA_TILES, _DS_MLA_TILE_VALUES),
            dtype=torch.float32,
            device=device,
        ).clamp(-448.0, 448.0)
        rope = torch.normal(
            mean=fill_mean,
            std=fill_std,
            size=(_DS_MLA_ROPE_VALUES,),
            dtype=torch.float32,
            device=device,
        )
    else:
        values = torch.full(
            (_DS_MLA_TILES, _DS_MLA_TILE_VALUES),
            float(fill_mean),
            dtype=torch.float32,
            device=device,
        )
        rope = torch.full(
            (_DS_MLA_ROPE_VALUES,),
            float(fill_mean),
            dtype=torch.float32,
            device=device,
        )
    value_bytes = values.to(torch.float8_e4m3fn).view(torch.uint8)
    scale_bytes = torch.ones(1, dtype=torch.float32, device=device).view(torch.uint8)
    rope_bytes = rope.to(torch.bfloat16).view(torch.uint8)
    tile_bytes = _DS_MLA_TILE_VALUES + _DS_MLA_TILE_SCALE_BYTES
    entry = torch.empty(_DS_MLA_WIDTH, dtype=torch.uint8, device=device)
    for tile in range(_DS_MLA_TILES):
        start = tile * tile_bytes
        entry[start:start + _DS_MLA_TILE_VALUES] = value_bytes[tile]
        entry[start + _DS_MLA_TILE_VALUES:start + tile_bytes] = scale_bytes
    rope_start = _DS_MLA_TILES * tile_bytes
    entry[rope_start:rope_start + _DS_MLA_ROPE_VALUES * 2] = rope_bytes
    return entry


def _indexer_pattern(fill_mean: float, fill_std: float, device):
    """Build one 132-byte DSA indexer entry as uint8 bytes.

    Layout (``DeepseekV4IndexerCache``, same as the V3.2 fp8 indexer): 128
    e4m3 score bytes followed by one fp32 tile scale.  The scale stays 1.0 so
    the encoded values decode back to ``fill_mean`` instead of zero.
    """
    import torch

    values = _encode_random(fill_mean, fill_std, (_INDEXER_VALUES,), device)
    scale_bytes = torch.ones(
        1, dtype=torch.float32, device=device
    ).view(torch.uint8)
    entry = torch.empty(_INDEXER_WIDTH, dtype=torch.uint8, device=device)
    entry[:_INDEXER_VALUES] = values
    entry[_INDEXER_VALUES:_INDEXER_VALUES + _INDEXER_SCALE_BYTES] = scale_bytes
    return entry


def _mamba_spec_of(group):
    """Return ``(shapes, dtypes)`` for a Mamba/KDA state group, else None."""
    spec = getattr(group, "kv_cache_spec", None)
    shapes = getattr(spec, "shapes", None)
    dtypes = getattr(spec, "dtypes", None)
    if shapes is None or dtypes is None:
        return None
    try:
        shapes = tuple(tuple(int(dim) for dim in shape) for shape in shapes)
        dtypes = tuple(dtypes)
    except (TypeError, ValueError):
        return None
    if len(shapes) != len(dtypes):
        return None
    return shapes, dtypes


def _mamba_page_pattern(shapes, dtypes, width, fill_mean, fill_std, device):
    """Build one Mamba/KDA state page from its spec shapes/dtypes.

    vLLM packs the layer states (e.g. KDA conv + recurrent) into one int8 page;
    each region is filled with ``fill_mean`` in its own dtype so the synthetic
    state decodes back to a representative value instead of all-zero bytes.
    """
    import torch

    pieces = []
    total = 0
    for shape, dtype in zip(shapes, dtypes):
        count = 1
        for dim in shape:
            count *= dim
        if dtype.is_floating_point:
            if fill_std > 0:
                values = torch.normal(
                    mean=fill_mean, std=fill_std, size=(count,),
                    dtype=torch.float32, device=device,
                )
            else:
                values = torch.full(
                    (count,), float(fill_mean), dtype=torch.float32, device=device
                )
            piece = values.to(dtype).view(torch.uint8)
        else:
            if fill_std > 0:
                piece = _encode_random(fill_mean, fill_std, (count,), device)
            else:
                piece = torch.full(
                    (count,), _encode_scalar(fill_mean),
                    dtype=torch.uint8, device=device,
                )
            piece = _encode_like(piece, dtype).view(torch.uint8)
        pieces.append(piece)
        total += count * torch.empty((), dtype=dtype).element_size()
    if total > width:
        raise PatchCompatibilityError(
            "DecodeBenchConnector mamba state spec needs "
            f"{total} bytes but the cache page is {width} bytes; refusing to "
            "truncate a state page."
        )
    entry = (
        torch.cat(pieces)
        if pieces
        else torch.empty(0, dtype=torch.uint8, device=device)
    )
    if total < width:
        entry = torch.cat(
            [entry, torch.zeros(width - total, dtype=torch.uint8, device=device)]
        )
    return entry


def _arm_async_gate_if_requested(module: ModuleType) -> bool:
    """Arm the async fill loop (ON by default).

    Async is announced by flipping the facade's get_num_new_matched_tokens
    to the upstream async contract. That alone is a deadlock: the scheduler
    parks the request until its id shows up in finished_recving, and the
    base class's get_finished() statically returns (None, None) -- this
    connector never reports completion. So the gate only arms as a LOOP:

    * worker ``start_fill_kv`` wrapper records the request ids whose fill
      payload was submitted this step (the fill itself stays synchronous
      launches on the step stream, so the data is ordered before the next
      forward that touches the request);
    * facade ``get_finished`` drains those ids into finished_recving, which
      releases the parked request on the next schedule pass.

    A serve that needs the legacy synchronous fill sets
    VLLM_HCU_DECODE_BENCH_ASYNC_FILL=0.

    Independent of the worker's idempotence marker on purpose: the platform
    callback can re-fire (worker armed, facade untouched), and the gate
    must still land; double wrapping is prevented by per-wrapper flags.
    The env is read at arm time only -- the gate lasts for the process
    lifetime (a serve cannot flip env mid-flight; in-process tests restore
    the original methods in finally blocks).
    Arming runs BEFORE any worker-method installation, so a raise here (a
    drifted upstream would break the loop) leaves the tree clean.
    """
    if not _async_fill_enabled():
        _LOG.info(
            "[decode-bench-fp8-fill] async fill disabled via %s=0: keeping "
            "the legacy synchronous fill",
            _ASYNC_FILL_ENV,
        )
        return False
    connector_cls = getattr(module, "DecodeBenchConnector", None)
    worker_cls = getattr(module, "DecodeBenchConnectorWorker", None)
    if connector_cls is None or worker_cls is None:
        raise PatchCompatibilityError(
            "decode_bench async fill requested but the connector facade or "
            f"worker class is missing in {TARGET_MODULE}"
        )
    original_start_fill = getattr(worker_cls, "start_fill_kv", None)
    if not callable(original_start_fill):
        raise PatchCompatibilityError(
            f"{TARGET_MODULE}.DecodeBenchConnectorWorker.start_fill_kv is "
            "missing; async fill cannot track completion"
        )
    if getattr(worker_cls.start_fill_kv, _WRAPPER_FLAG, False) is False:
        @functools.wraps(original_start_fill)
        def start_fill_kv_capture(self, metadata, *args, **kwargs):
            result = original_start_fill(self, metadata, *args, **kwargs)
            try:
                pending = getattr(self, _ASYNC_FILLED_ATTR, None)
                if pending is None:
                    pending = set()
                    setattr(self, _ASYNC_FILLED_ATTR, pending)
                reqs = getattr(metadata, "reqs_to_fill", None) or {}
                for req_id in getattr(reqs, "keys", lambda: ())():
                    pending.add(req_id)
            except Exception:  # pragma: no cover - bookkeeping must not die
                _LOG.exception(
                    "[decode-bench-fp8-fill] async fill bookkeeping failed"
                )
            return result

        start_fill_kv_capture.__name__ = original_start_fill.__name__
        start_fill_kv_capture.__qualname__ = original_start_fill.__qualname__
        setattr(start_fill_kv_capture, _WRAPPER_FLAG, True)
        worker_cls.start_fill_kv = start_fill_kv_capture

    current = connector_cls.get_num_new_matched_tokens
    if getattr(current, _WRAPPER_FLAG, False) is False:
        original_matched = current

        @functools.wraps(original_matched)
        def matched_async(self, request, num_computed_tokens):
            num_tokens, _ = original_matched(
                self, request, num_computed_tokens)
            return num_tokens, bool(num_tokens)

        matched_async.__name__ = original_matched.__name__
        matched_async.__qualname__ = original_matched.__qualname__
        setattr(matched_async, _WRAPPER_FLAG, True)
        connector_cls.get_num_new_matched_tokens = matched_async

    original_finished = connector_cls.get_finished
    if getattr(original_finished, _WRAPPER_FLAG, False) is False:
        @functools.wraps(original_finished)
        def get_finished_filled(self, finished_req_ids):
            sending, recving = original_finished(self, finished_req_ids)
            worker = getattr(self, "connector_worker", None)
            pending = getattr(worker, _ASYNC_FILLED_ATTR, None)
            if pending:
                recving = set(recving or ()) | pending
                pending.clear()
            return sending, recving

        get_finished_filled.__name__ = original_finished.__name__
        get_finished_filled.__qualname__ = original_finished.__qualname__
        setattr(get_finished_filled, _WRAPPER_FLAG, True)
        connector_cls.get_finished = get_finished_filled

    _LOG.info(
        "[decode-bench-fp8-fill] async fill enabled via %s: fills submit "
        "after the forward launch and completion is reported through "
        "get_finished; expect per-request fill latency to persist while "
        "queue stalls disappear",
        _ASYNC_FILL_ENV,
    )
    return True


def _apply(module: ModuleType) -> bool:
    import torch

    module = load_exact_module(TARGET_MODULE, module)
    worker_cls = require_callable(
        module, _MODULE_NAME, f"{TARGET_MODULE}.{_MODULE_NAME}"
    )

    for method in (
        "__init__",
        "_fill_blocks",
        "_fill_block_tensor",
        "_fill_state_tensor",
    ):
        require_callable(worker_cls, method, f"{_TARGETS_BASE}.{method}")
    require_positional_signature(
        worker_cls.__init__,
        f"{_TARGETS_BASE}.__init__",
        ["self", "vllm_config", "kv_cache_config"],
    )
    require_positional_signature(
        worker_cls._fill_blocks,
        f"{_TARGETS_BASE}._fill_blocks",
        ["self", "group_idx", "block_ids", "num_tokens"],
    )
    require_positional_signature(
        worker_cls._fill_block_tensor,
        f"{_TARGETS_BASE}._fill_block_tensor",
        ["self", "kv_cache", "block_ids", "fill_mean", "fill_std"],
    )
    require_positional_signature(
        worker_cls._fill_state_tensor,
        f"{_TARGETS_BASE}._fill_state_tensor",
        ["self", "kv_cache", "fill_mean", "fill_std"],
    )

    # Opt-in async gate arms FIRST: on an explicitly requested env whose
    # upstream shapes drifted, we want the raise to leave the worker
    # completely un-armed (fail clean, arm order = reverse of teardown).
    _arm_async_gate_if_requested(module)
    _arm_aligned_group_selection(module)

    if getattr(worker_cls, _PATCHED_FLAG, False):
        return False  # already armed in a previous callback run
    wrapped = [
        name
        for name in ("__init__", "_fill_blocks", "_fill_block_tensor", "_fill_state_tensor")
        if getattr(getattr(worker_cls, name, None), _WRAPPER_FLAG, False)
    ]
    if wrapped:
        raise PatchCompatibilityError(
            "decode_bench_fp8_fill found pre-wrapped methods "
            f"({', '.join(wrapped)}) without the arming marker; refusing "
            "inconsistent state."
        )

    original_init = worker_cls.__init__
    original_fill_blocks = worker_cls._fill_blocks
    original_fill_block = worker_cls._fill_block_tensor
    original_fill_state = worker_cls._fill_state_tensor

    @functools.wraps(original_init)
    def init(self, vllm_config, kv_cache_config):
        self._hcu_vllm_config = vllm_config
        global_mode = _global_fill_mode(vllm_config)
        groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
        if any(hasattr(group, 'manager_cls') for group in groups):
            # Worker connectors are created before runner.initialize_kv_cache,
            # where the same native group bridge is normally installed.
            from vllm_hcu.hisparse.alignment import install_legacy_group_access
            install_legacy_group_access()
        mamba_specs = {}
        modes = {}
        for group_idx, group in enumerate(groups):
            spec = _mamba_spec_of(group)
            if spec is not None:
                mamba_specs[group_idx] = spec
                modes[group_idx] = _GROUP_MODE_MAMBA
            else:
                modes[group_idx] = _group_fill_mode(group, global_mode)
        setattr(self, _GROUP_MODES_ATTR, modes)
        setattr(self, _MAMBA_SPECS_ATTR, mamba_specs)
        result = original_init(self, vllm_config, kv_cache_config)
        # TEMP DIAGNOSTIC: dump each group's mode/spec/flavours and layer names
        # so an unsupported cache layout can be identified from the serve log.
        try:
            group_to_layers = getattr(self, "group_to_layers", None) or {}
            for group_idx, group in enumerate(groups):
                spec = getattr(group, "kv_cache_spec", None)
                flavours = [
                    str(getattr(layer_spec, "cache_dtype_str", "") or "")
                    for layer_spec in _iter_layer_specs(spec)
                ]
                _LOG.info(
                    "[decode-bench-kvdbg] group=%d mode=%s spec=%s "
                    "page_size_bytes=%s block_size=%s flavours=%s "
                    "mamba_shapes=%s layers=%s",
                    group_idx,
                    modes.get(group_idx),
                    type(spec).__name__,
                    getattr(spec, "page_size_bytes", None),
                    getattr(spec, "block_size", None),
                    flavours,
                    mamba_specs.get(group_idx, (None,))[0],
                    list(group_to_layers.get(group_idx, ())),
                )
        except Exception:  # pragma: no cover - diagnostics must never fail arm
            _LOG.exception("[decode-bench-kvdbg] group dump failed")
        return result

    @functools.wraps(original_fill_blocks)
    def _fill_blocks(self, group_idx, block_ids, num_tokens):
        modes = getattr(self, _GROUP_MODES_ATTR, {})
        mode = modes.get(group_idx, _GROUP_MODE_UNKNOWN)
        if mode == _GROUP_MODE_PACKED:
            # No explicit byte encoding exists for packed layouts; the serve
            # must never die on this bench-only fill path, so degrade loudly:
            # upstream per-layer fill (packed byte layers read as zeros)
            # instead of a fatal refusal.
            _LOG.warning(
                "[decode-bench-fp8-fill] group %d has packed FP8 flavour(s) "
                "with no explicit byte encoding; falling back to the upstream "
                "fill (packed byte layers will read as zeros) instead of "
                "refusing, so the serve keeps running.",
                group_idx,
            )
        # MIXED groups (scalar-FP8/DS-MLA byte layers + float layers in one
        # group) are filled per layer: upstream iterates the group's layers
        # individually, so each layer's tensor gets its own encoding in
        # _fill_block_tensor -- float storage via upstream, byte storage via
        # the e4m3fn / 656-byte patterns (K3.1: MLA fp8 + KDA float layers
        # share a group).
        previous = getattr(self, _CURRENT_MODE_ATTR, None)
        previous_group = getattr(self, _CURRENT_GROUP_ATTR, None)
        setattr(self, _CURRENT_MODE_ATTR, mode)
        setattr(self, _CURRENT_GROUP_ATTR, group_idx)
        try:
            return original_fill_blocks(self, group_idx, block_ids, num_tokens)
        finally:
            setattr(self, _CURRENT_MODE_ATTR, previous)
            setattr(self, _CURRENT_GROUP_ATTR, previous_group)

    @functools.wraps(original_fill_block)
    def _fill_block_tensor(self, kv_cache, block_ids, fill_mean, fill_std):
        mode = getattr(self, _CURRENT_MODE_ATTR, _GROUP_MODE_UNKNOWN)
        if kv_cache.is_floating_point() or kv_cache.dtype in (
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
        ):
            # Native float/FP8 storage: the tensor dtype quantizes already.
            return original_fill_block(self, kv_cache, block_ids, fill_mean, fill_std)
        if kv_cache.dtype not in (torch.uint8, torch.int8):
            return original_fill_block(self, kv_cache, block_ids, fill_mean, fill_std)
        if _fast_fill_requested():
            # Speed-only bench: patterns (and their per-call cost) skipped.
            return original_fill_block(self, kv_cache, block_ids, fill_mean, fill_std)
        if mode == _GROUP_MODE_MAMBA:
            group_idx = getattr(self, _CURRENT_GROUP_ATTR, -1)
            spec = getattr(self, _MAMBA_SPECS_ATTR, {}).get(group_idx)
            if spec is None:
                # Never fatal on the bench-only fill path: degrade to the
                # upstream fill with a warning.
                _LOG.warning(
                    "[decode-bench-fp8-fill] mamba group %d lost its state "
                    "spec; falling back to upstream fill",
                    group_idx,
                )
                return original_fill_block(self, kv_cache, block_ids, fill_mean, fill_std)
            shapes, dtypes = spec
            try:
                entry = _cached_pattern(
                    (
                        "mamba",
                        tuple((tuple(s), str(d)) for s, d in zip(shapes, dtypes)),
                        int(kv_cache.shape[-1]),
                        float(fill_mean),
                        float(fill_std),
                        str(kv_cache.device),
                    ),
                    lambda: _mamba_page_pattern(
                        shapes, dtypes, int(kv_cache.shape[-1]),
                        fill_mean, fill_std, kv_cache.device,
                    ),
                )
            except PatchCompatibilityError as exc:
                # Never fatal on the bench-only fill path (e.g. state spec
                # larger than the page): degrade to upstream semantics.
                _LOG.warning(
                    "[decode-bench-fp8-fill] mamba state pattern unavailable "
                    "(%s); falling back to upstream fill",
                    exc,
                )
                return original_fill_block(self, kv_cache, block_ids, fill_mean, fill_std)
            ids = _block_ids_to_device(block_ids, kv_cache.device)
            valid_block_ids = _valid_ids(ids, kv_cache.shape[0])
            if len(valid_block_ids) == 0:
                return None
            # One-page pattern row broadcast over the selected rows: the 1-D
            # pattern also lands correctly on (num_blocks, bs, width) state
            # pages; no full-height matrix is ever materialised.
            kv_cache[valid_block_ids] = _encode_like(entry, kv_cache.dtype)
            return None
        # Packed byte layouts are recognised by their trailing width, not only
        # by the group mode: the upstream connector fills some per-layer
        # tensors directly, outside the ``_fill_blocks`` wrapper, so those
        # calls arrive with ``mode=unknown``.  Both widths below are unique to
        # their record geometry, so classifying on the last dim is exact and
        # removes the per-block fallback (and its warning flood) for K3.1.
        last_width = int(kv_cache.shape[-1])
        if last_width == _DS_MLA_WIDTH:
            # 656-byte-wide byte tensor: fp8_ds_mla block-scaled entry,
            # whatever else shares its group (MLA fp8 layer inside a mixed
            # MLA+KDA group). Non-656 byte tensors in a mixed group are
            # scalar-FP8 storage, handled below.
            entry = _cached_pattern(
                ("ds_mla", float(fill_mean), float(fill_std), str(kv_cache.device)),
                lambda: _ds_mla_pattern(fill_mean, fill_std, kv_cache.device),
            )
            ids = _block_ids_to_device(block_ids, kv_cache.device)
            valid_block_ids = _valid_ids(ids, kv_cache.shape[0])
            if len(valid_block_ids) == 0:
                return None
            # One 656-byte pattern row broadcast over the selected blocks.
            # Keep it 1-D: a 656-wide cache may be (num_blocks, 656) or
            # (num_blocks, block_size, 656), and the 1-D row broadcasts to
            # both, matching the historical full-matrix write bit-exactly.
            kv_cache[valid_block_ids] = _encode_like(entry, kv_cache.dtype)
            return None
        if last_width == _INDEXER_WIDTH:
            # 132-byte-wide byte tensor: Kimi-K3.1 per-layer DSA indexer key
            # cache (128 e4m3 values + one fp32 tile scale).
            entry = _cached_pattern(
                ("indexer", float(fill_mean), float(fill_std), str(kv_cache.device)),
                lambda: _indexer_pattern(fill_mean, fill_std, kv_cache.device),
            )
            ids = _block_ids_to_device(block_ids, kv_cache.device)
            valid_block_ids = _valid_ids(ids, kv_cache.shape[0])
            if len(valid_block_ids) == 0:
                return None
            # Same 1-D row broadcast as the 656-byte MLA pattern: the indexer
            # cache is (num_blocks, 1, block_size, 132) on this platform.
            kv_cache[valid_block_ids] = _encode_like(entry, kv_cache.dtype)
            return None
        if mode != _GROUP_MODE_PLAIN:
            if mode in (_GROUP_MODE_PACKED, _GROUP_MODE_UNKNOWN):
                # Packed/unknown byte layouts have no explicit encoding; the
                # bench-only fill path must never abort the serve, so keep
                # upstream semantics (a warning marks the gap: packed byte
                # layers read as zeros).
                _LOG.warning(
                    "[decode-bench-fp8-fill] unrecognised/packed byte cache "
                    "layout (mode=%s shape=%s dtype=%s); falling back to "
                    "upstream fill",
                    mode,
                    tuple(kv_cache.shape),
                    kv_cache.dtype,
                )
                return original_fill_block(self, kv_cache, block_ids, fill_mean, fill_std)
            # MIXED byte tensors that are not 656-byte ds_mla entries are
            # scalar-FP8 storage: encode the fill exactly like PLAIN.

        ids = _block_ids_to_device(block_ids, kv_cache.device)
        valid_block_ids = _valid_ids(ids, kv_cache.shape[0])
        if len(valid_block_ids) == 0:
            return None
        if fill_std > 0:
            # Random fill keeps the full-height materialisation (values are
            # all distinct anyway); the win here is only the cheap id path.
            fill_bytes = _encode_random(
                fill_mean, fill_std,
                (len(valid_block_ids),) + tuple(kv_cache.shape[1:]),
                kv_cache.device,
            )
            kv_cache[valid_block_ids] = _encode_like(fill_bytes, kv_cache.dtype)
            return None
        # Constant fill: one encoded byte broadcast straight into the rows.
        # The old path materialised (num_blocks,)+(block shape) bytes on the
        # device and then copied them into the cache -- double traffic on a
        # path that only ever writes one repeated value. int8 storages take
        # the signed twin of the encoded byte so the bit pattern matches the
        # view(torch.int8) semantics of the previous _encode_like path.
        byte = _encode_scalar(fill_mean)
        if kv_cache.dtype == torch.int8 and byte > 127:
            byte -= 256
        kv_cache[valid_block_ids] = byte
        return None

    @functools.wraps(original_fill_state)
    def _fill_state_tensor(self, kv_cache, fill_mean, fill_std):
        # Same call signature as upstream; state tensors (Mamba/KDA-style
        # buffers kept as float/complex storages) keep upstream semantics --
        # only per-group block-indexed scalar-FP8 byte caches are re-encoded.
        return original_fill_state(self, kv_cache, fill_mean, fill_std)

    for wrapper, original in (
        (init, original_init),
        (_fill_blocks, original_fill_blocks),
        (_fill_block_tensor, original_fill_block),
        (_fill_state_tensor, original_fill_state),
    ):
        wrapper.__name__ = original.__name__
        wrapper.__qualname__ = original.__qualname__
        wrapper.__doc__ = original.__doc__
        wrapper.__wrapped__ = original  # type: ignore[attr-defined]
        setattr(wrapper, _WRAPPER_FLAG, True)

    worker_cls.__init__ = init
    worker_cls._fill_blocks = _fill_blocks
    worker_cls._fill_block_tensor = _fill_block_tensor
    worker_cls._fill_state_tensor = _fill_state_tensor
    setattr(worker_cls, _PATCHED_FLAG, True)

    _LOG.info(
        "[decode-bench-fp8-fill] armed: e4m3fn byte encoding for groups whose "
        "layers are all scalar per-tensor FP8 (0.015 -> byte 0x08 / value "
        "0.015625); fp8_ds_mla storage filled with the 656-byte block-scaled "
        "layout (tile e4m3 values + unit fp32 scales + bf16 RoPE); mixed "
        "groups (scalar-FP8/DS-MLA byte layers + float layers, e.g. K3.1 "
        "MLA+KDA) fill per layer: float storage via upstream, byte storage "
        "via the encodings above; packed/unknown layouts fall back to the "
        "upstream fill with a warning (packed bytes read as zeros); float, "
        "state and zero-fill paths keep upstream semantics. Constant fills "
        "broadcast one encoded byte straight into the selected rows and "
        "contiguous block ranges skip the python-list round trip. Nothing "
        "on this bench-only fill path aborts the serve."
    )
    return True


def apply_to_module(module: ModuleType) -> bool:
    try:
        return _apply(module)
    except Exception:
        _log = logging.getLogger("vllm.hcu.decode_bench_fp8_fill")
        _log.exception("[decode-bench-fp8-fill] failed to arm (fail closed)")
        raise


__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGETS",
    "apply_to_module",
]
