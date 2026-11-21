# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the DecodeBenchConnector FP8 fill patch.

Exercises the REAL interface shapes and the REAL call chains:

* ``KVCacheGroupSpec``-style groups whose ``kv_cache_spec`` is a single spec,
  and ``UniformTypeKVCacheSpecs``-style wrappers carrying a
  ``kv_cache_specs`` mapping (expanded like
  ``vllm.v1.kv_cache_interface.iter_layer_specs``);
* per-layer ``cache_dtype_str`` classification (scalar whitelist vs packed
  flavours vs flavour-less fallback to the global ``cache_dtype`` field);
* entry through ``_fill_blocks`` only (never helpers directly), covering both
  the block-indexed tensor branch and the list/tuple state branch, plus the
  circular-buffer zero-fill group;
* scalar-FP8 byte caches get e4m3fn bytes (0.015 -> 0x08 / 0.015625), int8
  negatives stay bit-exact; mixed groups (scalar-FP8/DS-MLA byte + float
  layers) fill per layer; packed/unknown layouts degrade to the upstream
  fill with a warning -- nothing on the fill path aborts the serve;
* signature preservation, idempotent arming, non-contiguous views.
"""

from __future__ import annotations

import importlib
import inspect
import types

import pytest
import torch

from vllm_hcu.patch.platform.core_fix._common import PatchCompatibilityError

FN = torch.float8_e4m3fn
MODULE_REF = "vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector"


def _load_patched_connector():
    connector = importlib.import_module(MODULE_REF)
    patch = importlib.import_module(
        "vllm_hcu.patch.platform.core_fix.patch_decode_bench_connector"
    )
    patch.apply_to_module(connector)
    return connector, patch


# --- interface fakes mirroring the real vllm.v1.kv_cache_interface shapes ---


class _LayerSpec:
    """A per-layer spec; flavourless when cache_dtype_str is empty (real
    FullAttentionSpec base classes carry ``cache_dtype_str=None``)."""

    def __init__(self, cache_dtype_str=None):
        self.cache_dtype_str = cache_dtype_str


class _UniformSpec:
    """``UniformTypeKVCacheSpecs``-style wrapper: one spec per layer."""

    def __init__(self, per_layer):
        self.kv_cache_specs = {
            name: spec for name, spec in per_layer.items()
        }


def _vcache_config(vllm_config, groups):
    return types.SimpleNamespace(kv_cache_groups=groups)


def _make_worker(connector, cache_dtype, groups, layer_caches,
                 zero_fill_group_ids=frozenset(), fill_mean=0.015,
                 fill_std=0.0):
    """Build a worker through the REAL constructor + register_kv_caches."""
    kv_transfer_config = types.SimpleNamespace(
        get_from_extra_config=lambda k, d: {
            "fill_mean": fill_mean, "fill_std": fill_std}.get(k, d)
    )
    vllm_config = types.SimpleNamespace(
        kv_transfer_config=kv_transfer_config,
        cache_config=types.SimpleNamespace(cache_dtype=cache_dtype),
    )
    kv_cache_config = _vcache_config(vllm_config, groups)
    w = connector.DecodeBenchConnectorWorker(vllm_config, kv_cache_config)
    # mirror the deployed zero-fill derivation for circular-buffer groups
    w._zero_fill_group_ids = set(zero_fill_group_ids)
    w.register_kv_caches(layer_caches)
    return w


def _groups_from(specs_by_group, layer_names_by_group):
    groups = []
    for specs, layer_names in zip(specs_by_group, layer_names_by_group):
        if len(specs) == 1:
            group_spec = specs[0]
        else:
            group_spec = _UniformSpec(
                {name: spec for name, spec in zip(layer_names, specs)}
            )
        group_spec = _AttachNames(group_spec, layer_names)
        groups.append(types.SimpleNamespace(
            layer_names=layer_names, kv_cache_spec=group_spec))
    return groups


class _AttachNames:
    def __init__(self, inner, layer_names):
        self._inner = inner
        self.layer_names = layer_names

    def __getattr__(self, item):
        return getattr(self._inner, item)


# --------------------------------------------------------------- signature ---


def test_arm_is_idempotent_and_signatures_preserved():
    connector, patch = _load_patched_connector()
    assert patch.apply_to_module(connector) is False  # second arm is a no-op
    worker_cls = connector.DecodeBenchConnectorWorker
    assert getattr(worker_cls, patch._PATCHED_FLAG, False)
    for name, params in (
        ("__init__", ["self", "vllm_config", "kv_cache_config"]),
        ("_fill_blocks", ["self", "group_idx", "block_ids", "num_tokens"]),
        ("_fill_block_tensor",
         ["self", "kv_cache", "block_ids", "fill_mean", "fill_std"]),
        ("_fill_state_tensor", ["self", "kv_cache", "fill_mean", "fill_std"]),
    ):
        real = inspect.signature(getattr(worker_cls, name).__wrapped__)
        assert list(real.parameters) == params, name


# ------------------------------------------------------ uniform scalar fp8 ---
#

def test_uniform_scalar_fp8_group_encodes_bytes_real_chain():
    connector, _ = _load_patched_connector()
    layers = ["model.layers.0.kv"]
    groups = _groups_from([[_LayerSpec("fp8_e4m3")]], [layers])
    cache = torch.zeros((10, 2, 16), dtype=torch.uint8)
    w = _make_worker(connector, "fp8_e4m3", groups, {layers[0]: cache})
    w._fill_blocks(0, [2, 5], 32)
    assert cache.view(FN)[2, 0, 0].item() == 0.015625
    assert cache.view(FN)[5, 1, 3].item() == 0.015625
    assert cache[0].sum().item() == 0 and cache[7].sum().item() == 0


def test_flavourless_layers_fall_back_to_global_dtype():
    connector, _ = _load_patched_connector()
    layers = ["model.layers.1.kv"]
    groups = _groups_from([[_LayerSpec()]], [layers])
    cache = torch.zeros((4, 4), dtype=torch.uint8)
    w = _make_worker(connector, "fp8", groups, {layers[0]: cache})
    w._fill_blocks(0, [1], 4)
    assert cache.view(FN)[1].float()[0].item() == 0.015625


def test_int8_negative_mean_is_bit_exact_real_chain():
    connector, _ = _load_patched_connector()
    layers = ["l0"]
    groups = _groups_from([[_LayerSpec("fp8_e4m3")]], [layers])
    c8 = torch.zeros((4, 8), dtype=torch.int8)
    # REAL chain semantics: fill_mean comes from the worker's extra config,
    # not from the _fill_blocks call, so configure the negative mean there.
    w = _make_worker(
        connector, "fp8_e4m3", groups, {"l0": c8},
        fill_mean=-0.02,
    )
    w._fill_blocks(0, [1], 8)
    ref_unsigned = int(
        torch.tensor([-0.02], dtype=torch.float32).to(FN).view(torch.uint8)[0]
    )
    ref_signed = torch.tensor([ref_unsigned], dtype=torch.uint8).view(torch.int8)[0].item()
    assert set(c8[1].tolist()) == {ref_signed}
    assert c8[0].sum().item() == 0


def test_random_fill_deterministic_reference_real_chain():
    """Real random branch (fill_std>0 via extra_config), CPU-seeded, compared
    byte-exactly against a float32->e4m3fn reference, unselected block kept."""
    connector, _ = _load_patched_connector()
    layers = ["l0"]
    groups = _groups_from([[_LayerSpec("fp8_e4m3")]], [layers])
    cr = torch.zeros((4, 64), dtype=torch.uint8)
    w = _make_worker(connector, "fp8_e4m3", groups, {"l0": cr},
                     fill_mean=0.015, fill_std=0.02)
    torch.manual_seed(1234)
    w._fill_blocks(0, [0, 1, 2], 192)
    torch.manual_seed(1234)
    reference = torch.normal(
        mean=0.015, std=0.02, size=(3, 64), dtype=torch.float32,
        device=cr.device,
    ).to(FN).view(torch.uint8)
    assert torch.equal(cr[0:3], reference)
    assert cr[3].sum().item() == 0  # unselected block untouched
    vals = cr[0:3].view(FN).float()
    assert torch.isfinite(vals).all()


# ------------------------------------------------------------ packed guard ---


def test_ds_mla_narrow_byte_tensor_gets_plain_encoding():
    """A ds_mla-flavoured group reaching a non-656-byte-wide byte tensor has
    no block-scaled layout to encode; it degrades to the scalar-FP8 e4m3fn
    encoding instead of aborting the serve."""
    connector, _ = _load_patched_connector()
    layers = ["l0"]
    groups = _groups_from([[_LayerSpec("fp8_ds_mla")]], [layers])
    cache = torch.zeros((2, 8), dtype=torch.uint8)
    w = _make_worker(connector, "fp8_ds_mla", groups, {"l0": cache})
    w._fill_blocks(0, [0], 8)  # no exception
    assert cache.view(FN)[0].float()[0].item() == 0.015625
    assert cache[1].sum().item() == 0  # unselected block untouched


def test_ds_mla_global_flavourless_narrow_byte_no_fatal():
    connector, _ = _load_patched_connector()
    layers = ["l0"]
    groups = _groups_from([[_LayerSpec()]], [layers])
    cache = torch.zeros((2, 8), dtype=torch.uint8)
    w = _make_worker(connector, "fp8_ds_mla", groups, {"l0": cache})
    w._fill_blocks(0, [0], 8)  # no exception
    assert cache.view(FN)[0].float()[0].item() == 0.015625


def test_packed_group_degrades_to_upstream_without_fatal():
    """Packed flavours (nvfp4 / per-token-head scales) have no byte encoding;
    the serve must survive: upstream fill (packed bytes read as zeros) plus
    a warning -- never a fatal refusal on this bench-only path."""
    connector, _ = _load_patched_connector()
    layers = ["l0"]
    groups = _groups_from([[_LayerSpec("nvfp4")]], [layers])
    cache = torch.zeros((2, 8), dtype=torch.uint8)
    w = _make_worker(connector, "auto", groups, {"l0": cache})
    w._fill_blocks(0, [0], 8)  # no exception
    # upstream uint8 fill of 0.015 truncates to zero bytes (documented gap)
    assert cache.max().item() == 0


def test_uniform_group_packed_layer_in_scalargroup_fills_per_layer():
    """[fp8_e4m3, fp8_ds_mla, fp8_e4m3] resolves to MIXED; per-layer fill:
    byte tensors (non-656) get e4m3fn bytes, native-FP8 storage upstream."""
    connector, _ = _load_patched_connector()
    layers = ["l0", "l1", "l2"]
    groups = _groups_from(
        [[_LayerSpec("fp8_e4m3"), _LayerSpec("fp8_ds_mla"), _LayerSpec("fp8_e4m3")]],
        [layers])
    c0 = torch.zeros((2, 4), dtype=torch.uint8)
    c1 = torch.zeros((2, 4), dtype=torch.uint8)
    native = torch.zeros((2, 4), dtype=FN)
    w = _make_worker(connector, "fp8_e4m3", groups,
                     {"l0": c0, "l1": c1, "l2": native})
    w._fill_blocks(0, [0], 4)
    assert c0.view(FN)[0].float()[0].item() == 0.015625
    assert c1.view(FN)[0].float()[1].item() == 0.015625
    assert native[0].float()[0].item() == 0.015625


def _snapshot(caches):
    """Byte-exact clones of every cache (tensors and list/tuple states)."""
    clones = {}
    for name, value in caches.items():
        if isinstance(value, (list, tuple)):
            clones[name] = [t.clone() for t in value]
        else:
            clones[name] = value.clone()
    return clones


def _assert_unchanged(caches, clones):
    for name, value in caches.items():
        if isinstance(value, (list, tuple)):
            for tensor, clone in zip(value, clones[name]):
                assert torch.equal(tensor, clone), name
        else:
            assert torch.equal(value, clones[name]), name


NON_BYTE_FIRST_CASES = [
    # (label, layer flavours in group order; a CASE with cache_kind list in
    #  the same order: byte | native | float | state)
    ("native-first-mixed",
     [None, "fp8_ds_mla"],
     ["native", "byte"]),
    ("float-first-mixed",
     [None, "fp8_e4m3"],
     ["float", "byte"]),
    ("state-first-unknown",
     ["kimi_linear", "fp8_ds_mla"],
     ["state", "byte"]),
]

BYTE_FIRST_CASES = [
    ("byte-first-mixed-dsmla",
     ["fp8_ds_mla", "fp8_e4m3"],
     ["byte", "native"]),
    ("byte-first-mixed",
     ["fp8_e4m3", None],
     ["byte", "float"]),
]


@pytest.mark.parametrize("label,flavours,kinds", NON_BYTE_FIRST_CASES)
def test_mixed_group_fills_per_layer_when_non_byte_layers_come_first(
        label, flavours, kinds):
    """Mixed/unknown groups no longer abort the serve: upstream iterates the
    group's layers individually, so every layer gets its own encoding --
    float/native storage via upstream fill, scalar-FP8 byte storage via the
    e4m3fn encoding. This mirrors the K3.1 MLA(fp8)+KDA(float) group."""
    connector, _ = _load_patched_connector()
    layers = [f"l{i}" for i in range(len(flavours))]
    groups = _groups_from(
        [[_LayerSpec(f) for f in flavours]], [layers])
    caches = {}
    for name, kind in zip(layers, kinds):
        if kind == "byte":
            caches[name] = torch.zeros((2, 4), dtype=torch.uint8)
        elif kind == "native":
            caches[name] = torch.zeros((2, 4), dtype=FN)
        elif kind == "float":
            caches[name] = torch.zeros((2, 4), dtype=torch.float32)
        else:
            caches[name] = [torch.zeros((2, 4), dtype=torch.bfloat16)]
    w = _make_worker(
        connector,
        "fp8_e4m3",
        groups,
        caches,
    )
    w._fill_blocks(0, [0], 4)
    # group UNKNOWN (unrecognised flavour) -> byte layers fall back to the
    # upstream fill; uint8 storage of 0.015 truncates to zero bytes.
    byte_expected = 0.015625 if "unknown" not in label else 0.0
    for name, kind in zip(layers, kinds):
        if kind == "byte":
            assert caches[name].view(FN)[0].float()[0].item() == byte_expected, name
        elif kind == "native":
            assert caches[name][0].float()[0].item() == 0.015625, name
        elif kind == "float":
            assert abs(caches[name][0].float()[0].item() - 0.015) < 1e-6, name


@pytest.mark.parametrize("label,flavours,kinds", BYTE_FIRST_CASES)
def test_mixed_group_fills_per_layer_when_byte_layer_comes_first(
        label, flavours, kinds):
    connector, _ = _load_patched_connector()
    layers = [f"l{i}" for i in range(len(flavours))]
    groups = _groups_from(
        [[_LayerSpec(f) for f in flavours]], [layers])
    caches = {}
    for name, kind in zip(layers, kinds):
        if kind == "byte":
            caches[name] = torch.zeros((2, 4), dtype=torch.uint8)
        else:
            caches[name] = torch.zeros((2, 4), dtype=FN)
    w = _make_worker(
        connector,
        "fp8_ds_mla" if "dsmla" in label else "auto",
        groups,
        caches,
    )
    w._fill_blocks(0, [0], 4)
    for name, kind in zip(layers, kinds):
        if kind == "byte":
            assert caches[name].view(FN)[0].float()[0].item() == 0.015625, name
        else:
            assert caches[name][0].float()[0].item() == 0.015625, name


def test_mixed_scalar_fp8_and_float_group_fills_per_layer():
    """scalar-FP8 + float layers in one group fill per layer: the byte layer
    is NOT truncated to zeros (the legacy upstream behaviour this patch
    guards against), the float layer keeps upstream semantics."""
    connector, _ = _load_patched_connector()
    layers = ["l_byte", "l_float"]
    groups = _groups_from(
        [[_LayerSpec("fp8_e4m3"), _LayerSpec(None)]], [layers])
    byte_cache = torch.zeros((2, 4), dtype=torch.uint8)
    float_cache = torch.zeros((2, 4), dtype=torch.float32)
    w = _make_worker(connector, "auto", groups,
                     {"l_byte": byte_cache, "l_float": float_cache})
    w._fill_blocks(0, [1], 4)
    assert byte_cache.view(FN)[1].float()[0].item() == 0.015625  # not zeros
    assert abs(float_cache[1][0].item() - 0.015) < 1e-6
    assert byte_cache[0].sum().item() == 0  # unselected block untouched
    assert float_cache[0].abs().sum().item() == 0


def test_unknown_flavour_falls_back_without_fatal():
    """Unrecognised flavours keep the fallback-not-fatal behaviour: upstream
    semantics plus a warning, never a serve abort on a bench-only path."""
    connector, _ = _load_patched_connector()
    layers = ["l0"]
    groups = _groups_from([[_LayerSpec("somefuture_fp9")]], [layers])
    cache = torch.zeros((2, 8), dtype=torch.uint8)
    w = _make_worker(connector, "fp8_e4m3", groups, {"l0": cache})
    w._fill_blocks(0, [0], 8)  # no exception
    # upstream uint8 fill of 0.015 truncates to zero bytes
    assert cache.max().item() == 0


# ----------------------------------------------------- float / state / cb ----


def test_float_cache_group_keeps_upstream_semantics():
    connector, _ = _load_patched_connector()
    layers = ["l0"]
    groups = _groups_from([[_LayerSpec()]], [layers])
    for dt in (torch.bfloat16, torch.float32):
        cf = torch.zeros((2, 4), dtype=dt)
        w = _make_worker(connector, "auto", groups, {"l0": cf})
        w._fill_blocks(0, [1], 4)
        assert torch.allclose(cf[1], torch.full((4,), 0.015, dtype=dt), atol=1e-6)
        assert cf[0].abs().sum().item() == 0


def test_state_list_branch_via_fill_blocks_keeps_upstream():
    connector, _ = _load_patched_connector()
    layers = ["l_gdn"]
    groups = _groups_from([[_LayerSpec("kimi_linear")]], [layers])
    st = [torch.zeros((2, 4), dtype=torch.bfloat16)]
    w = _make_worker(connector, "fp8_e4m3", groups, {"l_gdn": st})
    # upstream guard: an empty block_ids list returns before ANY layer loop,
    # so a state-only request must still carry at least one block id.
    w._fill_blocks(0, [1], 0)
    assert abs(st[0].float().mean().item() - 0.015) < 1e-3


def test_zero_fill_circular_group_stays_zero_bytes():
    connector, _ = _load_patched_connector()
    layers = ["l_cb"]
    groups = _groups_from([[_LayerSpec("fp8_e4m3")]], [layers])
    cache = torch.full((2, 4), 7, dtype=torch.uint8)
    w = _make_worker(connector, "fp8_e4m3", groups, {"l_cb": cache},
                     zero_fill_group_ids={0})
    w._fill_blocks(0, [1], 4)
    assert cache[1].max().item() == 0  # forced (0.0, 0.0) -> zeros
    assert cache[0].max().item() == 7


# ---------------------------------------------------------- view placement ---


def test_non_contiguous_view_written_in_place_real_chain():
    connector, _ = _load_patched_connector()
    layers = ["l0"]
    groups = _groups_from([[_LayerSpec("fp8_e4m3")]], [layers])
    base = torch.zeros((6, 2, 8), dtype=torch.uint8)
    view = base[::2]
    assert not view.is_contiguous()
    w = _make_worker(connector, "fp8_e4m3", groups, {"l0": view})
    w._fill_blocks(0, [1], 16)
    assert base[0].sum().item() == 0
    assert base[2].sum().item() == 0x08 * 16
    assert base[4].sum().item() == 0
    assert base[1].sum().item() == 0 and base[3].sum().item() == 0


# --------------------------------------------- broadcast write / id fastpath ---


def test_contiguous_range_fill_matches_reference_bytes():
    """Contiguous ids take the arange fast path and must land the same bytes
    as the explicit list path (2026-11-16 TTFT cut: no python-list round
    trip on the scheduler's dense ranges)."""
    connector, _ = _load_patched_connector()
    layers = ["l0"]
    groups = _groups_from([[_LayerSpec("fp8_e4m3")]], [layers])
    fast = torch.zeros((6, 8), dtype=torch.uint8)
    slow = torch.zeros((6, 8), dtype=torch.uint8)
    w = _make_worker(connector, "fp8_e4m3", groups,
                     {"l0": fast, "l1": slow})
    w._fill_blocks(0, [1, 2, 3, 4], 32)          # dense range -> arange path
    w.kv_caches["l0"] = slow
    w._fill_blocks(0, [1, 3, 4], 24)             # sparse -> tensor fallback
    assert (fast[1:5] == 0x08).all()
    assert (slow[[1, 3, 4]] == 0x08).all()
    assert fast[0].sum().item() == 0 and slow[2].sum().item() == 0


def test_int8_const_broadcast_wraps_bit_exact():
    connector, _ = _load_patched_connector()
    layers = ["l0"]
    groups = _groups_from([[_LayerSpec("fp8_e4m3")]], [layers])
    c8 = torch.zeros((3, 8), dtype=torch.int8)
    w = _make_worker(connector, "fp8_e4m3", groups, {"l0": c8},
                     fill_mean=-0.02)
    w._fill_blocks(0, [0, 1], 16)
    ref = int(torch.tensor([-0.02], dtype=torch.float32).to(FN)
              .view(torch.uint8)[0])
    ref_signed = torch.tensor([ref], dtype=torch.uint8).view(torch.int8)[0].item()
    assert set(c8[0].tolist()) == {ref_signed}
    assert set(c8[1].tolist()) == {ref_signed}
    assert c8[2].abs().sum().item() == 0


def test_ds_mla_fill_expanded_rows_match_per_row_write():
    """The ds_mla fill must equal the historical per-matrix write
    byte-for-byte (one 656B pattern row per selected block, 2-D cache)."""
    connector, _ = _load_patched_connector()
    spec = types.SimpleNamespace(
        cache_dtype_str="fp8_ds_mla",
        block_size=1,
        page_size_bytes=656,
    )
    groups = _groups_from([[spec]], [["l_mla"]])
    wide = torch.zeros((4, 656), dtype=torch.uint8)
    w = _make_worker(connector, "fp8_ds_mla", groups, {"l_mla": wide})
    w._fill_blocks(0, [0, 1, 2], 16)
    row = wide[0]
    assert wide[1].tolist() == row.tolist()
    assert wide[2].tolist() == row.tolist()
    assert row[0:128].view(FN).float()[0].item() == 0.015625
    assert wide[3].sum().item() == 0


def test_ds_mla_3d_cache_row_broadcast():
    """A (num_blocks, block_size, 656) ds_mla cache must fill every sub-row
    of the selected blocks with the same pattern (Claude review Q1: the 1-D
    row broadcast covers 3-D storage; an (n, 656) value would not)."""
    connector, _ = _load_patched_connector()
    spec = types.SimpleNamespace(
        cache_dtype_str="fp8_ds_mla",
        block_size=2,
        page_size_bytes=2 * 656,
    )
    groups = _groups_from([[spec]], [["l_mla"]])
    wide = torch.zeros((3, 2, 656), dtype=torch.uint8)
    w = _make_worker(connector, "fp8_ds_mla", groups, {"l_mla": wide})
    w._fill_blocks(0, [1], 16)
    pattern = wide[1, 0]
    assert wide[1, 1].tolist() == pattern.tolist()
    assert pattern[0:128].view(FN).float()[0].item() == 0.015625
    assert wide[0].sum().item() == 0 and wide[2].sum().item() == 0


def test_width_classification_fills_656_without_group_mode():
    """656-wide uint8: fp8_ds_mla pattern even when mode is unknown.

    The deployed K3.1 connector fills some per-layer tensors outside the
    ``_fill_blocks`` wrapper, so those calls arrive with ``mode=unknown`` and
    previously degraded to zeros with one warning per block (22k warnings per
    rank in the 128k bs32 run).  The 656 width alone identifies the record.
    """
    connector, patch = _load_patched_connector()
    spec = types.SimpleNamespace(
        cache_dtype_str="fp8_ds_mla", block_size=1, page_size_bytes=656
    )
    groups = _groups_from([[spec]], [["l_mla"]])
    cache = torch.zeros((5, 1, 1, 656), dtype=torch.uint8)
    w = _make_worker(connector, "fp8_ds_mla", groups, {"l_mla": cache})
    setattr(w, patch._CURRENT_MODE_ATTR, patch._GROUP_MODE_UNKNOWN)
    w._fill_block_tensor(cache, [1, 3], 0.015, 0.0)
    row = cache[1, 0, 0]
    assert row[0:128].view(FN).float()[0].item() == 0.015625
    assert cache[1].tolist() == cache[3].tolist()
    assert cache[1].sum().item() > 0
    assert (
        cache[0].sum().item() == 0
        and cache[2].sum().item() == 0
        and cache[4].sum().item() == 0
    )


def test_width_classification_fills_132_indexer_entry():
    """132-wide uint8: DSA indexer pattern (128 e4m3 values + unit scale)."""
    connector, patch = _load_patched_connector()
    spec = types.SimpleNamespace(
        cache_dtype_str="", block_size=1, page_size_bytes=132
    )
    groups = _groups_from([[spec]], [["l_idx"]])
    cache = torch.zeros((4, 1, 64, 132), dtype=torch.uint8)
    w = _make_worker(connector, "fp8_ds_mla", groups, {"l_idx": cache})
    setattr(w, patch._CURRENT_MODE_ATTR, patch._GROUP_MODE_UNKNOWN)
    w._fill_block_tensor(cache, [0, 2], 0.015, 0.0)
    row = cache[0, 0, 0]
    assert row[0:128].view(FN).float()[0].item() == 0.015625
    assert row[128:132].view(torch.float32)[0].item() == 1.0
    # the 1-D pattern row broadcasts over every sub-row of the block
    assert cache[0, 0, 63].tolist() == row.tolist()
    assert cache[2].sum().item() > 0
    assert cache[1].sum().item() == 0 and cache[3].sum().item() == 0


def test_patterns_are_built_once_and_cached(monkeypatch):
    """656/indexer patterns must be built once, not per fill call.

    Regression guard for the 2026-11-21 13:01 run: rebuilding the pattern in
    every ``_fill_block_tensor`` turned the 4k bs16 TTFT from 1.67 s to 5.0 s
    (fake prefill is fill-driven, thousands of calls per bench).
    """
    connector, patch = _load_patched_connector()
    patch._reset_pattern_cache()
    monkeypatch.delenv(patch._FILL_FAST_ENV, raising=False)
    counts = {"ds_mla": 0, "indexer": 0}
    real_ds, real_idx = patch._ds_mla_pattern, patch._indexer_pattern

    def counting_ds(*args, **kwargs):
        counts["ds_mla"] += 1
        return real_ds(*args, **kwargs)

    def counting_idx(*args, **kwargs):
        counts["indexer"] += 1
        return real_idx(*args, **kwargs)

    monkeypatch.setattr(patch, "_ds_mla_pattern", counting_ds)
    monkeypatch.setattr(patch, "_indexer_pattern", counting_idx)

    spec656 = types.SimpleNamespace(
        cache_dtype_str="fp8_ds_mla", block_size=1, page_size_bytes=656
    )
    mla = torch.zeros((6, 1, 1, 656), dtype=torch.uint8)
    w = _make_worker(
        connector, "fp8_ds_mla", _groups_from([[spec656]], [["l_mla"]]),
        {"l_mla": mla},
    )
    for blocks in ([0], [2, 4]):
        setattr(w, patch._CURRENT_MODE_ATTR, patch._GROUP_MODE_UNKNOWN)
        w._fill_block_tensor(mla, blocks, 0.015, 0.0)
    assert counts["ds_mla"] == 1, "ds_mla pattern rebuilt per call"
    assert mla[0].tolist() == mla[2].tolist() == mla[4].tolist()

    spec132 = types.SimpleNamespace(
        cache_dtype_str="", block_size=1, page_size_bytes=132
    )
    idx = torch.zeros((3, 1, 1, 132), dtype=torch.uint8)
    w2 = _make_worker(
        connector, "fp8_ds_mla", _groups_from([[spec132]], [["l_idx"]]),
        {"l_idx": idx},
    )
    for blocks in ([0], [2]):
        setattr(w2, patch._CURRENT_MODE_ATTR, patch._GROUP_MODE_UNKNOWN)
        w2._fill_block_tensor(idx, blocks, 0.015, 0.0)
    assert counts["indexer"] == 1, "indexer pattern rebuilt per call"
    assert idx[0].tolist() == idx[2].tolist()


def test_fast_fill_env_bypasses_pattern_writes(monkeypatch):
    """VLLM_HCU_DECODE_BENCH_FILL_FAST=1: upstream fill, no pattern cost."""
    connector, patch = _load_patched_connector()
    patch._reset_pattern_cache()
    calls = {"n": 0}
    real = patch._ds_mla_pattern

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(patch, "_ds_mla_pattern", counting)
    monkeypatch.setenv(patch._FILL_FAST_ENV, "1")

    spec = types.SimpleNamespace(
        cache_dtype_str="fp8_ds_mla", block_size=1, page_size_bytes=656
    )
    cache = torch.zeros((4, 1, 1, 656), dtype=torch.uint8)
    w = _make_worker(
        connector, "fp8_ds_mla", _groups_from([[spec]], [["l_mla"]]),
        {"l_mla": cache},
    )
    setattr(w, patch._CURRENT_MODE_ATTR, patch._GROUP_MODE_UNKNOWN)
    w._fill_block_tensor(cache, [1], 0.015, 0.0)

    assert calls["n"] == 0, "fast-fill mode must not build patterns"
    assert patch._PATTERN_CACHE == {}, "fast-fill mode must not populate the cache"


def test_block_ids_helper_range_keeps_step():
    """_block_ids_to_device: a range keeps its step; dense lists take the
    arange path with identical values; sparse lists fall back unchanged."""
    connector, patch = _load_patched_connector()
    ids = patch._block_ids_to_device(range(2, 10, 2), torch.device("cpu"))
    assert ids.tolist() == [2, 4, 6, 8]
    dense = patch._block_ids_to_device([3, 4, 5], torch.device("cpu"))
    assert dense.tolist() == [3, 4, 5]
    sparse = patch._block_ids_to_device([3, 7], torch.device("cpu"))
    assert sparse.tolist() == [3, 7]
    single = patch._block_ids_to_device([9], torch.device("cpu"))
    assert single.tolist() == [9]


# ------------------------------------------------------------- async gate ---


def test_async_fill_gate_full_loop(monkeypatch):
    """The async loop is ON by default: matched tokens flip to the async
    contract, the worker records request ids whose fill payload was
    submitted, and facade get_finished drains them as finished_recving.
    Setting the env to 0 keeps the legacy synchronous upstream semantics."""
    connector, patch = _load_patched_connector()
    facade = connector.DecodeBenchConnector
    worker_cls = connector.DecodeBenchConnectorWorker

    def _unwrap(cls, attr):
        cur = getattr(cls, attr)
        if getattr(cur, patch._WRAPPER_FLAG, False):
            setattr(cls, attr, getattr(cur, "__wrapped__", cur))

    try:
        # strip any wrapper a previous test left on the shared classes so
        # the kill-switch probe sees the true upstream methods
        _unwrap(facade, "get_num_new_matched_tokens")
        _unwrap(facade, "get_finished")
        _unwrap(worker_cls, "start_fill_kv")
        orig_matched = getattr(facade, "get_num_new_matched_tokens")
        orig_finished = getattr(facade, "get_finished")
        orig_start_fill = getattr(worker_cls, "start_fill_kv")
        request = types.SimpleNamespace(request_id="r1", num_tokens=1024)
        sched = types.SimpleNamespace(_filled_requests=set())
        # bind the REAL scheduler-side implementation onto the stub
        sched.get_num_new_matched_tokens = (
            connector.DecodeBenchConnectorScheduler
            .get_num_new_matched_tokens.__get__(sched)
        )
        inst = types.SimpleNamespace(
            connector_scheduler=sched, _filled_requests=set())
        # legacy sync semantics only when the kill-switch env is 0
        monkeypatch.setenv(patch._ASYNC_FILL_ENV, "0")
        facade.get_num_new_matched_tokens = orig_matched
        n, is_async = facade.get_num_new_matched_tokens(inst, request, 0)
        assert (n, is_async) == (1023, False)

        monkeypatch.delenv(patch._ASYNC_FILL_ENV, raising=False)
        patch._apply(importlib.import_module(patch.TARGET_MODULE))
        n, is_async = facade.get_num_new_matched_tokens(inst, request, 0)
        assert (n, is_async) == (1023, True)

        # the worker wrapper records the fill, the facade drains it once
        layers = ["l0"]
        groups = _groups_from([[_LayerSpec("fp8_e4m3")]], [layers])
        cache = torch.zeros((4, 8), dtype=torch.uint8)
        w = _make_worker(connector, "fp8_e4m3", groups, {"l0": cache})
        meta = types.SimpleNamespace(reqs_to_fill={"r9": ([[1]], 8)})
        w.start_fill_kv(meta)
        assert cache[1].view(FN).float()[0].item() == 0.015625
        fac = types.SimpleNamespace(connector_worker=w)
        sending, recving = facade.get_finished(fac, set())
        assert sending is None and recving == {"r9"}
        # drain-once: the second call sees an empty pendings set
        sending, recving = facade.get_finished(fac, set())
        assert sending is None and not recving
        # connector_worker=None (scheduler role) falls through untouched
        fac4 = types.SimpleNamespace(connector_worker=None)
        sending, recving = facade.get_finished(fac4, set())
        assert sending is None and recving is None
    finally:
        facade.get_num_new_matched_tokens = orig_matched
        facade.get_finished = orig_finished
        worker_cls.start_fill_kv = orig_start_fill


# ------------------------------------------------------------ registration ---


def test_registration_identity_and_targets():
    patch = importlib.import_module(
        "vllm_hcu.patch.platform.core_fix.patch_decode_bench_connector"
    )
    core_fix = importlib.import_module("vllm_hcu.patch.platform.core_fix")
    assert hasattr(core_fix, "register_platform_core_callbacks")
    assert (patch.PATCH_ID, patch.TARGET_MODULE) == (
        "platform.core.decode_bench_fp8_fill",
        MODULE_REF,
    )
    assert patch.TARGETS[1].endswith("DecodeBenchConnectorWorker._fill_blocks")
    for target in patch.TARGETS:
        assert target.startswith(MODULE_REF)
