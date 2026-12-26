"""Exact Delivery fixture and isolated rsibox lifecycle, independent of Git HEAD."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "adapter_extension/src/hcu_vllm_das/dsa_cache_layer_split.py"
BASE_SHA256 = "2a3196ddaf8325a57073d8ef74ff538d4e914f6e001843df7aec1ebb25fc144e"
DELIVERY_BROADCAST = (
    "def _broadcast_pages(local_cache, pcp, owner_rank, device_ids, num_blocks,\n"
    "                     byte_offset, byte_stride, page_bytes, wire_offset, capacity):\n"
    "    \"\"\"Send exact physical pages without touching local holes or the null page.\"\"\"\n"
    "    pages = device_ids.numel()\n"
    "    if not pages:\n"
    "        return\n"
    "    storage = local_cache.untyped_storage()\n"
    "    raw_pages = torch.empty(0, dtype=torch.uint8, device=local_cache.device)\n"
    "    raw_pages.set_(storage, byte_offset, (num_blocks, page_bytes), (byte_stride, 1))\n"
    "    # Very small pools may have less than one page of wire capacity.\n"
    "    # Split the byte columns too, so a one-block cache remains valid.\n"
    "    for column in range(0, page_bytes, capacity):\n"
    "        width = min(page_bytes - column, capacity)\n"
    "        rows_per_chunk = max(1, capacity // width)\n"
    "        for start in range(0, pages, rows_per_chunk):\n"
    "            rows = min(rows_per_chunk, pages - start)\n"
    "            wire = torch.empty(0, dtype=torch.uint8, device=local_cache.device)\n"
    "            wire.set_(storage, wire_offset, (rows, width), (width, 1))\n"
    "            region = raw_pages[:, column:column + width]\n"
    "            selected_ids = device_ids[start:start + rows]\n"
    "            if pcp.rank_in_group == owner_rank:\n"
    "                torch.index_select(region, 0, selected_ids, out=wire)\n"
    "            pcp.broadcast(wire.view(-1), src=owner_rank)\n"
    "            if pcp.rank_in_group != owner_rank:\n"
    "                region.index_copy_(0, selected_ids, wire)\n"
)


class SimulatedJit:
    """Launch protocol used by rsibox when no Triton installation is present."""

    def __init__(self, function, launch):
        self.fn = function
        self.launch = launch
        self.pre_run_hooks = []
        self.device_caches = {}
        self.used_global_vals = {}
        self.starting_line_number = function.__code__.co_firstlineno
        self.raw_src = self.signature = self.parse = self._unsafe_update_src = None

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            for hook in self.pre_run_hooks:
                hook(*args, **kwargs)
            self.launch(grid, *args, **kwargs)
        return run


def delivery_source(candidate):
    prefix = candidate[:candidate.index("def _broadcast_pages(")]
    source = prefix.replace("from vllm.triton_utils import HAS_TRITON, tl, triton\n", "", 1)
    source = source.replace("from .environment import custom_ops_enabled\n", "", 1)
    # The historical fixture predates the 0.36 indexer. Reconstruct only
    # its reviewed digest, leaving the candidate and fixture hash intact.
    source = source.replace(
        "940d3ab116b0178584ddd958bc6ea50cc8b88773ed9c0f469c1ae1816c8bd4e7",
        "92c8e8864a8e1ee3fcf6f555f1333f96cd1580e6f592a4b781f90eb47b022144", 1)
    # The fixture also predates the later multimodal width guard (#768).
    source = source.replace(
        "    from .v41_pcp import validate_multimodal_pcp_width\n"
        "    validate_multimodal_pcp_width(vllm_config)\n", "", 1)
    source += DELIVERY_BROADCAST
    assert hashlib.sha256(source.encode()).hexdigest() == BASE_SHA256
    return source


def test_delivery_fixture():
    candidate = MODULE_PATH.read_text(encoding="utf-8")
    assert delivery_source(candidate) != candidate


def _livelab():
    if location := os.getenv("RSIBOX_LIVELAB"):
        return Path(location).resolve()
    for parent in REPO_ROOT.parents:
        location = parent / "rsibox/core/livelab"
        if (location / "kernel/swap.py").is_file():
            return location
    import pytest
    pytest.skip("set RSIBOX_LIVELAB for the optional RSIbox swap check")


def check_swap(tmp_path, exercise):
    with patch.object(sys, "path", [str(_livelab()), *sys.path]), patch.dict(sys.modules):
        from kernel import coordinator, journal, swap, witness

        candidate = MODULE_PATH.read_text(encoding="utf-8")
        base = delivery_source(candidate)
        targets = swap.changed_targets(base, candidate)
        assert targets == [["_broadcast_pages", 547]]
        analysis = swap.analyze(
            base, candidate, targets=targets, filename=str(MODULE_PATH),
            key_module="hcu_vllm_das.dsa_cache_layer_split",
            live={("_broadcast_pages", 547): True},
        )
        assert analysis["outside_changes"] is False
        assert analysis["new_error"] is None
        assert analysis["new_fields"] == analysis["removed"] == []
        assert analysis["resolved"] == targets
        kernel_line = candidate[:candidate.index("@triton.jit\ndef _copy_pages_u64_kernel(")].count("\n") + 1
        assert [(item["q"], item["line"]) for item in analysis["added"]] == [
            ("_copy_pages_u64_kernel", kernel_line)
        ]
        assert sorted(item["names"] for item in analysis["imports"] if item["changed"]) == [
            ["HAS_TRITON", "tl", "triton"], ["custom_ops_enabled"]
        ]

        path = tmp_path / MODULE_PATH.name
        path.write_text(base, encoding="utf-8")
        name = "hcu_vllm_das._tra176b_delivery"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        original = module._broadcast_pages
        original_code = original.__code__
        changes = journal.Journal("tra176b_v2")
        counters = witness.Witness()
        mark = changes.mark()
        result = swap.stage_and_apply(
            name, candidate, changes, counters, targets=targets, base_hash=BASE_SHA256[:16],
        )
        assert result["ok"] is True, result
        try:
            assert all(item.get("advisory") for item in result["findings"])
            assert module._broadcast_pages is original and original.__code__ is not original_code
            per_rank = {}
            for rank in range(8):
                for key in counters.counts:
                    counters.counts[key] = 0
                exercise(module, rank)
                per_rank[f"rank{rank}"] = dict(counters.counts)
                assert len(counters.counts) == 3 and set(counters.counts.values()) == {2}, per_rank
            assert coordinator.witness_uneven("worker", per_rank) == []
        finally:
            undone = changes.undo_to(mark)
            assert undone["ok"] and changes.mark() == mark, undone
        assert module._broadcast_pages is original and original.__code__ is original_code
        assert not counters.counts
        for symbol in ("_copy_pages_u64_kernel", "HAS_TRITON", "triton", "tl", "custom_ops_enabled"):
            assert not hasattr(module, symbol), symbol
        return per_rank, undone["undone"]
