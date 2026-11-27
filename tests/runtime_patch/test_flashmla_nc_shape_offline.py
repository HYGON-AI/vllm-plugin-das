"""Stdlib-only NC metadata tests; direct execution imports no torch/vLLM.

Run against an applied candidate: python3 tests/runtime_patch/test_flashmla_nc_shape_offline.py
For an unapplied candidate use patches/verify_nc_shape_candidate.py.
"""
from __future__ import annotations

import ast
import functools
import inspect
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
HOOK = "vllm_hcu/patch/worker/op_opt/patch_kimi_k3_dspark_batch_shape.py"
BACKEND = "vllm_hcu/v1/attention/backends/mla/flashmla.py"


def source(path):
    overrides = globals().get("SOURCE_OVERRIDES", {})
    return overrides[path] if path in overrides else (ROOT / path).read_text()


def extract(path, names, env):
    tree = ast.parse(source(path))
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), path, "exec"), env)
    return env


class FakeTensor:
    def __init__(self, shape, values=None):
        self.shape, self.values = shape, values

    def tolist(self):
        return list(self.values)

    def __getitem__(self, key):
        assert isinstance(key, slice)
        start, stop, step = key.indices(self.shape[0])
        return FakeTensor((len(range(start, stop, step)), *self.shape[1:]))


def builder_fixture():
    calls = []
    def plan(seq, q, heads, **kwargs):
        calls.append((seq.shape[0], q, heads))
        return SimpleNamespace(), None
    env = extract(BACKEND, ["_nc_decode_query_len"], {})
    env.update(_NC_PAGE_BLOCK=64, get_mla_metadata=plan,
               get_mla_metadata_dense_fp8=lambda seq, *args: (
                   FakeTensor((4, 8)), FakeTensor((seq.shape[0] + 1,))),
               FlashMLADecodeMetadata=lambda **kwargs: SimpleNamespace(**kwargs))
    tree = ast.parse(source(BACKEND))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "FlashMLAMetadataBuilder")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_build_nc_decode")
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), BACKEND, "exec"), env)
    owner = SimpleNamespace(
        _nc_subpage=1, _nc_bt_buf=FakeTensor((33, 16)), _nc_bt_cols=16,
        num_q_heads=4, compilation_config=SimpleNamespace(cudagraph_mode=
            SimpleNamespace(has_full_cudagraphs=lambda: False)),
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(
            block_size=64, num_gpu_blocks=64)),
        _fill_nc_bt=lambda *args: calls.append(("fill", args[0])),
    )
    def build(lengths, total=None, table_rows=None):
        starts = [0]
        for length in lengths:
            starts.append(starts[-1] + length)
        rows = len(lengths)
        return env["_build_nc_decode"](
            owner, FakeTensor((rows if table_rows is None else table_rows, 16)),
            FakeTensor((rows,)), 64, FakeTensor((rows + 1,), starts), None,
            starts[-1] if total is None else total, None)
    return env, build, calls


class NCBuilderTests(unittest.TestCase):
    def test_uniform(self):
        _, build, calls = builder_fixture()
        result = build([7, 7])
        self.assertEqual(result.block_table.shape, (2, 16))
        self.assertEqual(calls, [(2, 28, 1), ("fill", 2)])

    def test_single_request(self):
        _, build, calls = builder_fixture()
        build([8])
        self.assertEqual(calls[0], (1, 32, 1))

    def test_single_request_can_hide_padding_in_old_divisibility_check(self):
        _, build, calls = builder_fixture()
        with self.assertRaisesRegex(RuntimeError, "query_lengths"):
            build([7], total=14)
        self.assertEqual(calls, [])

    def test_non_divisible_rejected_before_planning(self):
        _, build, calls = builder_fixture()
        with self.assertRaisesRegex(RuntimeError, r"15 tokens.*2 decode rows.*8, 7"):
            build([8, 7])
        self.assertEqual(calls, [])

    def test_divisible_but_ragged_rejected(self):
        _, build, calls = builder_fixture()
        with self.assertRaisesRegex(RuntimeError, "query_lengths"):
            build([6, 8])
        self.assertEqual(calls, [])

    def test_zero_physical_rows_rejected(self):
        _, build, calls = builder_fixture()
        with self.assertRaisesRegex(RuntimeError, "0 decode rows"):
            build([])
        self.assertEqual(calls, [])

    def test_trailing_padding_accepted(self):
        _, build, calls = builder_fixture()
        build([7, 7, 0], total=21)
        self.assertEqual(calls[0], (3, 28, 1))

    def test_padding_cannot_hide_wrong_token_budget(self):
        _, build, calls = builder_fixture()
        with self.assertRaises(RuntimeError):
            build([7, 7, 0], total=14)
        self.assertEqual(calls, [])

    def test_non_trailing_padding_rejected(self):
        _, build, _ = builder_fixture()
        with self.assertRaises(RuntimeError):
            build([7, 0, 7], total=21)

    def test_all_dummy_rows_boundary(self):
        _, build, calls = builder_fixture()
        build([0, 0], total=14)
        self.assertEqual(calls[0], (2, 28, 1))

    def test_block_table_row_mismatch(self):
        _, build, calls = builder_fixture()
        with self.assertRaisesRegex(RuntimeError, "block table/sequence"):
            build([7, 7], table_rows=1)
        self.assertEqual(calls, [])

    def test_malformed_offsets(self):
        env, _, _ = builder_fixture()
        for starts in ([1, 8, 15], [0, 7], [0, -7, 14]):
            with self.subTest(starts=starts), self.assertRaises(RuntimeError):
                env["_nc_decode_query_len"](14, 2, FakeTensor((len(starts),), starts))


def hook_fixture():
    calls = []
    class DFlash:
        def _build_draft_attn_metadata(self, num_reqs, num_reqs_padded,
                num_tokens_padded, seq_lens_cpu_upper_bound, step,
                num_query_per_req=None, causal=False, query_start_loc_np=None,
                dcp_local_seq_lens=None):
            calls.append((num_reqs, num_reqs_padded, num_tokens_padded,
                          causal, query_start_loc_np))
            return "metadata"
    class DSpark(DFlash):
        pass
    target_name = "vllm.v1.worker.gpu.spec_decode.dspark.speculator"
    target = ModuleType(target_name)
    target.DSparkSpeculator = DSpark
    env = dict(functools=functools, signature=inspect.signature,
               TARGET_MODULE=target_name, TARGETS=(target_name + ".DSparkSpeculator._build_draft_attn_metadata",),
               _MARKER="_vllm_hcu_dspark_batch_shape_applied",
               PatchCompatibilityError=RuntimeError,
               load_exact_module=lambda name, module: module,
               require_class=lambda module, name, path: getattr(module, name))
    extract(HOOK, ["_uniform_padded_rows", "apply_to_module"], env)
    env["apply_to_module"](target)
    obj = DSpark()
    obj.draft_attn_layer_names = ["draft"]
    obj.num_query_per_req, obj.max_num_reqs, obj.max_num_tokens = 7, 32, 256
    return obj, DFlash, target, env, calls


class DSparkPaddingTests(unittest.TestCase):
    def test_dp_112_tokens_15_rows(self):
        obj, _, _, _, calls = hook_fixture()
        obj._build_draft_attn_metadata(15, 15, 112, None, 7, causal=True)
        self.assertEqual(calls, [(15, 16, 112, True, None)])
        _, build, plans = builder_fixture()
        build([7] * 15 + [0], total=112)
        self.assertEqual(plans[0], (16, 28, 1))

    def test_15_tokens_2_rows_when_query_len_5(self):
        obj, _, _, _, calls = hook_fixture()
        obj.num_query_per_req = 5
        obj._build_draft_attn_metadata(num_reqs=2, num_reqs_padded=2,
            num_tokens_padded=15, seq_lens_cpu_upper_bound=None, step=5)
        self.assertEqual(calls, [(2, 3, 15, False, None)])
        _, build, plans = builder_fixture()
        build([5, 5, 0], total=15)
        self.assertEqual(plans[0], (3, 20, 1))

    def test_already_rectangular_unchanged(self):
        obj, _, _, _, calls = hook_fixture()
        obj._build_draft_attn_metadata(2, 2, 14, None, 7)
        self.assertEqual(calls[0][:3], (2, 2, 14))

    def test_anchor_plus_one_layout_uses_actual_query_length(self):
        obj, _, _, _, calls = hook_fixture()
        obj.num_query_per_req = 8
        obj._build_draft_attn_metadata(2, 2, 24, None, 8)
        self.assertEqual(calls[0][:3], (2, 3, 24))

    def test_no_guess_for_15_tokens_with_query_len_7(self):
        obj, _, _, _, calls = hook_fixture()
        with self.assertRaisesRegex(RuntimeError, "non-rectangular dispatch"):
            obj._build_draft_attn_metadata(2, 2, 15, None, 7)
        self.assertEqual(calls, [])

    def test_explicit_ragged_layout_delegated(self):
        obj, _, _, _, calls = hook_fixture()
        obj._build_draft_attn_metadata(2, 2, 15, None, 7,
                                      query_start_loc_np=[0, 8, 15])
        self.assertEqual(calls[0][1], 2)

    def test_capacity_failure(self):
        obj, _, _, _, calls = hook_fixture()
        obj.max_num_reqs = 15
        with self.assertRaises(RuntimeError):
            obj._build_draft_attn_metadata(15, 15, 112, None, 7)
        self.assertEqual(calls, [])

    def test_empty_boundary(self):
        obj, _, _, _, calls = hook_fixture()
        obj._build_draft_attn_metadata(0, 0, 0, None, 7)
        self.assertEqual(calls[0][:3], (0, 0, 0))

    def test_only_dspark_class_and_idempotent(self):
        obj, base, target, env, calls = hook_fixture()
        self.assertFalse(env["apply_to_module"](target))
        base()._build_draft_attn_metadata(15, 15, 112, None, 7)
        self.assertEqual(calls[0][1], 15)
        self.assertNotEqual(base._build_draft_attn_metadata,
                            type(obj)._build_draft_attn_metadata)


if __name__ == "__main__":
    unittest.main()
