# SPDX-License-Identifier: Apache-2.0
"""CPU-only AST isolation and strided Q destination contracts."""
import ast
import hashlib
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace
import textwrap
import unittest
from unittest.mock import patch

import torch


SOURCE = (Path(__file__).resolve().parents[2] /
          "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/query_workspace.py")
spec = importlib.util.spec_from_file_location("flash_query_workspace_cpu", SOURCE)
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)


class FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def original_forward(self, mqa_q_nope, W_UK_T, mqa_q_pe, padded=False):
    N, B, P = mqa_q_nope.shape
    L = W_UK_T.shape[-1]
    if padded:
        mqa_ql_nope = torch.bmm(mqa_q_nope, W_UK_T).transpose(0, 1)
    else:
        mqa_ql_nope = mqa_q_nope.new_empty((B, N, L))
        torch.bmm(mqa_q_nope, W_UK_T, out=mqa_ql_nope.transpose(0, 1))
    return mqa_ql_nope, mqa_q_pe


def body_hash(fn):
    node = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    return hashlib.sha256(candidate._dump_body(node.body).encode()).hexdigest()


class QueryWorkspaceCPU(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_default_off_does_not_touch_instance(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(candidate.configure(None, None))

    def test_core_pin_rejects_unreviewed_body(self):
        self.assertIsNone(candidate._rewrite_forward(original_forward))

    def test_rewrite_only_changes_target_instance_and_preserves_padded_branch(self):
        revised = candidate._rewrite_forward(original_forward, expected_hash=body_hash(original_forward))
        self.assertIsNotNone(revised)
        callback = []
        sentinel = object()
        changed = SimpleNamespace(_hcu_flash_query_workspace_bmm=lambda *args: callback.append(args) or sentinel)
        untouched = SimpleNamespace()
        nope = torch.randn(2, 3, 4)
        weight = torch.randn(2, 4, 5)
        rope = torch.randn(3, 2, 1)
        result = revised(changed, nope, weight, rope)
        self.assertIs(result[0], sentinel)
        self.assertIs(result[1], rope)
        self.assertEqual(len(callback), 1)
        self.assertTrue(torch.equal(original_forward(untouched, nope, weight, rope)[0],
                                    torch.bmm(nope, weight).transpose(0, 1)))
        result = revised(changed, nope, weight, rope, padded=True)
        self.assertTrue(torch.equal(result[0], torch.bmm(nope, weight).transpose(0, 1)))
        self.assertEqual(len(callback), 1)

    def test_rewritten_fallback_and_native_failure(self):
        revised = candidate._rewrite_forward(original_forward, expected_hash=body_hash(original_forward))
        nope = torch.randn(2, 3, 4)
        weight = torch.randn(2, 4, 5)
        rope = torch.randn(3, 2, 1)
        obj = SimpleNamespace(_hcu_flash_query_workspace_bmm=lambda *args: None)
        self.assertTrue(torch.equal(revised(obj, nope, weight, rope)[0],
                                    original_forward(obj, nope, weight, rope)[0]))
        with patch.object(torch, "bmm", side_effect=RuntimeError("BLAS failure")):
            with self.assertRaisesRegex(RuntimeError, "BLAS failure"):
                revised(obj, nope, weight, rope)

    def test_direct_write_and_rope_only_finish_with_padded_row_stride(self):
        torch.manual_seed(321)
        for heads in (32, 64):
            rows = 3
            nope = torch.randn(heads, rows, 192, dtype=torch.bfloat16).as_subclass(FakeCudaTensor)
            weight = torch.randn(heads, 192, 512, dtype=torch.bfloat16)
            rope = torch.randn(rows, heads, 64, dtype=torch.bfloat16)
            backing = torch.full((rows+2, heads, 576), -123, dtype=torch.bfloat16).as_subclass(FakeCudaTensor)
            workspace = backing[1:-1]
            layer = SimpleNamespace(impl=object())
            reference = torch.cat((torch.bmm(nope, weight).transpose(0, 1), rope), -1)
            with patch.object(candidate, "_runtime_allowed", return_value=True), \
                    patch.object(candidate, "_workspace", return_value=workspace):
                projected = candidate._try_bmm(layer, nope, weight, rope)
                self.assertEqual(projected.data_ptr(), workspace.data_ptr())
                self.assertTrue((workspace[..., 512:] == -123).all())
                result = candidate._finish_query(layer.impl, (projected, rope))
            self.assertIs(result, workspace)
            self.assertTrue(torch.equal(result, reference))
            self.assertTrue((backing[:1] == -123).all() and (backing[-1:] == -123).all())

    def test_full_graph_and_capture_keep_original_tuple(self):
        with patch.object(candidate, "_runtime_allowed", return_value=False), \
                patch.object(candidate, "_workspace", side_effect=AssertionError("must not request scratch")):
            q = (torch.empty(0), torch.empty(0))
            self.assertIsNone(candidate._try_bmm(None, None, None, None))
            self.assertIs(candidate._finish_query(None, q), q)

    def test_actual_core_projection_weight_permute_and_query_slices(self):
        # Actual Core post-load: W_UK is a slice of [L,N,P+V], then
        # W_UK_T=W_UK.permute(1,2,0). Its LAST stride is not1. An eligibility
        # check requiring contiguous W would silently disable every real layer.
        for heads in (32, 64):
            for rows in (2, 7):
                query = torch.randn(rows + 2, heads, 256, dtype=torch.bfloat16)[1:-1]
                nope = query[..., :192].transpose(0, 1).as_subclass(FakeCudaTensor)
                rope = query[..., 192:]
                kv_projection = torch.randn(512, heads, 448, dtype=torch.bfloat16)
                weight = kv_projection[..., :192].permute(1, 2, 0)
                self.assertNotEqual(weight.stride(-1), 1)
                old_query_bits = query.view(torch.int16).clone()
                old_weight_bits = weight.view(torch.int16).clone()
                owner = torch.full((rows + 2, heads, 576), -123,
                                   dtype=torch.bfloat16).as_subclass(FakeCudaTensor)
                workspace = owner[1:-1]
                reference = torch.cat((torch.bmm(nope, weight).transpose(0, 1), rope), -1)
                with patch.object(candidate, '_runtime_allowed', return_value=True), \
                        patch.object(candidate, '_workspace', return_value=workspace):
                    result = candidate._try_bmm(SimpleNamespace(impl=object()), nope, weight, rope)
                    self.assertIsNotNone(result)
                    result = candidate._finish_query(None, (result, rope))
                self.assertIs(result, workspace)
                self.assertTrue(torch.equal(result, reference))
                self.assertTrue(torch.equal(query.view(torch.int16), old_query_bits))
                self.assertTrue(torch.equal(weight.view(torch.int16), old_weight_bits))
                self.assertTrue((owner[0] == -123).all() and (owner[-1] == -123).all())

    def test_pointer_mismatch_keeps_tuple_unchanged(self):
        nope = torch.ones(3, 32, 512, dtype=torch.bfloat16).as_subclass(FakeCudaTensor)
        rope = torch.ones(3, 32, 64, dtype=torch.bfloat16)
        scratch = torch.full((3, 32, 576), -123, dtype=torch.bfloat16)
        q = (nope, rope)
        with patch.object(candidate, "_runtime_allowed", return_value=True), \
                patch.object(candidate, "_workspace", return_value=scratch):
            self.assertIs(candidate._finish_query(None, q), q)
        self.assertTrue((scratch == -123).all())

    def test_input_alias_rejected_before_bmm(self):
        scratch = torch.ones(3, 32, 576, dtype=torch.bfloat16)
        nope = scratch[..., :192].transpose(0, 1).as_subclass(FakeCudaTensor)
        weight = torch.ones(32, 192, 512, dtype=torch.bfloat16)
        rope = torch.ones(3, 32, 64, dtype=torch.bfloat16)
        with patch.object(candidate, "_runtime_allowed", return_value=True), \
                patch.object(candidate, "_workspace", return_value=scratch), \
                patch.object(torch, "bmm", side_effect=AssertionError("must not write alias")):
            self.assertIsNone(candidate._try_bmm(SimpleNamespace(impl=None), nope, weight, rope))

    def test_binding_is_per_instance_idempotent_and_reader_checks_owner(self):
        class Impl:
            dcp_world_size = 1
            _hcu_window_device = object()

            def forward_mqa(self, q, cache, metadata, attention_layer):
                return q

        class Layer:
            forward_impl = original_forward

            def __init__(self):
                self.impl = Impl()

        owner_type = type("HYV4FlashAttention", (), {"__module__": "test.hy_v4_flash.attention"})
        owner = owner_type()
        owner.mla_attn = Layer()
        untouched = Layer()
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1, prefill_context_parallel_size=4,
                data_parallel_size=1, pipeline_parallel_size=1, decode_context_parallel_size=1,
                enable_expert_parallel=True),
            kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
            kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
            cache_config=SimpleNamespace(cache_dtype="fp8_ds_mla"),
            speculative_config=None, lora_config=None,
            attention_config=SimpleNamespace(hisparse_config=None),
        )
        revised = candidate._rewrite_forward(original_forward, expected_hash=body_hash(original_forward))
        with patch.dict("os.environ", {candidate.FLAG: "1"}), \
                patch.object(torch.version, "hip", "CPU-contract"), \
                patch.object(candidate, "_rewrite_forward", return_value=revised):
            self.assertTrue(candidate.configure(owner, config))
            bound_reader = owner.mla_attn.impl.forward_mqa
            self.assertTrue(candidate.configure(owner, config))
            self.assertIs(owner.mla_attn.impl.forward_mqa, bound_reader)
        self.assertIs(untouched.forward_impl.__func__, original_forward)
        self.assertIs(untouched.impl.forward_mqa.__func__, Impl.forward_mqa)
        self.assertIs(owner.mla_attn.forward_impl.__self__, owner.mla_attn)
        original_q, replacement = object(), object()
        with patch.object(candidate, "_finish_query", return_value=replacement) as finish:
            self.assertIs(bound_reader(original_q, None, None, owner.mla_attn), replacement)
            self.assertIs(bound_reader(original_q, None, None, untouched), original_q)
            self.assertEqual(finish.call_count, 1)


if __name__ == "__main__":
    unittest.main()
