# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contract tests for LayerSplitAttentionMixin._run_parallel_input_projections (TRA-173)."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
LAYER_SPLIT_PATH = (
    REPO_ROOT
    / "adapter_extension"
    / "src"
    / "hcu_vllm_das"
    / "v41_pcp_layer_split.py"
)
ADAPTER_API_PATH = LAYER_SPLIT_PATH.with_name("adapter_api.py")


def _adapter_api_source():
    if ADAPTER_API_PATH.is_file():
        return ADAPTER_API_PATH.read_bytes()

    # A sparse lane carries only changed files. Exercise the real resolver
    # from its pinned Delivery commit, including its import error handling.
    manifest = json.loads((REPO_ROOT.parent / "manifest.json").read_text())
    baseline = manifest["baseline"]
    repo = Path(baseline["worktree"]) / "vllm-hcu"
    source = f"{baseline['vllm-hcu']}:{ADAPTER_API_PATH.relative_to(REPO_ROOT)}"
    return subprocess.check_output(["git", "-C", str(repo), "show", source])


class _FakeTensor:
    def __init__(
        self,
        shape,
        dtype="bf16",
        device="cuda",
        contiguous=True,
        fill=1.0,
        row_tags=None,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = types.SimpleNamespace(type=device, index=0)
        self.is_cuda = device == "cuda"
        self._contiguous = contiguous
        if row_tags is not None:
            self.row_tags = list(row_tags)
        else:
            self.row_tags = [fill] * self.shape[0]

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def is_contiguous(self) -> bool:
        return self._contiguous

    def new_zeros(self, shape):
        return _FakeTensor(
            shape,
            dtype=self.dtype,
            device=self.device.type,
            contiguous=True,
            fill=0.0,
        )

    def copy_(self, src: "_FakeTensor") -> "_FakeTensor":
        if src.shape[0] != self.shape[0]:
            raise ValueError(f"Row mismatch: {src.shape[0]} vs {self.shape[0]}")
        self.row_tags[: src.shape[0]] = list(src.row_tags)
        return self

    def __getitem__(self, item):
        if isinstance(item, slice):
            sliced_tags = self.row_tags[item]
            return _FakeTensorView(self, item, sliced_tags)
        raise TypeError(f"Unsupported index: {item!r}")


class _FakeTensorView(_FakeTensor):
    def __init__(self, parent: _FakeTensor, item: slice, sliced_tags: list):
        start, stop, step = item.indices(parent.shape[0])
        rows = len(range(start, stop, step))
        super().__init__(
            (rows,) + parent.shape[1:],
            dtype=parent.dtype,
            device=parent.device.type,
            contiguous=True,
            row_tags=sliced_tags,
        )
        self._parent = parent
        self._slice_range = range(start, stop, step)

    def copy_(self, src: _FakeTensor) -> "_FakeTensorView":
        indices = list(self._slice_range)
        if src.shape[0] != len(indices):
            raise ValueError(f"Copy row mismatch: {src.shape[0]} vs {len(indices)}")
        for pos, val in zip(indices, src.row_tags):
            self._parent.row_tags[pos] = val
        self.row_tags = list(src.row_tags)
        return self


def _pkg(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__path__ = []
    return mod


def _load_layer_split_with_stubs(*, missing_triton: bool = False):
    saved_modules = sys.modules.copy()
    calls: list[tuple] = []
    state = types.SimpleNamespace(
        pages=types.SimpleNamespace(replay_layers=None),
        prefill=True,
        fwd_ctx=types.SimpleNamespace(attn_metadata=object()),
        super_returns_none_tail=False,
        custom_ops=True,
        disabled=set(),
    )

    class _BaseNativePcpAttention:
        def _run_parallel_input_projections(self, hidden_states):
            calls.append(
                (
                    "super._run_parallel_input_projections",
                    hidden_states.shape,
                    list(hidden_states.row_tags[:2])
                    if hidden_states.shape[0] >= 2
                    else list(hidden_states.row_tags),
                )
            )
            idx_val = (
                None
                if state.super_returns_none_tail
                else _FakeTensor((hidden_states.shape[0], 64), fill=9.0)
            )
            return (
                _FakeTensor((hidden_states.shape[0], 576), fill=7.0),
                _FakeTensor((hidden_states.shape[0], 1024), fill=8.0),
                idx_val,
            )

    class _BaseNativeIndexer:
        pass

    triton_mod = types.ModuleType("hcu_adapter.kernels.compressor_gemm_triton")

    def _supported(x, w):
        ok = (
            0 < x.shape[0] <= 32768
            and x.shape[1] == 5120
            and w.shape[1] == 5120
            and w.shape[0] in (512, 1024)
            and x.is_contiguous()
            and w.is_contiguous()
        )
        calls.append(("triton.supported", x.shape, w.shape, ok))
        return ok

    def _mm(x, w):
        calls.append(("triton.bf16_to_fp32_mm", x.shape, w.shape, x.row_tags[-1]))
        return _FakeTensor(
            (x.shape[0], w.shape[0]),
            dtype="fp32",
            row_tags=[t + 10.0 for t in x.row_tags],
        )

    triton_mod.SPLIT_K = 8
    triton_mod.supported = _supported
    triton_mod.bf16_to_fp32_mm = _mm
    triton_mod.prefill_supported = _supported
    triton_mod.prefill_bf16_to_fp32_mm = _mm

    hcu_adapter_pkg = _pkg("hcu_adapter")
    hcu_kernels_pkg = _pkg("hcu_adapter.kernels")
    hcu_adapter_pkg.kernels = hcu_kernels_pkg

    stubs = {
        "hcu_adapter": hcu_adapter_pkg,
        "hcu_adapter.kill_switch": types.SimpleNamespace(
            op_disabled=state.disabled.__contains__,
        ),
        "hcu_vllm_das.environment": types.SimpleNamespace(
            fp8_fusions_enabled=lambda: state.custom_ops,
            compressor_prefill_enabled=lambda: state.prefill,
        ),
        "hcu_adapter.kernels": hcu_kernels_pkg,
        "hcu_adapter.kernels.pcp_fork": types.SimpleNamespace(
            build_classes=lambda: {
                "attention": _BaseNativePcpAttention,
                "indexer": _BaseNativeIndexer,
            }
        ),
        "vllm": _pkg("vllm"),
        "vllm.forward_context": types.SimpleNamespace(
            is_forward_context_available=lambda: True,
            get_forward_context=lambda: state.fwd_ctx,
            override_forward_context=lambda *args: None,
        ),
        "vllm.models": _pkg("vllm.models"),
        "vllm.models.deepseek_v41": _pkg("vllm.models.deepseek_v41"),
        "vllm.models.deepseek_v41.attention": types.SimpleNamespace(
            DeepseekV4Attention=types.SimpleNamespace(
                _compressed_kv_cache=lambda self: None
            )
        ),
        "hcu_vllm_das": _pkg("hcu_vllm_das"),
        "hcu_vllm_das.dsa_prefill_pages": types.SimpleNamespace(
            active_prefill_pages=lambda: state.pages
        ),
        "hcu_vllm_das.dsa_cache_layer_split": types.SimpleNamespace(
            _prefix_owner_rank=lambda *args: 0,
            broadcast_kv_source_cache=lambda *args, **kw: None,
            layer_split_state=lambda: None,
            record_layer_split_state=lambda *args: None,
            swa_cache_owner_rank=lambda *args: 0,
            owner_swa_write_metadata=lambda meta, _p: meta,
            _is_owner=lambda *args: True,
        ),
    }

    if not missing_triton:
        hcu_kernels_pkg.compressor_gemm_triton = triton_mod
        stubs["hcu_adapter.kernels.compressor_gemm_triton"] = triton_mod

    @contextmanager
    def _ctx():
        try:
            for key in list(sys.modules):
                if key == "hcu_adapter" or key.startswith("hcu_adapter."):
                    sys.modules.pop(key, None)
            sys.modules.update(stubs)
            if missing_triton:
                sys.modules["hcu_adapter.kernels.compressor_gemm_triton"] = None  # type: ignore[assignment]

            api_spec = importlib.util.spec_from_file_location(
                "hcu_vllm_das.adapter_api", str(ADAPTER_API_PATH)
            )
            assert api_spec is not None and api_spec.loader is not None
            api_mod = importlib.util.module_from_spec(api_spec)
            sys.modules["hcu_vllm_das.adapter_api"] = api_mod
            exec(compile(_adapter_api_source(), str(ADAPTER_API_PATH), "exec"), vars(api_mod))
            sys.modules["hcu_vllm_das"].adapter_api = api_mod  # type: ignore[attr-defined]

            ls_spec = importlib.util.spec_from_file_location(
                "hcu_vllm_das.v41_pcp_layer_split", str(LAYER_SPLIT_PATH)
            )
            assert ls_spec is not None and ls_spec.loader is not None
            ls_mod = importlib.util.module_from_spec(ls_spec)
            sys.modules["hcu_vllm_das.v41_pcp_layer_split"] = ls_mod
            ls_spec.loader.exec_module(ls_mod)

            class Fp4LayerSplitPcpAttention(
                ls_mod.LayerSplitAttentionMixin, _BaseNativePcpAttention
            ):
                pass

            yield ls_mod, Fp4LayerSplitPcpAttention, calls, state
        finally:
            sys.modules.clear()
            sys.modules.update(saved_modules)

    return _ctx()


def _make_attn(attn_cls, calls, *, weight_n=1024, with_indexer=True):
    attn = attn_cls()
    attn.aux_stream_list = None
    attn.compressor = types.SimpleNamespace(
        fused_wkv_wgate=types.SimpleNamespace(
            weight=_FakeTensor((weight_n, 5120))
        )
    )
    attn._fused_wqa_wkv_gemm = lambda inp: (
        calls.append(("_fused_wqa_wkv_gemm", inp.shape, inp.row_tags[0])),
        _FakeTensor((inp.shape[0], 576), row_tags=list(inp.row_tags)),
    )[1]
    if with_indexer:
        attn.indexer = types.SimpleNamespace(
            weights_proj=lambda inp: (
                calls.append(("weights_proj", inp.shape, inp.row_tags[-1])),
                (
                    _FakeTensor(
                        (inp.shape[0], 64),
                        row_tags=[t + 20.0 for t in inp.row_tags],
                    ),
                    _FakeTensor((inp.shape[0], 1)),
                ),
            )[1]
        )
    else:
        attn.indexer = None
    return attn


class TestTra173V3LayerSplitCompressorCpu(unittest.TestCase):
    def test_ast_contract_no_inner_closures_and_no_top_level_import_changes(self):
        tree = ast.parse(LAYER_SPLIT_PATH.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                prefix = (node.module or "") if isinstance(node, ast.ImportFrom) else ""
                for alias in node.names:
                    name = f"{prefix}.{alias.name}"
                    self.assertNotIn("adapter_api", name)
                    self.assertNotIn("compressor_gemm_triton", name)

        ls_cls = [
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "LayerSplitAttentionMixin"
        ]
        self.assertEqual(len(ls_cls), 1)
        methods = [
            m
            for m in ls_cls[0].body
            if isinstance(m, ast.FunctionDef)
            and m.name == "_run_parallel_input_projections"
        ]
        self.assertEqual(len(methods), 1)
        fn = methods[0]
        nested = [
            type(child).__name__
            for child in ast.walk(fn)
            if child is not fn
            and isinstance(
                child,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.Lambda,
                    ast.GeneratorExp,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                ),
            )
        ]
        self.assertEqual(nested, [])

    def test_humming_cold_prefill_respects_replay_and_overrides(self):
        with _load_layer_split_with_stubs() as (_, cls, calls, state):
            attn = _make_attn(cls, calls, weight_n=1024)
            x = _FakeTensor((4096, 5120))
            kv = _FakeTensor((4096, 1024))
            attn._hcu_humming_compressor = types.SimpleNamespace(project=lambda *args: kv)
            # The explicit prefill provider wins even on an admitted size.
            self.assertIsNot(attn._run_parallel_input_projections(x)[1], kv)
            state.prefill = False
            self.assertIs(attn._run_parallel_input_projections(x)[1], kv)
            state.disabled.add("vllm_compressor_gemm")
            self.assertIsNot(attn._run_parallel_input_projections(x)[1], kv)
            state.disabled.clear()
            state.pages.replay_layers = types.SimpleNamespace(
                replay_batch=types.SimpleNamespace(hcu_projection_rows=4096, forward_context=state.fwd_ctx))
            self.assertIsNot(attn._run_parallel_input_projections(x)[1], kv)
            calls.clear()
            result = attn._run_parallel_input_projections(x[:300])[1]
            self.assertEqual(result.shape, (300, 1024))
            self.assertEqual(calls[0][:2], ("super._run_parallel_input_projections", (4096, 5120)))

    def test_nt_prefill_dispatches_to_compressor_gemm_triton_for_1024_and_512(self):
        with _load_layer_split_with_stubs() as (_ls_mod, attn_cls, calls, _state):
            for n in (1024, 512):
                calls.clear()
                attn = _make_attn(attn_cls, calls, weight_n=n)
                qr_kv, kv_score, idx_w = attn._run_parallel_input_projections(
                    _FakeTensor((4096, 5120), fill=2.0)
                )
                self.assertEqual(qr_kv.shape, (4096, 576))
                self.assertEqual(kv_score.shape, (4096, n))
                self.assertEqual(idx_w.shape, (4096, 64))
                self.assertFalse(
                    any(c[0] == "super._run_parallel_input_projections" for c in calls)
                )
                self.assertEqual(
                    [c[0] for c in calls],
                    [
                        "triton.supported",
                        "triton.bf16_to_fp32_mm",
                        "_fused_wqa_wkv_gemm",
                        "weights_proj",
                    ],
                )

            calls.clear()
            attn_no_idx = _make_attn(attn_cls, calls, weight_n=1024, with_indexer=False)
            qr_kv, kv_score, idx_w = attn_no_idx._run_parallel_input_projections(
                _FakeTensor((64, 5120), fill=3.0)
            )
            self.assertEqual(qr_kv.shape, (64, 576))
            self.assertEqual(kv_score.shape, (64, 1024))
            self.assertIsNone(idx_w)

    def test_replay_slice_rows_true_pads_to_projection_rows_and_slices_back(self):
        with _load_layer_split_with_stubs() as (_ls_mod, attn_cls, calls, state):
            state.pages = types.SimpleNamespace(
                replay_layers=types.SimpleNamespace(
                    replay_batch=types.SimpleNamespace(
                        hcu_projection_rows=512,
                        forward_context=state.fwd_ctx,
                    )
                )
            )
            attn = _make_attn(attn_cls, calls, weight_n=512)
            x = _FakeTensor((300, 5120), row_tags=[float(i + 1) for i in range(300)])
            qr_kv, kv_score, idx_w = attn._run_parallel_input_projections(x)
            self.assertEqual(qr_kv.shape, (300, 576))
            self.assertEqual(kv_score.shape, (300, 512))
            self.assertEqual(idx_w.shape, (300, 64))
            self.assertEqual(qr_kv.row_tags[0], 1.0)
            self.assertEqual(kv_score.row_tags[-1], 310.0)
            self.assertEqual(idx_w.row_tags[-1], 320.0)
            # Kernel saw padded (512, 5120) whose trailing rows are 0.0.
            self.assertIn(
                ("triton.bf16_to_fp32_mm", (512, 5120), (512, 5120), 0.0), calls
            )

            # When compressor is None under replay padding, super() receives padded (512, 5120)
            # and None tails stay None when sliced back to rows=300.
            calls.clear()
            state.super_returns_none_tail = True
            attn.compressor = None
            qr2, kv2, idx2 = attn._run_parallel_input_projections(x)
            self.assertEqual(qr2.shape, (300, 576))
            self.assertEqual(kv2.shape, (300, 1024))
            self.assertIsNone(idx2)
            self.assertEqual(
                calls,
                [("super._run_parallel_input_projections", (512, 5120), [1.0, 2.0])],
            )

    def test_fallbacks_preserve_super_path(self):
        with _load_layer_split_with_stubs() as (_ls_mod, attn_cls, calls, _state):
            attn = _make_attn(attn_cls, calls, weight_n=1024)
            x = _FakeTensor((4096, 5120))

            # 1. aux_stream_list is not None
            calls.clear()
            attn.aux_stream_list = [object()]
            attn._run_parallel_input_projections(x)
            self.assertEqual(calls[0][0], "super._run_parallel_input_projections")
            attn.aux_stream_list = None

            # 2. compressor is None
            calls.clear()
            orig_comp = attn.compressor
            attn.compressor = None
            attn._run_parallel_input_projections(x)
            self.assertEqual(calls[0][0], "super._run_parallel_input_projections")
            attn.compressor = orig_comp

            # 3. missing weight
            calls.clear()
            attn.compressor = types.SimpleNamespace(
                fused_wkv_wgate=types.SimpleNamespace(weight=None)
            )
            attn._run_parallel_input_projections(x)
            self.assertEqual(calls[0][0], "super._run_parallel_input_projections")
            attn.compressor = orig_comp

            # 4. mod.supported == False (M=32769, non-contiguous, unsupported N=768)
            for bad_x, bad_n in (
                (_FakeTensor((32769, 5120)), 1024),
                (_FakeTensor((4096, 5120), contiguous=False), 1024),
                (_FakeTensor((4096, 5120)), 768),
            ):
                calls.clear()
                attn.compressor.fused_wkv_wgate.weight = _FakeTensor((bad_n, 5120))
                attn._run_parallel_input_projections(bad_x)
                self.assertEqual(
                    [c[0] for c in calls],
                    ["triton.supported", "super._run_parallel_input_projections"],
                )

        # 5. optional_adapter_module returns None when triton module is missing
        with _load_layer_split_with_stubs(missing_triton=True) as (
            _ls_mod,
            attn_cls,
            calls,
            _state,
        ):
            attn = _make_attn(attn_cls, calls, weight_n=1024)
            attn._run_parallel_input_projections(_FakeTensor((4096, 5120)))
            self.assertEqual(calls[0][0], "super._run_parallel_input_projections")

    def test_disabled_and_legacy_providers_skip_even_the_support_probe(self):
        with _load_layer_split_with_stubs() as (_, attn_cls, calls, state):
            attn = _make_attn(attn_cls, calls)
            mod = sys.modules["hcu_adapter.kernels.compressor_gemm_triton"]
            for mode in ("master", "compressor", "wrong_split", "missing_split"):
                state.custom_ops = mode != "master"
                state.disabled.clear()
                if mode == "compressor":
                    state.disabled.add("vllm_compressor_gemm")
                if mode == "wrong_split":
                    mod.SPLIT_K = 4
                if mode == "missing_split":
                    del mod.SPLIT_K
                for rows in (65, 129):
                    with self.subTest(mode=mode, rows=rows):
                        calls.clear()
                        attn._run_parallel_input_projections(_FakeTensor((rows, 5120)))
                        self.assertEqual(
                            [c[0] for c in calls], ["super._run_parallel_input_projections"]
                        )

    def test_projection_api_uses_padded_rows_and_explicit_prefill_capability(self):
        with _load_layer_split_with_stubs() as (_, cls, calls, state):
            layer = _make_attn(cls, calls)
            provider = sys.modules["hcu_adapter.kernels.compressor_gemm_triton"]
            routes = []
            fixed = provider.bf16_to_fp32_mm
            provider.bf16_to_fp32_mm = lambda x, w: routes.append("split") or fixed(x, w)
            provider.prefill_bf16_to_fp32_mm = lambda x, w: routes.append("prefill") or fixed(x, w)

            def check(rows, expected):
                calls.clear()
                routes.clear()
                layer._run_parallel_input_projections(_FakeTensor((rows, 5120)))
                if expected == "native":
                    self.assertEqual([c[0] for c in calls], ["super._run_parallel_input_projections"])
                else:
                    self.assertEqual(routes, [expected])

            check(256, "split")
            state.prefill = False
            check(257, "native")
            state.prefill = True
            check(257, "prefill")
            check(4096, "prefill")
            state.pages = None
            check(4096, "native")
            state.pages = types.SimpleNamespace(replay_layers=types.SimpleNamespace(
                replay_batch=types.SimpleNamespace(hcu_projection_rows=257, forward_context=state.fwd_ctx)))
            check(256, "prefill")
            del provider.prefill_supported
            check(256, "native")
            check(4096, "native")

    def test_provider_decline_falls_back_but_launch_errors_propagate(self):
        with _load_layer_split_with_stubs() as (_, attn_cls, calls, _state):
            attn = _make_attn(attn_cls, calls)
            mod = sys.modules["hcu_adapter.kernels.compressor_gemm_triton"]
            x = _FakeTensor((65, 5120))
            for result in (None, NotImplemented):
                calls.clear()
                mod.bf16_to_fp32_mm = lambda x, w, value=result: value
                attn._run_parallel_input_projections(x)
                self.assertEqual(
                    [c[0] for c in calls],
                    ["triton.supported", "super._run_parallel_input_projections"],
                )

            def fail(x, w):
                raise RuntimeError("launch failed")

            mod.bf16_to_fp32_mm = fail
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                attn._run_parallel_input_projections(x)

    def test_live_code_swap_without_subclass_rebind(self):
        with _load_layer_split_with_stubs() as (ls_mod, attn_cls, calls, _state):
            attn = _make_attn(attn_cls, calls, weight_n=1024)
            target_fn = ls_mod.LayerSplitAttentionMixin._run_parallel_input_projections
            new_code = target_fn.__code__
            legacy_src = (
                "class _Dummy:\n"
                "    def _legacy(self, hidden_states):\n"
                "        pages = active_prefill_pages()\n"
                "        return super()._run_parallel_input_projections(hidden_states)\n"
            )
            ns: dict[str, object] = {}
            exec(compile(legacy_src, "<legacy_v3>", "exec"), ns)
            legacy_fn = ns["_Dummy"]._legacy  # type: ignore[attr-defined]
            assert isinstance(legacy_fn, types.FunctionType)

            try:
                target_fn.__code__ = legacy_fn.__code__
                attn._run_parallel_input_projections(_FakeTensor((4096, 5120)))
                self.assertEqual(
                    [c[0] for c in calls], ["super._run_parallel_input_projections"]
                )

                calls.clear()
                target_fn.__code__ = new_code
                attn._run_parallel_input_projections(_FakeTensor((4096, 5120)))
                self.assertEqual(
                    [c[0] for c in calls],
                    [
                        "triton.supported",
                        "triton.bf16_to_fp32_mm",
                        "_fused_wqa_wkv_gemm",
                        "weights_proj",
                    ],
                )
            finally:
                target_fn.__code__ = new_code


if __name__ == "__main__":
    unittest.main()
