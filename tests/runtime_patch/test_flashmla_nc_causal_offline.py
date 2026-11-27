"""Causal NC routing contracts, executable with Python stdlib only."""
from __future__ import annotations
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[2]
HOOK = "vllm_hcu/patch/worker/op_opt/patch_kimi_k3_dspark_draft_attention.py"
BACKEND = "vllm_hcu/v1/attention/backends/mla/flashmla.py"


def source(path):
    overrides = globals().get("SOURCE_OVERRIDES", {})
    return overrides[path] if path in overrides else (ROOT/path).read_text()


def compile_nodes(nodes, env):
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.Module(body=[future, *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "offline_causal", "exec"), env)
    return env


def policy():
    names = {"_draft_layer_causal", "_restrict_causal_draft_capability"}
    return compile_nodes([n for n in ast.parse(source(HOOK)).body
                          if isinstance(n, ast.FunctionDef) and n.name in names], {})


class PolicyTests(unittest.TestCase):
    def config(self, **kwargs):
        return NS(model_type="k3_dspark", **kwargs)

    def test_checkpoint_causal(self):
        cfg = self.config(dflash_config={"causal": True}, full_attention_causal=True,
                          sliding_window_non_causal=False, layer_types=["full_attention"])
        layer = NS(self_attn=NS(non_causal_multi_token_decode=True))
        policy()["_restrict_causal_draft_capability"](layer, {"config": cfg, "layer_idx": 0})
        self.assertFalse(layer.self_attn.non_causal_multi_token_decode)

    def test_true_nc_preserved(self):
        cfg = self.config(dflash_config={"causal": False})
        layer = NS(self_attn=NS(non_causal_multi_token_decode=True))
        policy()["_restrict_causal_draft_capability"](layer, {"config": cfg})
        self.assertTrue(layer.self_attn.non_causal_multi_token_decode)

    def test_resolver_precedence_matches_runtime(self):
        fn = policy()["_draft_layer_causal"]
        self.assertFalse(fn(self.config(is_causal=False, dflash_config={"causal": True}), 0))
        self.assertTrue(fn(self.config(dflash_config={"causal": True}, layer_types=["full_attention"]), 0))
        self.assertFalse(fn(self.config(layer_types=["full_attention"]), 0))
        self.assertTrue(fn(self.config(layer_types=["sliding_attention"]), 0))

    def test_unknown_config_not_guessed_from_legacy_flags(self):
        cfg = self.config(full_attention_causal=True)
        self.assertIsNone(policy()["_draft_layer_causal"](cfg, 0))

    def test_speculative_draft_config_fallback(self):
        draft = self.config(dflash_config={"causal": True})
        vconfig = NS(speculative_config=NS(draft_model_config=NS(hf_config=draft)))
        layer = NS(self_attn=NS(non_causal_multi_token_decode=True))
        policy()["_restrict_causal_draft_capability"](layer, {"vllm_config": vconfig})
        self.assertFalse(layer.self_attn.non_causal_multi_token_decode)

    def test_target_config_not_modified(self):
        cfg = NS(model_type="kimi_k3", dflash_config={"causal": True})
        layer = NS(self_attn=NS(non_causal_multi_token_decode=True))
        policy()["_restrict_causal_draft_capability"](layer, {"config": cfg})
        self.assertTrue(layer.self_attn.non_causal_multi_token_decode)

    def test_both_constructor_success_branches_apply_policy(self):
        tree = ast.parse(source(HOOK))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name)
                 and n.func.id == "_restrict_causal_draft_capability"]
        self.assertEqual(len(calls), 2)


class Vector:
    def __init__(self, values): self.values = values
    def __getitem__(self, key): return Vector(self.values[key])
    def __sub__(self, other): return Vector([a-b for a,b in zip(self.values, other.values)])
    def max(self): return NS(item=lambda: max(self.values))


def builder_fixture():
    calls = []
    class Base:
        def build(self, prefix, common, fast_build=False):
            if getattr(common, "fail", False): raise ValueError("upstream failure")
            return self._build_decode(None, NS(shape=(2,)), 64,
                                      Vector([0,7,14]), None, 14, None)
    def plan(*args, **kwargs):
        calls.append("generic")
        return NS(), None
    tree = ast.parse(source(BACKEND))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "FlashMLAMetadataBuilder")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in {"build", "_build_decode"}]
    definition = ast.ClassDef(name="Builder", bases=[ast.Name(id="Base", ctx=ast.Load())],
                              keywords=[], body=methods, decorator_list=[])
    env = compile_nodes([definition], dict(Base=Base, get_mla_metadata=plan,
          FlashMLADecodeMetadata=lambda **kwargs: NS(**kwargs)))
    obj = env["Builder"]()
    obj._nc_ready = obj.non_causal_multi_token_decode = True
    obj.is_fp8_kvcache = False  # fake generic planner: no device allocations
    obj.num_q_heads = 4
    obj.compilation_config = NS(cudagraph_mode=NS(has_full_cudagraphs=lambda: False))
    obj._build_nc_decode = lambda *args: calls.append("NC") or "NC"
    return obj, calls


class RoutingTests(unittest.TestCase):
    def test_causal_bypasses_nc_even_with_shared_capability(self):
        obj, calls = builder_fixture()
        obj.build(0, NS(causal=True))
        self.assertEqual(calls, ["generic"])
        self.assertFalse(hasattr(obj, "_nc_runtime_enabled"))

    def test_true_nc_uses_nc_builder(self):
        obj, calls = builder_fixture()
        self.assertEqual(obj.build(0, NS(causal=False)), "NC")
        self.assertEqual(calls, ["NC"])

    def test_exception_restores_previous_context(self):
        obj, calls = builder_fixture()
        obj._nc_runtime_enabled = True
        with self.assertRaisesRegex(ValueError, "upstream failure"):
            obj.build(0, NS(causal=True, fail=True))
        self.assertTrue(obj._nc_runtime_enabled)
        self.assertEqual(calls, [])

    def test_success_restores_previous_context(self):
        obj, _ = builder_fixture()
        obj._nc_runtime_enabled = False
        obj.build(0, NS(causal=False))
        self.assertFalse(obj._nc_runtime_enabled)

    def test_no_runtime_context_does_not_assume_nc(self):
        obj, calls = builder_fixture()
        obj._build_decode(None, NS(shape=(2,)), 64, Vector([0,7,14]), None, 14, None)
        self.assertEqual(calls, ["generic"])


if __name__ == "__main__":
    unittest.main()
