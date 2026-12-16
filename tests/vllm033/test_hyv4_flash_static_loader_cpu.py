# SPDX-License-Identifier: Apache-2.0
"""Exercise the target loader and shard audit without importing Torch or vLLM."""
from __future__ import annotations

import ast
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


SOURCE = (Path(__file__).resolve().parents[2] /
          "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/model.py")
PREFIX = "layers.1.mlp.experts"
LEAVES = ("packed", "scale", "shape")
PROJECTIONS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


class Backbone:
    def __init__(self, *, vllm_config, prefix):
        self.config = NS(num_experts=512, engram_layer_ids=[])
        self.quant_config = None
        self.layers = [NS(block_type="feedforward")] + [
            NS(block_type="moe", layer_idx=i) for i in range(1, 42)
        ]
        self.calls = []
        self.owned = range(512)
        self.params = {
            f"{PREFIX}.routed_experts.{projection}_weight_{leaf}": NS(weight_loader=self.load)
            for projection in ("w13", "w2") for leaf in LEAVES
        }

    def load(self, parameter, piece, target, *, shard_id, expert_id, return_success):
        if expert_id not in self.owned:
            return False
        self.calls.append((target, shard_id, expert_id, piece.logical))
        return return_success

    def named_parameters(self):
        return self.params.items()

    def get_submodule(self, name):
        return NS(expert_map_manager=NS(expert_map=None))


def loader_type():
    # Compile the actual loader, including its regex and auditing methods, with
    # only the model-construction and tensor/quantization dependencies replaced.
    tree = ast.parse(SOURCE.read_text())
    pattern = next(n for n in tree.body if isinstance(n, ast.Assign)
                   and n.targets[0].id == "_EXPERT_WEIGHT")
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HYV4FlashModel")
    cls.decorator_list = []
    methods = {"__init__", "_record_part", "load_weights", "verify_loaded_parts"}
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    env = dict(__package__="_flash_loader_test", HYV4ModelWithFactories=Backbone, re=re,
               default_weight_loader=None, _promote_fp8_scale=lambda n, p, v, *a, **kw: v)
    exec(compile(ast.Module(body=[pattern, cls], type_ignores=[]), str(SOURCE), "exec"), env)
    return env["HYV4FlashModel"]


class Value:
    def __init__(self, logical=None, shape=(512, 4, 2)):
        self.logical = logical
        self.shape = shape
        self.ndim = len(shape)

    def __getitem__(self, index):
        return Value(index, self.shape[1:])

    def chunk(self, count, dim):
        return (self,) * count


class FlashStaticLoader(unittest.TestCase):
    def model(self, role, active=True):
        seen = []
        cfg = NS(role=role, additional_config={}, speculative_config=NS(method="dfly") if role == "d" else None)

        def placement_for(config, layer):
            self.assertIs(config, cfg)
            seen.append(layer)
            # Non-self-inverse, crosses ranks, and differs by layer.
            return tuple((i + 36 + layer) % 512 for i in range(512)) if active else None

        with patch.dict(sys.modules, {"_flash_loader_test.flash_static": NS(placement_for=placement_for)}):
            model = loader_type()(vllm_config=cfg, prefix="language_model.model")
        self.assertEqual(seen, list(range(1, 42)))
        return model

    def test_target_stream_preserves_all_nine_parts_across_ranks(self):
        for role in ("p", "d"):
            with self.subTest(role=role):
                model = self.model(role)
                loaded = model.load_weights(
                    (f"{PREFIX}.{i}.{proj}.weight_{leaf}", Value(i))
                    for i in range(512) for proj in PROJECTIONS for leaf in LEAVES
                )
                self.assertEqual(loaded, set(model.params))
                model.verify_loaded_parts()
                expected = [
                    (f"{PREFIX}.routed_experts.{('w2' if shard == 'w2' else 'w13')}_weight_{leaf}",
                     shard, (i + 37) % 512, i)
                    for i in range(512) for shard in PROJECTIONS.values() for leaf in LEAVES
                ]
                self.assertEqual(model.calls, expected)

    def test_packed_rows_use_logical_source_and_audit_only_local_physical_slots(self):
        model = self.model("d")
        model.owned = range(32, 64)
        model.load_weights([(f"{PREFIX}.gate_up_proj.weight_packed", Value()),
                            (f"{PREFIX}.down_proj.weight_shape", Value(shape=(512, 2)))])
        self.assertEqual(len(model.calls), 32 * 3)
        for target, shard, slot, source in model.calls:
            self.assertEqual(source, (slot - 37) % 512)
            self.assertIn((slot, shard), model.loaded_parts[target])
        self.assertEqual(sum(map(len, model.loaded_parts.values())), 32 * 3)

    def test_disabled_placement_and_existing_errors(self):
        model = self.model("p", active=False)
        item = (f"{PREFIX}.0.gate_proj.weight_scale", Value(0))
        model.load_weights([item])
        self.assertEqual(model.calls[0][2:], (0, 0))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            model.load_weights([item])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            model.verify_loaded_parts()
        model = self.model("p")
        with self.assertRaisesRegex(ValueError, "out of range"):
            model.load_weights([(f"{PREFIX}.512.up_proj.weight_scale", Value(512))])
        with self.assertRaisesRegex(ValueError, "Invalid packed"):
            model.load_weights([(f"{PREFIX}.gate_proj.weight_shape", Value())])
        with self.assertRaisesRegex(ValueError, "Fused gate/up"):
            model.load_weights([(f"{PREFIX}.gate_up_proj.weight_shape", Value(shape=(512, 2)))])


if __name__ == "__main__":
    unittest.main()
