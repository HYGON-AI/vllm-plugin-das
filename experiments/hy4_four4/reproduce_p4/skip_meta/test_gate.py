#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Test the opt-in gate of an assembled HY4 P4 source tree using Python only."""
import ast
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


def extract(src):
    folder = src / "hcu_vllm_das/models/hy_v4_flash"
    module = ast.parse((folder / "swa.py").read_text())
    base = next(c for c in module.body if isinstance(c, ast.ClassDef)
                and c.name == "FlashSparseMetadataBuilder")
    init = next(m for m in base.body if isinstance(m, ast.FunctionDef)
                and m.name == "__init__")
    # Exercise precisely the new gate, leaving device initialization out.
    first = next(i for i, m in enumerate(init.body) if isinstance(m, ast.Assign)
                 and ast.unparse(m.targets[0]) == "skip_dense")
    init.body = init.body[first:]
    method = next(m for m in base.body if isinstance(m, ast.FunctionDef)
                  and m.name == "_build_chunked_context_fields")
    body = ast.parse("class Candidate(Core): pass")
    body.body[0].body = [init, method]
    namespace = {"os": os, "Core": Core}
    exec(compile((folder / "indexpool_dynamic_gate.py").read_text(),
                 "indexpool_dynamic_gate.py", "exec"), namespace)
    exec(compile(body, "swa.py", "exec"), namespace)
    return namespace["Candidate"]


class Core:
    def _build_chunked_context_fields(self, *args):
        self.calls.append(args)
        return self.fallback


class Lengths(list):
    def __getitem__(self, key):
        value = super().__getitem__(key)
        return Lengths(value) if isinstance(key, slice) else value

    def max(self):
        return NS(item=lambda: max(self))


def config():
    options = dict.fromkeys(["hy4_flash_pcp", "hy4_flash_pcp_ep_ht",
                             "hy4_flash_megamoe", "hyv4_flash_dynamic_indexpool",
                             "hyv4_flash_engram_ep4"], True)
    return NS(additional_config=options,
              parallel_config=NS(tensor_parallel_size=1, data_parallel_size=1,
                                 pipeline_parallel_size=1, decode_context_parallel_size=1,
                                 prefill_context_parallel_size=4, enable_expert_parallel=True),
              kv_transfer_config=NS(kv_role="kv_producer"),
              cache_config=NS(cache_dtype="fp8_ds_mla"),
              speculative_config=None, attention_config=NS(hisparse_config=None))


def make(cfg=None, topk=2048, **kwargs):
    obj = Candidate.__new__(Candidate)
    obj.__dict__.update(_hcu_pcp_bf16_prefill=True, use_pcp=True,
                        dcp_world_size=1, use_fp8_kv_cache=True,
                        use_hisparse=False, fp8_use_mixed_batch=False,
                        topk_mask_workspace=None, topk_tokens=topk,
                        calls=[], fallback=object())
    obj.__dict__.update(kwargs)
    Candidate.__init__(obj, None, None, cfg or config(), None)
    return obj


class Gate(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"HCU_HY4_FLASH_EXPERIMENTAL_EP4": "1",
                                     "HCU_HY4_FLASH_SKIP_DENSE_META": "1"})
        env.start()
        self.addCleanup(env.stop)

    def fallback(self, obj, lengths=(200000,), decodes=0, prefills=1, query=True):
        common = NS(seq_lens_cpu_upper_bound=None if lengths is None else Lengths(lengths))
        args = (common, decodes, prefills, object() if query else None)
        self.assertIs(obj._build_chunked_context_fields(*args), obj.fallback)
        self.assertEqual(len(obj.calls), 1)
        for actual, original in zip(obj.calls[0], args):
            self.assertIs(actual, original)

    def test_default_off_invalid_and_explicit_off(self):
        os.environ.pop("HCU_HY4_FLASH_SKIP_DENSE_META")
        self.fallback(make())
        os.environ["HCU_HY4_FLASH_SKIP_DENSE_META"] = "0"
        self.fallback(make())
        os.environ["HCU_HY4_FLASH_SKIP_DENSE_META"] = "yes"
        with self.assertRaises(ValueError):
            make()

    def test_only_pure_long_prefill(self):
        for topk in (512, 2048):
            # The extra row is padding and must not affect the decision.
            self.fallback(make(topk=topk), (topk, 999999))
            self.fallback(make(topk=topk), (topk-1,))
            self.fallback(make(topk=topk), (1, 200000), decodes=1)
            self.fallback(make(topk=topk), prefills=0)
            self.fallback(make(topk=topk), query=False)
            self.fallback(make(topk=topk), None)
            self.fallback(make(topk=topk), (), prefills=1)
            self.fallback(make(topk=topk, topk_mask_workspace=object()))
            obj = make(topk=topk)
            for seq in (topk+1, 103680, 306688):
                md = NS(seq_lens_cpu_upper_bound=Lengths([1, seq]))
                self.assertIsNone(obj._build_chunked_context_fields(md, 0, 2, object()))
                self.assertEqual(obj.calls, [])
            self.fallback(obj, (topk,))

    def test_flag_does_not_change_other_configurations(self):
        for name, value in [("_hcu_pcp_bf16_prefill", False), ("use_pcp", False),
                            ("dcp_world_size", 2), ("use_fp8_kv_cache", False),
                            ("use_hisparse", True), ("fp8_use_mixed_batch", True)]:
            self.fallback(make(**{name: value}))
        cfg = config()
        for owner, name, value in [
            (cfg, "speculative_config", object()),
            (cfg.kv_transfer_config, "kv_role", "kv_consumer"),
            (cfg.cache_config, "cache_dtype", "bf16"),
            (cfg.attention_config, "hisparse_config", object()),
            (cfg.parallel_config, "prefill_context_parallel_size", 8),
            (cfg.parallel_config, "enable_expert_parallel", False),
            (cfg.parallel_config, "tensor_parallel_size", 2),
            (cfg.parallel_config, "data_parallel_size", 2),
        ]:
            with patch.object(owner, name, value):
                self.fallback(make(cfg))
        os.environ["HCU_HY4_FLASH_EXPERIMENTAL_EP4"] = "0"
        self.fallback(make())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 -B test_gate.py <assembled plugin src>")
    Candidate = extract(Path(sys.argv.pop()))
    unittest.main()
