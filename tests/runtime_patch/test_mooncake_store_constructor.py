# SPDX-License-Identifier: Apache-2.0
"""CPU constructor contract without importing the native Mooncake runtime."""
import ast
import inspect
import unittest
from pathlib import Path
from types import SimpleNamespace as NS


class StoreConstructorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[2] / (
            "vllm_hcu/distributed/kv_transfer/kv_connector/v1/mooncake/store_connector.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        # Execute the production constructor and config helper; substitute only
        # the native base so constructor forwarding can run on a CPU host.
        selected = [node for node in tree.body if isinstance(
            node, (ast.ClassDef, ast.FunctionDef, ast.Assign))]

        class NativeStore:
            def __init__(self, vllm_config, role, kv_cache_config):
                self.native_args = (vllm_config, role, kv_cache_config)
                self.connector_worker = None

        scope = {"MooncakeStoreConnector": NativeStore, "Any": object,
                 "MooncakeStoreConnectorMetadata": object}
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), scope)
        cls.connector = scope["HcuMooncakeStoreConnector"]

    def test_positional_and_keyword_constructor_forwarding(self):
        config = NS(parallel_config=NS(world_size=16),
                    kv_transfer_config=NS(kv_connector_extra_config={}))
        for keyword in (False, True):
            with self.subTest(keyword=keyword):
                connector = (self.connector(vllm_config=config, role="scheduler",
                                            kv_cache_config="cache") if keyword
                             else self.connector(config, "scheduler", "cache"))
                self.assertEqual(connector.native_args, (config, "scheduler", "cache"))

    def test_constructor_does_not_advertise_dp_rank_support(self):
        # supports_kw accepts **kwargs as support for dp_rank. Binding must
        # reject it here, so the factory uses the normal three-argument path.
        with self.assertRaises(TypeError):
            inspect.signature(self.connector).bind(None, None, None, dp_rank=7)


if __name__ == "__main__":
    unittest.main()
