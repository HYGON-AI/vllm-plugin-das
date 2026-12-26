# SPDX-License-Identifier: Apache-2.0
import unittest

from upgrade_preflight import Repo, scan_extension_imports


class Tree:
    module_path = Repo.module_path

    def __init__(self, files):
        self.source_files = files

    def prefetch(self, paths):
        for path in paths:
            assert path in self.source_files

    def source(self, path):
        return self.source_files[path]


class ExtensionImportTests(unittest.TestCase):
    def test_group_by_moved_api_and_keep_all_consumers(self):
        plugin = Tree({
            "adapter_extension/src/hcu_vllm_das/a.py":
                "from vllm.old import Gone as alias\nfrom vllm.a import Here, VALUE, child\n",
            "tests/vllm033/b.py":
                "if False:\n    from vllm.old import Gone\nfrom vllm.a import Removed",
            "unrelated/test.py": "import vllm.unrelated",
        })
        target = Tree({"vllm/a/__init__.py": "from other import X as Here\nVALUE: str = 'ok'",
                       "vllm/a/child.py": ""})
        report = scan_extension_imports(plugin, target)
        rows = {finding["symbol"]: finding for finding in report["findings"]}
        self.assertEqual(set(rows), {"Gone", "Removed"})
        self.assertEqual(len(rows["Gone"]["users"]), 2)
        self.assertEqual(rows["Removed"]["reason"], "review-export")
        self.assertEqual(report["status"], "review")

    def test_syntax_errors_never_claim_clean_scan(self):
        plugin = Tree({"tests/vllm033/bad.py": "def :"})
        result = scan_extension_imports(plugin, Tree({}))
        self.assertTrue(result["parse_errors"])
        self.assertEqual(result["status"], "review")
