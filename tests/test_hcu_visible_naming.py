"""Source-only regression checks; no HCU or vLLM imports are required."""
import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class VisibleNamingTests(unittest.TestCase):
    def test_reported_runtime_messages(self):
        expected = {
            "adapter_extension/src/hcu_vllm_das/quantization/minimax31.py":
                "expected exactly one MiniMax M3 model scratch owner",
            "adapter_extension/src/hcu_vllm_das/qwen4/ple_amd.py":
                "Initialized PLE embedding %s: ",
            "vllm_hcu/model_executor/layers/fused_moe/megamoe_runtime.py":
                "in the serving environment using the HCU/HIP instructions at ",
        }
        for relative, fragment in expected.items():
            with self.subTest(path=relative):
                tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
                strings = [node.value for node in ast.walk(tree)
                           if isinstance(node, ast.Constant)
                           and isinstance(node.value, str)]
                self.assertTrue(any(fragment in value for value in strings))
                for value in strings:
                    if fragment in value:
                        self.assertNotRegex(value, r"(?i)\b(?:amd|dcu|xgmi)\b")


if __name__ == "__main__":
    unittest.main()
