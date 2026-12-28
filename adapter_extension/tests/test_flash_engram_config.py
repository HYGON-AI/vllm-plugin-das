"""Flash EngramConfig admission on the public 0.33 fields."""

from types import SimpleNamespace
import unittest

from hcu_vllm_das import hyv4_flash_engram_config as flash_engram


class FakeEngramConfig:
    def __init__(self, cpu_offload=True, dp_shared_memory=None, use_thp=False,
                 embedding_across_dp=False):
        self.cpu_offload = cpu_offload
        self.dp_shared_memory = dp_shared_memory
        self.use_thp = use_thp
        self.embedding_across_dp = embedding_across_dp

    def verify_model_config(self, model_config):
        raise AssertionError("original verifier should not see Flash")

    def resolve_dp_shared_memory(self, parallel_config):
        if self.dp_shared_memory is None:
            self.dp_shared_memory = (
                self.cpu_offload
                and not self.use_thp
                and parallel_config.data_parallel_size > 1
            )

    def verify_parallel_config(self, parallel_config):
        if self.dp_shared_memory and parallel_config.data_parallel_size <= 1:
            raise ValueError("dp_shared_memory requires data_parallel_size > 1.")


class FlashEngramConfigTest(unittest.TestCase):
    def test_flash_is_admitted_and_pcp_sharing_is_allowed(self):
        module = SimpleNamespace(
            _NGRAM_LAYER_FIELDS={"DeepseekV41ForCausalLM": "engram_layer_ids"},
            EngramConfig=FakeEngramConfig,
        )
        import sys
        sys.modules["vllm.config.engram"] = module
        FakeEngramConfig._hcu_hy4_flash_engram_config_applied = False
        self.assertTrue(flash_engram.apply())
        self.assertIn("HYV4FlashForCausalLM", module._NGRAM_LAYER_FIELDS)

        config = FakeEngramConfig()
        model = SimpleNamespace(
            architecture="HYV4FlashForCausalLM",
            hf_text_config=SimpleNamespace(engram_layer_ids=[2, 12]),
        )
        config.verify_model_config(model)
        parallel = SimpleNamespace(
            data_parallel_size=1,
            prefill_context_parallel_size=8,
            enable_elastic_ep=False,
        )
        config.resolve_dp_shared_memory(parallel)
        self.assertTrue(config.dp_shared_memory)
        config.verify_parallel_config(parallel)

        shared = FakeEngramConfig(embedding_across_dp=True)
        with self.assertRaisesRegex(ValueError, "embedding_across_dp"):
            shared.verify_model_config(model)


if __name__ == "__main__":
    unittest.main()
