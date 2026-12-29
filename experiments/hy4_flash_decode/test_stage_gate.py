# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace as NS

from stage_gate import admitted


class GateTest(unittest.TestCase):
    def test_scope(self):
        worker = NS(gcnArchName="gfx938:sramecc+", multi_processor_count=64)
        p = NS(
            tensor_parallel_size=4,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            enable_elastic_ep=False,
            enable_eplb=False,
        )
        cfg = NS(
            parallel_config=p,
            model_config=NS(hf_text_config=NS(model_type="hy_v4_flash")),
            speculative_config=NS(method="dfly"),
            kernel_config=NS(moe_backend="aiter"),
            kv_transfer_config=None,
        )
        self.assertTrue(admitted(worker, cfg))
        p.tensor_parallel_size, p.data_parallel_size = 2, 2
        self.assertTrue(admitted(worker, cfg))
        for obj, key, value in [
            (worker, "multi_processor_count", 72),
            (worker, "gcnArchName", "gfx936"),
            (p, "tensor_parallel_size", 4),
            (p, "enable_expert_parallel", True),
            (p, "enable_eplb", True),
            (p, "enable_elastic_ep", True),
            (p, "prefill_context_parallel_size", 2),
            (cfg, "speculative_config", None),
            (cfg, "kv_transfer_config", NS(kv_role="kv_producer")),
            (cfg.kernel_config, "moe_backend", "deep_gemm"),
        ]:
            before = getattr(obj, key)
            setattr(obj, key, value)
            self.assertFalse(admitted(worker, cfg), key)
            setattr(obj, key, before)
