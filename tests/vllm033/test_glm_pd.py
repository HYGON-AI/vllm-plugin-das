# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.glm_pd_profile import pd_role


@pytest.mark.parametrize("pcp,dp,role", [(8, 1, "kv_producer"), (1, 8, "kv_consumer")])
def test_glm_pd_admission(pcp, dp, role, monkeypatch):
    pc = NS(prefill_context_parallel_size=pcp, data_parallel_size=dp,
            tensor_parallel_size=1, pipeline_parallel_size=1, decode_context_parallel_size=1,
            enable_expert_parallel=True, all2all_backend="deepep_low_latency")
    text = NS(model_type="glm5_next_text", index_kpool=4, kv_lora_rank=512, qk_rope_head_dim=0)
    model = NS(hf_text_config=text, quantization="hcu_glm5next_pd_channel_fp8", enforce_eager=pcp == 8)
    transfer = NS(kv_role=role, kv_connector="MooncakeConnector")
    cfg = NS(model_config=model, parallel_config=pc, kv_transfer_config=transfer,
             kernel_config=NS(moe_backend="deep_gemm"), cache_config=NS(cache_dtype="fp8_ds_mla"))
    assert pd_role(cfg) == role
    for obj, key, value in [(pc, "tensor_parallel_size", 2), (pc, "enable_expert_parallel", False),
                            (pc, "data_parallel_size", 4), (transfer, "kv_role", "kv_both"),
                            (model, "quantization", "compressed-tensors"), (text, "index_kpool", 1),
                            (cfg.cache_config, "cache_dtype", "auto"), (cfg, "kv_transfer_config", None)]:
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            assert pd_role(cfg) is None
