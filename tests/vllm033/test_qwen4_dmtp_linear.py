# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import torch


def test_dmtp_preserves_hc_streams_without_aiter(monkeypatch):
    import vllm.config
    from hcu_vllm_das import qwen4_dmtp
    from vllm.model_executor.layers import linear
    from vllm.model_executor.models import qwen3_dflash2 as model
    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator
    from vllm.v1.worker.gpu.spec_decode.mtp import speculator as mtp

    def project(layer, x, bias):
        # Like the Triton INT8 kernel, this projection requires a matrix.
        assert x.shape == (12, 8)
        return x[:, :5].contiguous()

    class Linear:
        quant_method = NS(apply=project)
        bias = None
        skip_bias_add = gather_output = return_bias = False

        def forward(self, x):
            return self.quant_method.apply(self, x, None)

    class Draft:
        num_speculative_steps = 3
        max_num_reqs = top_k = 1
        hidden_size = 8
        dtype = torch.float32

        def __init__(self, config, device):
            pass

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setattr(linear, "ColumnParallelLinear", Linear)
    monkeypatch.setattr(model, "_hcu_qwen4_dmtp_patched", False, raising=False)
    monkeypatch.setattr(model, "DFlash2Qwen3ForCausalLM", Draft)
    monkeypatch.setattr(model, "EntryClass", Draft, raising=False)
    monkeypatch.setattr(speculator, "DFlash2Speculator", Draft)
    monkeypatch.setattr(speculator, "CandidateSampler", lambda *args: None)
    monkeypatch.setattr(vllm.config, "SpeculativeConfig", NS)
    monkeypatch.setattr(mtp, "MTPSpeculator", lambda *args: NS(sample_draft=None))
    qwen4_dmtp._patch_dflash2_model_and_speculator()

    draft = NS(hf_config=NS(dflash_config={}))
    cfg = NS(
        speculative_config=NS(draft_model_config=draft),
        kv_transfer_config=None,
        model_config=None,
        parallel_config=None,
    )
    original = Linear.forward
    speculator.DFlash2Speculator(cfg, "cpu")
    assert Linear.forward is original

    draft.hf_config.dflash_config.update(use_hc=True, mtp_prefix=True)
    speculator.DFlash2Speculator(cfg, "cpu")
    x = torch.arange(3 * 4 * 8).view(3, 4, 8)
    torch.testing.assert_close(Linear().forward(x), x[..., :5])
    patched = Linear.forward
    speculator.DFlash2Speculator(cfg, "cpu")
    assert Linear.forward is patched
    matrix = x.flatten(0, 1)
    torch.testing.assert_close(Linear().forward(matrix), matrix[:, :5])
