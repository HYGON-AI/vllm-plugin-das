# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def matrix_linear(monkeypatch):
    from vllm.model_executor.kernels.linear.scaled_mm import triton

    class Kernel:
        pass

    class Linear(torch.nn.Linear):
        return_bias = False
        output_size = 5

        def __init__(self):
            super().__init__(8, 5, bias=False)
            self.scheme = NS(kernel=Kernel())

        def forward(self, input_):
            # The v0.33 Triton INT8 projection expects a matrix.
            assert input_.ndim == 2 and input_.shape[0] > 0
            return super().forward(input_)

    monkeypatch.setattr(triton, "TritonInt8ScaledMMLinearKernel", Kernel)
    return Linear


@pytest.mark.parametrize("tokens", [0, 1, 3, 4])
def test_mtp_preserves_hc_streams(matrix_linear, tokens):
    from hcu_vllm_das.qwen4_dmtp import _adapt_mtp_fc_hidden

    layer = matrix_linear()
    model = NS(fc_hidden=layer)
    _adapt_mtp_fc_hidden(model)
    patched = layer.forward
    _adapt_mtp_fc_hidden(model)
    assert layer.forward is patched

    x = torch.randn(4, tokens, 8).transpose(0, 1)
    expected = torch.nn.functional.linear(x, layer.weight)
    torch.testing.assert_close(layer(x), expected)
    if tokens:
        torch.testing.assert_close(layer(x.flatten(0, 1)), expected.flatten(0, 1))


def test_mtp_compiled_dynamic_tokens(matrix_linear):
    from hcu_vllm_das.qwen4_dmtp import _adapt_mtp_fc_hidden

    layer = matrix_linear()
    _adapt_mtp_fc_hidden(NS(fc_hidden=layer))
    compiled = torch.compile(layer, backend="eager", fullgraph=True, dynamic=True)
    for tokens in (3, 7, 0):
        x = torch.randn(tokens, 4, 8)
        expected = torch.nn.functional.linear(x, layer.weight)
        torch.testing.assert_close(compiled(x), expected)


def test_skip_other_kernels_and_existing_adapter(matrix_linear, monkeypatch):
    from hcu_vllm_das.qwen4_dmtp import _adapt_mtp_fc_hidden

    _adapt_mtp_fc_hidden(NS())
    layer = matrix_linear()
    layer.scheme.kernel = object()
    _adapt_mtp_fc_hidden(NS(fc_hidden=layer))
    assert "forward" not in vars(layer)

    monkeypatch.setattr(matrix_linear.forward, "_hcu_3d_flattened", True, raising=False)
    layer = matrix_linear()
    _adapt_mtp_fc_hidden(NS(fc_hidden=layer))
    assert "forward" not in vars(layer)


def test_dmtp_adapts_only_loaded_mtp_projection(monkeypatch, matrix_linear):
    import vllm.config
    from hcu_vllm_das import qwen4_dmtp
    from vllm.model_executor.layers import linear
    from vllm.model_executor.models import qwen3_dflash2 as model
    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator
    from vllm.v1.worker.gpu.spec_decode.mtp import speculator as mtp

    class Draft:
        num_speculative_steps = 3
        max_num_reqs = top_k = 1
        hidden_size = 8
        dtype = torch.float32

        def __init__(self, config, device):
            pass

        def load_model(self, target_model):
            self.draft_attn_layer_names = set()
            self.model = NS(model=NS(layers=[]))

    class MTP(Draft):
        sample_draft = None

        def load_model(self, target_model):
            self.draft_attn_layer_names = set()
            self.model = NS(model=NS(fc_hidden=matrix_linear()))

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setattr(linear, "ColumnParallelLinear", matrix_linear)
    monkeypatch.setattr(model, "_hcu_qwen4_dmtp_patched", False, raising=False)
    monkeypatch.setattr(model, "DFlash2Qwen3ForCausalLM", Draft)
    monkeypatch.setattr(model, "EntryClass", Draft, raising=False)
    monkeypatch.setattr(speculator, "DFlash2Speculator", Draft)
    monkeypatch.setattr(speculator, "CandidateSampler", lambda *args: None)
    monkeypatch.setattr(vllm.config, "SpeculativeConfig", NS)
    monkeypatch.setattr(mtp, "MTPSpeculator", MTP)
    qwen4_dmtp._patch_dflash2_model_and_speculator()

    draft = NS(hf_config=NS(dflash_config={}))
    cfg = NS(
        speculative_config=NS(draft_model_config=draft),
        kv_transfer_config=None,
        model_config=None,
        parallel_config=None,
    )
    original = matrix_linear.forward
    speculator.DFlash2Speculator(cfg, "cpu")
    assert matrix_linear.forward is original

    draft.hf_config.dflash_config.update(use_hc=True, mtp_prefix=True)
    dmtp = speculator.DFlash2Speculator(cfg, "cpu")
    assert matrix_linear.forward is original
    dmtp.load_model(NS(model=NS(_mtp_hidden_buffer=object())))
    assert matrix_linear.forward is original
    layer = dmtp.mtp_helper.model.model.fc_hidden
    x = torch.randn(3, 4, 8)
    torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, layer.weight))
