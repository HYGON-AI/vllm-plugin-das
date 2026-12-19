# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das import qwen4_aux as aux


def spec(method, source):
    return NS(
        method=method,
        target_model_config=NS(hf_config=NS(model_type="qwen4_exp"), hf_overrides={}),
        draft_model_config=NS(hf_config=NS(aux_hidden_state=source)),
    )


@pytest.mark.parametrize("method", ["dflash", "dspark", "extract_hidden_states"])
@pytest.mark.parametrize("source", ["hc_mean", "hc_mix", None, "", "bogus"])
def test_tap(method, source):
    cfg = spec(method, source)
    if source in ("hc_mean", "hc_mix"):
        assert aux._source(cfg) == source
    else:
        with pytest.raises(ValueError, match="aux_hidden_state"):
            aux._source(cfg)


@pytest.fixture
def patched(monkeypatch):
    import vllm.platforms
    from vllm.config.speculative import SpeculativeConfig
    from vllm.model_executor.models.config import (
        Qwen4ExpForConditionalGenerationConfig as Config,
    )

    platform = NS(is_rocm=lambda: True, device_name="hcu")
    monkeypatch.setattr(vllm.platforms, "current_platform", platform)
    calls = []

    def verify(config):
        calls.append(config.speculative_config)
        if getattr(config, "reject", False):
            raise ValueError("Core PLE check")

    monkeypatch.setattr(Config, "verify_and_update_config", staticmethod(verify))
    monkeypatch.setattr(SpeculativeConfig, "compute_hash", lambda _: "original")
    aux._install_config()
    aux._install_config()
    return (
        Config.verify_and_update_config,
        SpeculativeConfig.compute_hash,
        calls,
        platform,
    )


def test_scoped_overrides_and_cache_key(patched):
    verify, compute, calls, platform = patched
    cfg = spec("dspark", None)
    cfg.target_model_config.hf_overrides = {
        "text_config": {"aux_hidden_state": "hc_mix", "num_hidden_layers": 40},
        "max_position_embeddings": 256,
    }
    engine = NS(speculative_config=cfg, parallel_config=NS(pipeline_parallel_size=1))
    verify(engine)
    assert calls == [None] and engine.speculative_config is cfg
    assert vars(cfg.draft_model_config.hf_config) == {"aux_hidden_state": "hc_mix"}
    before = compute(cfg)
    cfg.target_model_config.hf_overrides["aux_hidden_state"] = "hc_mean"
    verify(engine)
    assert compute(cfg) != before
    before = compute(cfg)
    cfg.draft_model_config.hf_config.dspark_target_layer_ids = [1, 2]
    assert compute(cfg) != before
    cfg.target_model_config.hf_config.model_type = "other"
    assert compute(cfg) == "original"
    engine.reject = True
    with pytest.raises(ValueError, match="Core PLE"):
        verify(engine)
    assert engine.speculative_config is cfg
    engine.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="PP=1"):
        verify(engine)
    engine.reject = False
    platform.device_name = "cpu"
    verify(engine)
    assert calls[-1] is cfg


@pytest.mark.parametrize("method", ["mtp", "ngram", "ngram_gpu", "eagle"])
def test_other_methods_use_core(patched, method):
    verify, compute, calls, _ = patched
    cfg = spec(method, None)
    verify(NS(speculative_config=cfg))
    assert calls == [cfg]
    assert compute(cfg) == "original"


class Mixer:
    def combine(self, x, y, inj):
        return x + torch.cat((y, 2 * y), dim=-1)

    def mix(self, x):
        a, b = x.chunk(2, dim=-1)
        return x, 2 * a + b, 1

    def combine_and_mix(self, x, y, inj):
        return self.mix(self.combine(x, y, inj))


class Layer:
    use_hc_sequence_parallel = use_sequence_parallel = False
    layer_type = "linear_attention"
    attn_hyper_connection = mlp_hyper_connection = Mixer()

    def ple(self, x, *args):
        return x + 1

    def linear_attn(self, hidden_states):
        self.seen = hidden_states
        return torch.ones_like(hidden_states)

    def mlp(self, x):
        return torch.ones_like(x)

    def __call__(self, **kwargs):
        from vllm.models.qwen4_exp.amd.model import Qwen4ExpDecoderLayer

        return Qwen4ExpDecoderLayer.forward(self, **kwargs)


@pytest.mark.parametrize("source", ["hc_mean", "hc_mix"])
def test_capture_matches_decoder_and_final_boundary(source):
    layers = [Layer(), Layer()]
    layers[1].ple = None
    model = NS(
        layers=layers,
        _hcu_aux_source=source,
        _aux_hidden_state_layers=(0, 1, 2),
        use_hc_sequence_parallel=False,
        config=NS(hc_count=2, hidden_size=1),
        hyper_connection_mixer=Mixer(),
    )
    x = torch.tensor([[1.0], [2.0]])
    ids = torch.arange(2)
    out, taps = aux._forward(
        model,
        ids,
        ids,
        inputs_embeds=x,
        query_start_loc=ids,
        ngram_context=ids,
        deepstack_input_embeds={"deepstack_input_embeds_0": x},
    )
    # Input (x,x); PLE +1; two residuals +(2,4) per layer; deepstack +x.
    torch.testing.assert_close(out, 6 * x + 19)
    if source == "hc_mean":
        expected = [x, 2 * x + 4, 2 * x + 7]
    else:
        expected = [3 * x + 3, 6 * x + 11, out]
        torch.testing.assert_close(taps[:2], [layer.seen for layer in layers])
    torch.testing.assert_close(taps, expected)
    with pytest.raises(ValueError, match="boundaries"):
        aux._set_layers(NS(model=model), (3,))


def test_sequence_parallel_gathers_selected_taps_once(monkeypatch):
    from vllm.models.qwen4_exp.amd import model as core

    calls = []
    monkeypatch.setattr(core, "sp_shard", lambda x: x[:2])

    def gather(x):
        calls.append(tuple(x.shape))
        return torch.cat([x, x + 10], dim=0)

    monkeypatch.setattr(core, "sp_all_gather", gather)
    model = NS(
        layers=[Layer()],
        _hcu_aux_source="hc_mean",
        _aux_hidden_state_layers=(1, 0),
        use_hc_sequence_parallel=True,
        config=NS(hc_count=2, hidden_size=1),
        hyper_connection_mixer=Mixer(),
    )
    ids = torch.arange(3)
    out, taps = aux._forward(
        model,
        ids,
        ids,
        inputs_embeds=ids.float()[:, None],
        query_start_loc=ids,
        ngram_context=ids,
    )
    assert calls == [(2, 3)]
    assert out.is_contiguous()
    assert out.flatten().tolist() == [11, 14, 21]
    assert taps[0].flatten().tolist() == [4, 5, 14]
    assert taps[1].flatten().tolist() == [0, 1, 10]


def test_dflash_target_layer_offset():
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
        get_eagle3_aux_layers_from_config,
    )

    cfg = spec("dflash", "hc_mix")
    cfg.draft_model_config.hf_config.dflash_config = {
        "target_layer_ids": [19, 23, 27, 31, 35]
    }
    assert get_eagle3_aux_layers_from_config(cfg) == (20, 24, 28, 32, 36)


@pytest.mark.parametrize(
    "method, arch, options, enabled, master, layout, expected",
    [
        ("dflash", "gfx936", None, "flash_attn", "1", True, True),
        ("mtp", "gfx936", None, "flash_attn", "1", True, False),
        ("dflash", "gfx938", None, "flash_attn", "1", True, False),
        ("dflash", "gfx936", {}, "flash_attn", "1", True, False),
        ("dflash", "gfx936", None, "0", "1", True, False),
        ("dflash", "gfx936", None, "flash_attn", "0", True, False),
        ("dflash", "gfx936", None, "flash_attn", "1", False, False),
    ],
)
def test_dflash_e5m2_prepare(
    monkeypatch, method, arch, options, enabled, master, layout, expected
):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_PREPARE", enabled)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    wrapper = NS(qsa_prepare_fp8_func=torch.clone)
    interface = NS(flash_attn_cuda=NS(qsa_prepare_fp8=torch.clone))
    packages = {"flash_attn": wrapper, "flash_attn.flash_attn_interface": interface}
    monkeypatch.setattr(provider, "import_module", packages.__getitem__)
    config = NS(speculative_config=NS(method=method))
    attention = NS(use_fused_qsa_prepare=layout)
    actual = provider._dflash_prepare(config, attention, arch, options)
    assert actual is (torch.clone if expected else None)


@pytest.mark.parametrize("missing", ["wrapper", "native"])
def test_dflash_prepare_rejects_callable_stub(monkeypatch, missing):
    from hcu_adapter._base import Missing
    from hcu_vllm_das.attention import qwen4_qsa as provider

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("VLLM_HCU_QSA_FUSED_PREPARE", raising=False)
    stub = object.__new__(Missing)
    wrapper = NS(qsa_prepare_fp8_func=stub if missing == "wrapper" else torch.clone)
    native = NS(qsa_prepare_fp8=stub if missing == "native" else torch.clone)
    packages = {
        "flash_attn": wrapper,
        "flash_attn.flash_attn_interface": NS(flash_attn_cuda=native),
    }
    monkeypatch.setattr(provider, "import_module", packages.__getitem__)
    with pytest.raises(RuntimeError, match="qsa_prepare_fp8"):
        provider._dflash_prepare(
            NS(speculative_config=NS(method="dflash")),
            NS(use_fused_qsa_prepare=True),
            "gfx936",
            None,
        )
