"""Real CPU vocabulary loading on owner and missing pipeline stages."""
import json
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.models import v41_pcp as models
from hcu_vllm_das.quantization import v41_fp8_projections as projections
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.utils import PPMissingLayer


@pytest.fixture(autouse=True)
def cpu_parameter_identity(monkeypatch):
    import vllm.model_executor.parameter as parameters

    # Supply group identity only. Parameter classes, binding, native mapper,
    # AutoWeightsLoader and the vocabulary parameter loader are not doubled.
    monkeypatch.setattr(parameters, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameters, "get_tensor_model_parallel_world_size", lambda: 1)
    assert not torch.cuda.is_initialized()
    yield
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("last_rank", [False, True])
@pytest.mark.parametrize("serialized", [False, True])
def test_target_constructor_and_native_loader_handle_each_pipeline_stage(
        tmp_path, monkeypatch, last_rank, serialized):
    head = (ParallelLMHead(8, 4, params_dtype=torch.bfloat16,
                           padding_size=1, disable_tp=True)
            if last_rank else PPMissingLayer())
    original_method = getattr(head, "quant_method", None)
    keys = {"head.weight": "weights.safetensors"}
    if serialized:
        keys["head.weight_scale_inv"] = "weights.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": keys}))
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        model_config=SimpleNamespace(model=str(tmp_path)), additional_config={},
        quant_config=projections.HcuDSV41ChannelFP8Config.__new__(
            projections.HcuDSV41ChannelFP8Config))

    def construct_native_tree(instance, **kwargs):
        torch.nn.Module.__init__(instance)
        instance.language_model = torch.nn.Module()
        instance.language_model.model = torch.nn.Module()
        instance.language_model.model.layers = torch.nn.ModuleList()
        instance.language_model.lm_head = head
        # Use Core's actual VL mapper, as the real native constructor does.
        instance.hf_to_vllm_mapper = models.native_vl._make_deepseek_v4_vl_weights_mapper(
            "fp8", "weight_scale_inv")

    # Avoid allocating a complete model while keeping this PR's constructor,
    # checkpoint detection, binding and complete native loading path real.
    monkeypatch.setattr(models.native_vl.DeepseekV41ForCausalLM, "__init__",
                        construct_native_tree)
    monkeypatch.setattr(models, "_adapter_module", lambda _: SimpleNamespace(
        applicable=lambda _: False))
    monkeypatch.setattr(models, "check_native_contract", lambda: None)
    monkeypatch.setattr(models, "validate_config", lambda _: False)
    monkeypatch.setattr(models, "use_host_target", lambda _: False)
    monkeypatch.setattr("hcu_vllm_das.v41_pcp_activation.check_health", lambda: None)
    monkeypatch.setattr("hcu_vllm_das.dspark_ll.install_model_entry_reset", lambda *a: None)
    outer = models.HcuV41PcpForCausalLM(vllm_config=cfg)

    assert outer.language_model.lm_head is head
    assert outer._hcu_fp8_lm_head is (last_rank and serialized)
    dtype = torch.float8_e4m3fn if serialized else torch.bfloat16
    weight = torch.arange(32, dtype=torch.float32).reshape(8, 4).to(dtype)
    scale = torch.arange(1, 9, dtype=torch.float32).reshape(8, 1)
    checkpoint = [("head.weight", weight)]
    if serialized:
        checkpoint.append(("head.weight_scale_inv", scale))
    loaded = outer.load_weights(iter(checkpoint))
    if not last_rank:
        assert loaded == set()
        assert list(head.parameters()) == []
        assert not hasattr(head, "quant_method")
    else:
        expected = {"language_model.lm_head.weight"}
        if serialized:
            expected.add("language_model.lm_head.weight_scale_inv")
            assert isinstance(head.quant_method, projections.ChannelFP8ProjectionMethod)
            assert torch.equal(head.weight.view(torch.uint8), weight.view(torch.uint8))
            assert torch.equal(head.weight_scale_inv, scale)
        else:
            assert head.quant_method is original_method
            assert not hasattr(head, "weight_scale_inv")
            assert torch.equal(head.weight, weight)
        assert loaded == expected


@pytest.mark.parametrize("serialized", [False, True])
def test_missing_head_is_not_bound_or_modified(serialized):
    head = PPMissingLayer()
    keys = frozenset({"head.weight_scale_inv"}) if serialized else frozenset()
    assert not projections.bind_vocab_head(head, keys, "head")
    assert list(head.parameters()) == []
    assert not hasattr(head, "quant_method")
