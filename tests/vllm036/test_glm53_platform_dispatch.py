"""Production dispatch and Core checkpoint reload storage contracts; CPU only."""
from types import SimpleNamespace as NS
import pytest
import torch
from hcu_vllm_das import glm53_fp8_moe as owner

@pytest.mark.parametrize('family,quant', [('glm_moe_dsa',None),('deepseek_mtp',None),('glm_moe_dsa','other')])
def test_unadmitted_configs_use_core_platform_entry(monkeypatch,family,quant):
    import vllm.models.deepseek_v32 as core
    cfg=NS(model_config=NS(hf_config=NS(model_type=family),quantization=quant),
           speculative_config=NS(target_model_config=NS(hf_config=NS(model_type='deepseek_v32'))),
           kernel_config=NS(moe_backend='aiter'))
    calls=[]
    sentinel=object()
    def stock(**kw):
        calls.append(kw)
        return sentinel
    monkeypatch.setattr(core,'GlmMoeDsaForCausalLM',stock)
    monkeypatch.setattr(core,'DeepseekV32MTP',stock)
    for cls in (owner.Glm53ForCausalLM,owner.Glm53MTP):
        assert cls(vllm_config=cfg,prefix='original') is sentinel
    assert calls==[dict(vllm_config=cfg,prefix='original')]*2

def test_admitted_config_keeps_specialized_owner(monkeypatch):
    cfg=object()
    monkeypatch.setattr(owner,'local_config',lambda _:object())
    assert isinstance(owner.Glm53ForCausalLM.__new__(owner.Glm53ForCausalLM,vllm_config=cfg),owner.Glm53ForCausalLM)
    assert isinstance(owner.Glm53MTP.__new__(owner.Glm53MTP,vllm_config=cfg),owner.Glm53MTP)


def test_local_sparse_owns_short_prefill_and_keeps_other_backends(monkeypatch):
    from hcu_vllm_das.models.glm_loop.hcu import local_sparse as local
    from vllm.models.deepseek_v32.amd import rocm
    class Layer:
        attn_backend = local.ROCMAiterMLASparseBackend
        kv_cache_dtype = "auto"
        topk_indices_buffer = torch.tensor([[1], [3], [-1]], dtype=torch.int32)

    monkeypatch.setattr(rocm, "DeepseekV32MLAAttention", Layer)
    provider = object()
    monkeypatch.setattr(local, "local_sparse_provider", lambda config, *, core_pcp: provider if core_pcp else None)
    layer, other = Layer(), Layer()
    other.attn_backend = object
    model = NS(modules=lambda: [layer, other])
    cfg = NS(attention_config=NS(hisparse_config=object()))
    local.bind_sparse_reader(model, cfg)
    assert layer.attn_backend is local.ROCMAiterMLASparseBackend
    cfg.attention_config.hisparse_config = None
    local.bind_sparse_reader(model, cfg)
    assert other.attn_backend is object
    assert layer.attn_backend.get_builder_cls() is local.LocalMetadata
    builder = object.__new__(local.LocalMetadata)
    assert builder._prefill_route(1, 1, None, None, use_shardq=False) is local.SparseMLAPrefillRoute.SPARSE_MQA
    seen = []
    def attend(*args):
        seen.append(args)
        return "out", None
    monkeypatch.setattr(local, "local_attention", attend)
    meta = NS(num_actual_tokens=2)
    assert layer._forward_sparse_mqa("q", "cache", meta) == "out"
    assert seen[0][:3] == (provider, "q", "cache")
    assert seen[0][3].tolist() == [[1], [3]]
    assert seen[0][4:] == (meta, layer, layer)


@pytest.mark.parametrize("layers", [0, 1, 78])
def test_flashmla_does_not_probe_per_tensor_reader(monkeypatch, layers):
    from hcu_vllm_das.models.glm_loop.hcu import local_sparse as local
    from vllm.models.deepseek_v32.amd import rocm

    class Layer:
        attn_backend = object()
        kv_cache_dtype = "fp8_ds_mla"

    monkeypatch.setattr(rocm, "DeepseekV32MLAAttention", Layer)
    monkeypatch.setattr(local, "local_sparse_provider",
                        lambda *a, **kw: pytest.fail("packed KV entered per-tensor fallback"))
    local.bind_sparse_reader(NS(modules=lambda: (Layer() for _ in range(layers))),
                             NS(attention_config=NS(hisparse_config=None)))


def test_pcp_reader_requires_core_writer_and_no_decode_shards(monkeypatch):
    import sys
    from hcu_vllm_das.models.glm_loop.hcu import local_sparse as local

    cfg = NS(cache_config=NS(cache_dtype="auto"),
             parallel_config=NS(prefill_context_parallel_size=8, decode_context_parallel_size=1))
    monkeypatch.setattr(local, "optional_custom_ops_allowed", lambda: True)
    monkeypatch.setitem(sys.modules, "aiter", NS())
    provider = object()
    monkeypatch.setitem(sys.modules, "flash_mla.flash_mla_interface", NS(flash_mla_sparse_fwd=provider))
    with pytest.raises(ValueError, match="PCP1"):
        local.local_sparse_provider(cfg)
    assert local.local_sparse_provider(cfg, core_pcp=True) is provider
    cfg.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="DCP1"):
        local.local_sparse_provider(cfg, core_pcp=True)
