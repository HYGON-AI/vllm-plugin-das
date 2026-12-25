# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.glm_pd_profile import pd_role


@pytest.mark.parametrize("pcp,dp,role", [(8, 1, "kv_producer"), (1, 8, "kv_consumer")])
def test_glm_pd_admission(pcp, dp, role, monkeypatch):
    import torch

    pc = NS(prefill_context_parallel_size=pcp, data_parallel_size=dp,
            tensor_parallel_size=1, pipeline_parallel_size=1, decode_context_parallel_size=1,
            enable_expert_parallel=True, all2all_backend="deepep_low_latency")
    text = NS(model_type="glm5_next_text", index_kpool=4, n_routed_experts=288,
              kv_lora_rank=512, qk_rope_head_dim=0)
    model = NS(hf_text_config=text, dtype=torch.bfloat16,
               quantization="hcu_glm5next_pd_channel_fp8", enforce_eager=pcp == 8)
    transfer = NS(kv_role=role, kv_connector="MooncakeConnector")
    cfg = NS(attention_config=NS(hisparse_config=None), model_config=model,
             parallel_config=pc, kv_transfer_config=transfer,
             kernel_config=NS(moe_backend="deep_gemm"), cache_config=NS(cache_dtype="fp8_ds_mla"))
    assert pd_role(cfg) == role
    for obj, key, value in [(model, "dtype", torch.float16), (text, "n_routed_experts", 256),
                            (cfg.attention_config, "hisparse_config", {}),
                            (pc, "tensor_parallel_size", 2), (pc, "enable_expert_parallel", False),
                            (pc, "data_parallel_size", 4), (transfer, "kv_role", "kv_both"),
                            (model, "quantization", "compressed-tensors"), (text, "index_kpool", 1),
                            (cfg.cache_config, "cache_dtype", "auto"), (cfg, "kv_transfer_config", None)]:
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            assert pd_role(cfg) is None


def test_other_workers_do_not_install_pd_hooks():
    from hcu_vllm_das.glm5next_kpool_activation import _pd_applies
    assert not _pd_applies(NS(load_dummy_weights=True))
    assert not _pd_applies(NS(load_dummy_weights=False, vllm_config=NS()))


@pytest.mark.parametrize("count", [0, 3])
def test_nope_preserves_empty_rope_width(monkeypatch, count):
    import torch
    from hcu_vllm_das import glm_state

    kv = torch.zeros(count, 512)
    pe = torch.empty(count, 1, 0)
    slots = torch.arange(count * 8)

    def gather(values, slot_mapping, decode, shard):
        assert len(values) == 1 and values[0] is kv and shard
        return (kv.repeat(8, 1),), slots

    monkeypatch.setattr(glm_state, "_gather_prefill_cache_inputs", gather)
    full, pos, mapping = glm_state.gather_latent(kv, pe, slots, 0, True, True)
    assert full.shape == (count * 8, 512)
    assert pos.shape == (count * 8, 1, 0)
    assert mapping is slots


@pytest.mark.parametrize("mode", ["target", "mtp", "missing", "empty"])
def test_pcp_indexer_restores_then_localizes(monkeypatch, mode):
    import torch
    from hcu_vllm_das import glm_state as state

    class Index:
        def forward(self, hidden, qr, positions, rotary):
            return (hidden + qr + positions[:, None]).long()

    class Kda:
        def forward(self, hidden, positions):
            return hidden

    monkeypatch.setattr(state, "Indexer", Index)
    monkeypatch.setattr(state, "Glm5NextLinearAttention", Kda)
    monkeypatch.setattr(state, "MambaHybridModelState", NS)
    monkeypatch.setattr(state, "backend", lambda base: base)
    kda = Kda()
    kda.get_attn_backend = lambda: None
    idx = Index()
    idx.topk_indices_buffer = torch.zeros(2, 1, dtype=torch.long)
    target = NS(modules=lambda: [kda, idx] if mode == "target" else [kda])
    draft = NS(modules=lambda: [idx] if mode == "mtp" else [])
    if mode in ("target", "missing"):
        draft = None
    local = object()
    batch = NS(positions=torch.arange(4), idx_mapping=None, num_reqs_after_padding=1, num_tokens=4)
    manager = NS(pcp_world_size=8, _local_batch=local, global_batch=batch,
                 _local_gather_idx=torch.tensor([0, 3]), draft_prefill_batch=local,
                 restore_hidden_states=lambda x: x.repeat(2, 1),
                 _global_batch_slot_mappings=torch.arange(4)[None],
                 _block_tables=NS(gather_block_tables=lambda *a, **kw: None))
    model_state = NS(prepare_attn=lambda *a, **kw: {}, preprocess_state=None)
    runner = NS(pcp_manager=manager, model_state=model_state, get_model=lambda: target,
                get_draft_model=lambda: draft, req_states=NS(num_computed_tokens=NS(gpu=None)))
    runner.vllm_config = NS(speculative_config=None if mode == "target" else NS(method="mtp"))
    if mode in ("missing", "empty"):
        original = model_state.prepare_attn
        with pytest.raises(RuntimeError, match="Expected GLM MTP" if mode == "missing" else "No draft indexer"):
            state.install(runner)
        assert model_state.prepare_attn is original
        return
    state.install(runner)
    state.install(runner)
    model_state.prepare_attn(local, None, None, None, [], None)
    x = torch.tensor([[2], [4]])
    assert idx.forward(x, x, torch.arange(2), None).tolist() == [[4], [11]]
    manager.draft_prefill_batch = None
    expected = [[4], [9]] if mode == "mtp" else [[4], [11]]
    assert idx.forward(x, x, torch.arange(2), None).tolist() == expected


@pytest.mark.parametrize("failure", ["coverage", "mla", "forward", "owner"])
def test_pcp_install_failure_is_retryable(monkeypatch, failure):
    from hcu_vllm_das import glm_state as state

    class Kda:
        def forward(self, hidden, positions):
            return hidden

        def get_attn_backend(self):
            return None

    class Index:
        def forward(self, *args):
            return args

        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "forward" and fault == "forward":
                raise RuntimeError("forward assignment failed")

    class MLA:
        use_pcp = True

        def update_kv_cache(self):
            pass

    class Runner(NS):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "_glm_pcp_owner" and fault == "owner":
                raise RuntimeError("owner assignment failed")

    monkeypatch.setattr(state, "MambaHybridModelState", NS)
    monkeypatch.setattr(state, "Glm5NextLinearAttention", Kda)
    monkeypatch.setattr(state, "Indexer", Index)
    monkeypatch.setattr(state, "MLAAttention", MLA)
    monkeypatch.setattr(state, "backend", lambda base: base)
    fault = failure
    kda, idx = Kda(), Index()
    layers = [kda, idx]
    if fault == "coverage":
        layers.pop()
    if fault == "mla":
        mla = MLA()
        mla.update_kv_cache = kda.forward
        layers.append(mla)
    model = NS(modules=lambda: layers)
    hooks = NS(prepare_attn=object(), preprocess_state=None)
    runner = Runner(pcp_manager=NS(pcp_world_size=8), model_state=hooks,
                    get_model=lambda: model, get_draft_model=lambda: None)
    before = vars(hooks).copy()
    with pytest.raises(RuntimeError, match={
        "coverage": "Incomplete GLM PCP", "mla": "Unexpected PCP MLA",
        "forward": "forward assignment failed", "owner": "owner assignment failed",
    }[fault]):
        state.install(runner)
    assert vars(hooks) == before
    assert not vars(kda) and not vars(idx)
    assert not hasattr(runner, "_glm_pcp_owner")

    fault = None
    layers[:] = [kda, idx]
    state.install(runner)
    first = (hooks.prepare_attn, hooks.preprocess_state, kda.forward, idx.forward)
    state.install(runner)
    assert runner._glm_pcp_owner is model
    assert first == (hooks.prepare_attn, hooks.preprocess_state, kda.forward, idx.forward)
