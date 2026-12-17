# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as Obj

import numpy as np
import pytest
import torch

from vllm_hcu.v1 import last_query as mod


@pytest.fixture()
def setup():
    runner = Obj(
        model_config=Obj(
            runner_type="generate",
            hf_config=Obj(architectures=["Qwen3_5MoeForConditionalGeneration"]),
            hf_text_config=Obj(num_hidden_layers=40, layer_types=["full_attention"] * 40),
        ),
        parallel_config=Obj(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
        ),
        vllm_config=Obj(kv_transfer_config=None),
        prompt_logprobs_worker=Obj(uses_prompt_logprobs=np.array([False, True, False])),
        speculative_config=None, speculator=None, pooling_runner=None,
        lora_config=None, routed_experts_capturer=None, ubatch_runner=None,
        use_aux_hidden_state_outputs=False,
    )
    batch = Obj(
        num_tokens=5001, num_reqs=2, num_reqs_after_padding=2, has_prefill=True,
        num_draft_tokens=0, num_draft_tokens_per_req=None,
        logits_indices=torch.tensor([0, 5000]), cu_num_logits_np=np.arange(3),
        idx_mapping_np=np.array([2, 0]), query_start_loc_np=np.array([0, 1, 5001]),
        query_start_loc=torch.tensor([0, 1, 5001], dtype=torch.int32),
    )
    return runner, batch


@pytest.mark.parametrize("field,value", [
    ("runner.speculative_config", object()), ("runner.speculator", object()),
    ("runner.pooling_runner", object()), ("runner.lora_config", object()),
    ("runner.routed_experts_capturer", object()), ("runner.ubatch_runner", object()),
    ("runner.use_aux_hidden_state_outputs", True),
    ("runner.prompt_logprobs_worker", None), ("batch.idx_mapping_np", [0, 1]),
    ("batch.num_draft_tokens", 1), ("batch.num_reqs_after_padding", 4),
    ("batch.num_tokens", 32), ("batch.has_prefill", False),
    ("batch.cu_num_logits_np", [0, 2, 2]), ("batch.query_start_loc_np", [0, 0, 5001]),
    ("batch.logits_indices", torch.tensor([5000])),
    ("parallel.pipeline_parallel_size", 2), ("parallel.tensor_parallel_size", 2),
    ("parallel.decode_context_parallel_size", 2), ("parallel.data_parallel_size", 2),
    ("parallel.prefill_context_parallel_size", 2), ("config.kv_transfer_config", object()),
    ("model.runner_type", "pooling"), ("text.num_hidden_layers", 41),
    ("text.layer_types", ["linear_attention"] * 40),
])
def test_fail_closed(setup, field, value):
    r, b = setup
    group, key = field.split(".")
    with mod.step_scope():
        mod.bind_batch(r, b)
        assert mod._PLAN.get()[1] == (0, 1, 5001)
        setattr(dict(runner=r, batch=b, parallel=r.parallel_config,
                     config=r.vllm_config, model=r.model_config,
                     text=r.model_config.hf_text_config)[group], key, value)
        mod.bind_batch(r, b)
        assert mod._PLAN.get() is None


def test_scope(setup):
    with pytest.raises(ValueError), mod.step_scope():
        mod.bind_batch(*setup)
        assert mod._PLAN.get() is not None
        with mod.step_scope():
            assert mod._PLAN.get() is None
        assert mod._PLAN.get() is not None
        raise ValueError
    assert mod._PLAN.get() is None


@pytest.mark.parametrize("direct", [False, True])
def test_tail_handles_short_queries_and_full_keys(direct):
    q = torch.arange(5007).view(-1, 1)
    cu = torch.tensor([0, 7, 5007], dtype=torch.int32)
    out = torch.full_like(q, -1)
    k = q + 1

    def run(**kw):
        if kw["max_seqlen_q"] == 1:
            return kw["q"]
        assert kw["k"] is k and kw["cu_seqlens_k"] is cu
        assert kw["cu_seqlens_q"].tolist() == [0, 7, 71]
        assert kw["max_seqlen_q"] == 64
        y = kw["q"] * 3
        if direct:
            return y, None
        kw["out"].copy_(y)

    fn = mod._prefill_call(run, (0, 7, 5007))
    assert fn(max_seqlen_q=1, q=q) is q
    assert fn(q=q, k=k, out=out, cu_seqlens_q=cu, cu_seqlens_k=cu,
              max_seqlen_q=5000) is out
    assert torch.equal(out[:7], q[:7] * 3)
    assert torch.equal(out[-64:], q[-64:] * 3)
    assert not out[7:-64].any()
    assert torch.equal(k, q + 1)


@pytest.mark.parametrize("reason", [
    "enabled", "layer", "cross_batch", "window", "shared", "dtype",
    "recording", "noncausal", "count", "kv_heads", "logits", "device",
])
def test_selection(setup, monkeypatch, reason):
    runner, batch = setup
    arch = "gfx938" if reason == "device" else "gfx936"
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: Obj(gcnArchName=arch))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: reason == "recording")
    layer = Obj(layer_name="language_model.model.layers.39.self_attn.attn")
    impl = Obj(sliding_window=(-1, -1), kv_sharing_target_layer_name=None,
               kv_cache_dtype="auto", sinks=None, alibi_slopes=None,
               logits_soft_cap=0, num_kv_heads=2)
    meta = Obj(num_decodes=1, num_decode_tokens=1, num_actual_tokens=5001,
               num_reqs=2, query_start_loc=batch.query_start_loc, causal=True,
               sliding_window=None, max_query_len=5000)
    q = Obj(shape=(5001, 16, 256), dtype=torch.bfloat16, is_cuda=True,
            requires_grad=False, device=None)
    if reason == "layer":
        layer.layer_name = layer.layer_name.replace(".39.", ".35.")
    if reason == "cross_batch":
        meta.query_start_loc = batch.query_start_loc.clone()
    if reason == "window":
        impl.sliding_window = (128, 0)
    if reason == "shared":
        impl.kv_sharing_target_layer_name = "parent"
    if reason == "dtype":
        q.dtype = torch.float16
    if reason == "noncausal":
        meta.causal = False
    if reason == "count":
        meta.num_reqs = 3
    if reason == "kv_heads":
        impl.num_kv_heads = 1
    if reason == "logits":
        batch.idx_mapping_np = [0, 1]
    with mod.step_scope():
        mod.bind_batch(runner, batch)
        fn = mod.select_prefill(impl, layer, meta, q, q, torch.add)
        assert (fn is torch.add) == (reason != "enabled")
