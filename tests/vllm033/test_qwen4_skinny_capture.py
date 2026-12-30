# SPDX-License-Identifier: Apache-2.0
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.mark.parametrize("adaptive,local", [(True, False), (False, False), (False, True)])
def test_skinny_capture_preserves_core_sampling_policy(monkeypatch, adaptive, local):
    from hcu_vllm_das import qwen4_skinny_lm_head as skinny

    class Draft:
        use_local_argmax_reduction = local
        enable_adaptive_verification = adaptive
        speculative_config = SimpleNamespace(draft_sample_method="greedy")
        model = SimpleNamespace(get_top_tokens=lambda: None)

        def capture(self):
            return self.use_local_argmax_reduction

        _prefill = _generate_draft = capture

    module = ModuleType("vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator")
    module.TargetDependentARSpeculator = Draft
    monkeypatch.setitem(sys.modules, module.__name__, module)
    skinny._install_dp2_draft_lockstep_hooks()
    assert getattr(Draft.capture, "_hcu_dp2_lm_head", False)
    assert Draft().capture() is local


@pytest.mark.parametrize("case", [
    "eligible", "unbound", "wrapped", "tp2", "invariant", "no_local", "dp1",
    "no_split", "no_ipc", "quantized", "padding", "soft_cap",
    "other_model", "capturing", "strided",
    "missing_skinny", "missing_ipc", "load_error", "constructor_error",
    "model_override", "model_proxy", "other_model_method", "sample_override",
    "selector_override", "base_override", "draft_logits",
])
def test_dp2_capture_agrees_before_exchanging_handles(monkeypatch, case):
    # Rank 0 may be ineligible. Its healthy peer must also skip every
    # collective after the vote, including the same-node probe.
    votes = []
    skip = case in ("dp1", "other_model", "capturing")
    for local in ([case] if skip else [case, "eligible"]):
        with monkeypatch.context() as patch:
            events, enabled = _capture_rank(patch, local, votes)
        expected = [] if skip else [("vote", int(local == "eligible"))]
        if case == "eligible":
            expected.extend(["same_node", "connect"])
        assert events == expected
        assert enabled is (case == "eligible")


def _capture_rank(monkeypatch, case, votes):
    import torch
    from hcu_vllm_das import qwen4_ipc_agrs as ipc, qwen4_mtp_local_argmax
    from hcu_vllm_das import qwen4_skinny_lm_head as skinny
    from vllm import envs
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    class Processor:
        soft_cap = 1.0 if case == "soft_cap" else None
        scale = 1.0
        head_dtype = None

        def _apply_head(self):
            pass

        get_top_tokens = _apply_head

    class WrappedProcessor(Processor):
        pass

    class Model:
        def __init__(self):
            self.logits_processor = WrappedProcessor() if case == "unbound" else Processor()
            weight = torch.empty((248320, 2048), device="meta", dtype=torch.bfloat16)
            self.lm_head = SimpleNamespace(
                tp_size=2 if case == "tp2" else 1,
                quant_method=(object() if case == "quantized"
                              else object.__new__(UnquantizedEmbeddingMethod)),
                weight=weight.t().contiguous().t() if case == "strided" else weight,
                shard_indices=SimpleNamespace(num_org_vocab_padding=int(case == "padding")),
            )

    if case == "base_override":
        def custom_selector(self, hidden, step):
            return hidden.argmax(-1)

        monkeypatch.setattr(DraftModelSpeculator, "get_draft_top_tokens", custom_selector)

    class Draft:
        sample_draft = DraftModelSpeculator.sample_draft
        get_draft_top_tokens = DraftModelSpeculator.get_draft_top_tokens
        dp_size = 1 if case == "dp1" else 2
        hf_config = SimpleNamespace(model_type="llama" if case == "other_model" else "qwen4_moe")
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config))
        use_local_argmax_reduction = case != "no_local"
        device = torch.device("cuda:0")

        def capture(self):
            return "captured"

        _prefill = _generate_draft = capture

    dp = SimpleNamespace(world_size=2, cpu_group=object())
    events = []

    def agree(mode, *, op, group):
        assert op == ipc.dist.ReduceOp.MIN and group is dp.cpu_group
        events.append(("vote", mode.item()))
        # The first rank has a healthy peer. Replay its vote on the second.
        votes.append(mode.item())
        mode.fill_(min(votes))

    def same_node(group, source_rank):
        events.append("same_node")
        return [True, True]

    def load_ipc():
        if case == "load_error":
            raise OSError("IPC library load failed")
        return None if case == "missing_ipc" else object()

    def prepare(lib, group, device, *, region_bytes, defer_connect):
        assert defer_connect and group is dp.cpu_group and device == Draft.device
        if case == "constructor_error":
            raise RuntimeError("local IPC setup failed")
        return SimpleNamespace(rank=len(votes), region_bytes=region_bytes, close=lambda: None,
                               connect=lambda: events.append("connect"))

    def stub(name, **attrs):
        monkeypatch.setitem(sys.modules, "vllm." + name, SimpleNamespace(**attrs))

    stub("v1.worker.gpu.spec_decode.target_dependent_ar.speculator", TargetDependentARSpeculator=Draft)
    stub("model_executor.layers.logits_processor", LogitsProcessor=Processor)
    stub("models.qwen4_exp.amd.model", Qwen4ExpForCausalLM=Model)
    stub("models.qwen4_exp.amd.mtp", Qwen4ExpMTP=Model)
    stub("distributed", tensor_model_parallel_all_gather=None)
    stub("distributed.parallel_state", get_dp_group=lambda: dp, in_the_same_node_as=same_node)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: case == "capturing")
    monkeypatch.setattr(ipc.dist, "all_reduce", agree)
    monkeypatch.setattr(ipc, "IpcAgRs2Gpu", prepare)
    monkeypatch.setattr(ipc, "_load_ipc_agrs_lib", load_ipc)
    monkeypatch.setattr(skinny, "_register_custom_ops", lambda *args: None)
    monkeypatch.setattr(skinny, "_load_skinny_lm_head_lib",
                        lambda: None if case == "missing_skinny" else (None, None))
    monkeypatch.setattr(skinny, "atexit", SimpleNamespace(register=lambda fn: fn))
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", case == "invariant")
    monkeypatch.setenv("VLLM_HCU_SKINNY_LM_HEAD", "1")
    monkeypatch.setenv("VLLM_HCU_DP_VOCAB_SPLIT_LM_HEAD", "0" if case == "no_split" else "1")
    monkeypatch.setenv("VLLM_HCU_IPC_AGRS", "0" if case == "no_ipc" else "1")
    if case == "model_override":
        # A pre-existing model method can bypass an otherwise eligible processor.
        Model.get_top_tokens = lambda self, hidden: hidden.argmax(-1)
    qwen4_mtp_local_argmax.install()
    skinny.install_skinny_lm_head()
    draft = Draft()
    draft.model = Model()
    if case == "other_model_method":
        draft.model.get_top_tokens = Model().get_top_tokens
    if case == "sample_override":
        draft.sample_draft = lambda hidden, *args: hidden.argmax(-1)
    if case == "selector_override":
        draft.get_draft_top_tokens = lambda hidden, step: hidden.argmax(-1)
    if case == "draft_logits":
        draft.draft_logits = object()
    if case in ("wrapped", "model_proxy"):
        owner = draft.model if case == "model_proxy" else draft.model.logits_processor
        original = owner.get_top_tokens

        class Proxy:
            def __getattr__(self, name):
                return getattr(original, name)

            def __call__(self, *args, **kwargs):
                return original(*args, **kwargs)

        owner.get_top_tokens = Proxy()
    for _ in range(2):
        assert draft.capture() == "captured"
    return events, getattr(draft, "_hcu_dp2_lm_head_comm", None) is not None
