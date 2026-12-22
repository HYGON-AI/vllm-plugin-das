# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm.model_executor import custom_op

# Core selects NVIDIA when GPUs are hidden. Import that public entry first,
# then keep the alternate backend's registration local to this test module.
from vllm.models.glm5next.sparse_indexer import SparseAttnIndexerKpool

with patch.object(custom_op, "op_registry", dict(custom_op.op_registry)):
    if ".nvidia." in SparseAttnIndexerKpool.__module__:
        del custom_op.op_registry[SparseAttnIndexerKpool.name]
    from hcu_vllm_das import glm5next_kpool as owner


@pytest.fixture
def config(monkeypatch):
    text = NS(model_type="glm5_next_text", index_kpool=4, index_kpool_compress=True,
              index_head_dim=128, index_n_heads=32, index_topk=2048)
    cfg = NS(model_config=NS(hf_text_config=text, dtype=torch.bfloat16, max_model_len=8192),
             kernel_config=NS(sparse_indexer_topk_backend="auto"),
             parallel_config=NS(tensor_parallel_size=8, pipeline_parallel_size=1,
                                decode_context_parallel_size=1, prefill_context_parallel_size=1,
                                data_parallel_size=1), speculative_config=None)
    monkeypatch.setattr(owner, "current_platform", NS(device_name="hcu"))
    monkeypatch.setattr(owner, "_device_architecture", lambda: "gfx936")
    monkeypatch.setattr(owner.native.rocm_aiter_ops, "is_enabled", lambda: None)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    return cfg


@pytest.mark.parametrize("case", [
    "master", "vendor", "arch", "tp", "pcp", "dcp", "pp", "dp", "mtp",
    "model", "pool", "compress", "dim", "heads", "topk", "dtype",
])
def test_other_profiles_retain_native(config, monkeypatch, case):
    assert owner._eligible(config)
    parallel = config.parallel_config
    model = config.model_config
    text = model.hf_text_config
    if case == "master":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    elif case == "vendor":
        monkeypatch.setattr(owner.native.rocm_aiter_ops, "is_enabled", lambda: True)
    elif case == "arch":
        monkeypatch.setattr(owner, "_device_architecture", lambda: "gfx938")
    else:
        obj, key, value = {
            "tp": (parallel, "tensor_parallel_size", 4),
            "pcp": (parallel, "prefill_context_parallel_size", 2),
            "dcp": (parallel, "decode_context_parallel_size", 2),
            "pp": (parallel, "pipeline_parallel_size", 2),
            "dp": (parallel, "data_parallel_size", 2),
            "mtp": (config, "speculative_config", object()),
            "model": (text, "model_type", "deepseek_v4"),
            "pool": (text, "index_kpool", 1),
            "compress": (text, "index_kpool_compress", False),
            "dim": (text, "index_head_dim", 64),
            "heads": (text, "index_n_heads", 16),
            "topk": (text, "index_topk", 1024),
            "dtype": (model, "dtype", torch.float16),
        }[case]
        setattr(obj, key, value)
    assert not owner._eligible(config)


@pytest.mark.parametrize("length", [8192, 8193, 8194, 8195, 16384, 65536])
def test_forward_uses_exact_core_arguments(config, monkeypatch, length):
    config.model_config.max_model_len = length
    native = owner.native
    call = Mock()
    monkeypatch.setattr(native, "get_forward_context", lambda: NS(attn_metadata=None))
    monkeypatch.setattr(native, "sparse_attn_indexer_kpool", call)
    monkeypatch.setattr(native, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(native.CustomOp, "__init__", torch.nn.Module.__init__)
    cache = NS(prefix="layer.k", kv_cache=object())
    tail = NS(prefix="layer.tail", kv_cache=object())
    layer = owner.HcuGlm5NextKpool(cache, 128, "ue8m0", 2048, 128, length // 4,
                                  4096, object(), tail_cache=tail)
    q = torch.empty(2, 32, 128)
    args = (object(), q, object(), object())
    kwargs = dict(gate_score=object(), compress_ape=object(), positions=object(), index_kpool=4)
    assert layer.forward_native(*args, **kwargs) is call.return_value
    received = call.call_args
    assert received.args[11] == length // 4
    call.reset_mock()
    monkeypatch.setattr(native.rocm_aiter_ops, "is_enabled", lambda: True)
    native.SparseAttnIndexerKpool.forward_hip(layer, *args, **kwargs)
    assert call.call_args == received
    monkeypatch.setattr(native.rocm_aiter_ops, "is_enabled", lambda: False)
    with pytest.raises(RuntimeError, match="only supported on AITER"):
        layer.forward_hip(*args, index_kpool=1)
    with pytest.raises(AssertionError):
        layer.forward_hip(args[0], (q, q), *args[2:], **kwargs)


@pytest.mark.parametrize("case", ["master-off", "other-device", "success", "foreign", "factor"])
def test_registration_is_process_local(case, monkeypatch):
    from hcu_adapter.extensions import ExtensionCommitError, ExtensionContext
    from vllm import envs, platforms

    from hcu_vllm_das import glm5next_kpool_activation as hook

    native = owner.native.SparseAttnIndexerKpool
    key = native.__name__
    lifecycle = type(hook._lifecycle)(runtime_action=hook.ENTRY)
    monkeypatch.setattr(hook, "_lifecycle", lifecycle)
    monkeypatch.setattr(hook, "_state", None)
    monkeypatch.setattr(owner.HcuGlm5NextKpool, "name", native.name)
    registry = {}
    factors = {}
    monkeypatch.setattr(custom_op, "op_registry_oot", registry)
    monkeypatch.setattr(envs, "environment_variables", factors)
    monkeypatch.setattr(platforms, "current_platform", NS(
        device_name="cpu" if case == "other-device" else "hcu", is_rocm=lambda: True,
    ))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if case == "master-off" else "1")
    context = ExtensionContext("0.0.1", "0.33.0")
    if case in ("foreign", "factor"):
        mapping, slot = (registry, key) if case == "foreign" else (factors, hook.FACTOR)
        existing = mapping[slot] = object()
        with pytest.raises(RuntimeError, match="existing registry owner"):
            hook.activate(context)
        assert mapping[slot] is existing and len(registry) + len(factors) == 1
        return
    hook.activate(context)
    hook.activate(context)
    if case != "success":
        assert not registry and not factors
        return
    assert registry == {key: owner.HcuGlm5NextKpool}
    assert registry[key].name == native.name
    assert len(factors[hook.FACTOR]()) == 64
    del registry[key]
    with pytest.raises(ExtensionCommitError, match="changed owner"):
        hook.check_health()


@pytest.mark.parametrize("split", [4095, 4096, 4097, 4098])
def test_prefill_resumes_each_request_from_its_own_tail(config, monkeypatch, split):
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata, DeepseekV32IndexerPrefillMetadata,
    )

    # The request follows another request in the same prefill batch. A local
    # row >= 3 is not proof that all four tokens belong to the same request.
    n = 8190
    key = torch.arange(n).view(-1, 1).float()
    saved = torch.full((3, 2, 4, 1), -99.)
    written = torch.full((n // 4, 4), -1.)

    def compress(cache, keys, scores, ape, slots, *, write_mask, **kwargs):
        assert torch.equal(scores[write_mask], keys[write_mask] + 17)
        cache[slots[write_mask]] = keys[write_mask, :, 0]

    native = owner.native
    monkeypatch.setattr(native, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(native.CustomOp, "__init__", torch.nn.Module.__init__)
    monkeypatch.setattr(native, "current_platform", NS(fp8_dtype=lambda: torch.uint8))
    monkeypatch.setattr(native, "current_workspace_manager",
                        lambda: NS(get_simultaneous=lambda *specs: (None, None)))
    monkeypatch.setattr(native.kpool_ops, "kpool_compress_and_write_cache", compress)
    monkeypatch.setattr(native.kpool_ops, "kpool_seed_tail_cache", Mock())
    cache = NS(prefix="k", kv_cache=written)
    tail = NS(prefix="t", kv_cache=saved)
    layer = owner.HcuGlm5NextKpool(cache, 128, "ue8m0", 2048, 128, n // 4,
                                  n, torch.empty(n, 1), tail_cache=tail)
    for start, end in [(0, split), (split, n)]:
        positions = torch.arange(start, end)
        slots = torch.where(positions % 4 == 3, positions // 4, -1)
        tail_slots = 8 + positions % 4
        rows = key[start:end]
        if start:
            # Three rows from a different request, plus a padded row.
            slots = torch.cat((torch.full((4,), -1), slots))
            tail_slots = torch.cat((torch.tensor([-1, 4, 5, 6]), tail_slots))
            rows = torch.cat((torch.full((4, 1), -100.), rows))

        def meta(mapping):
            return DeepseekV32IndexerMetadata(
                seq_lens=torch.tensor([end]), max_seq_len=end, slot_mapping=mapping,
                num_decodes=0, num_decode_tokens=0, num_prefills=2 if start else 1,
                num_prefill_tokens=len(rows), prefill=DeepseekV32IndexerPrefillMetadata(
                    chunks=[], max_prefill_seq_len=end))

        ctx = NS(attn_metadata={"k": meta(slots), "t": meta(tail_slots)})
        monkeypatch.setattr(native, "get_forward_context", lambda: ctx)
        layer.forward_native(rows, torch.empty(len(rows), 32, 1), rows, None,
                             gate_score=rows + 17, compress_ape=object(), index_kpool=4)
        for i in range(end - 4, end):
            saved[2, 0, i % 4] = key[i]
            saved[2, 1, i % 4] = key[i] + 17
    assert torch.equal(written.flatten(), key[:n // 4 * 4, 0])


@pytest.mark.parametrize("length", [32768, 65536])
@pytest.mark.parametrize("skip", [False, True])
def test_prefill_tiles_bound_head_scores_without_regather(length, skip):
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerPrefillChunkMetadata

    rows = torch.arange(8192)
    chunk = DeepseekV32IndexerPrefillChunkMetadata(
        block_table=None, cu_seqlen_ks=rows, cu_seqlen_ke=rows + 1,
        cu_seq_lens=None, token_to_seq=None, total_seq_lens=length // 4,
        max_seqlen_k=length // 4, token_start=7, token_end=8199,
        num_reqs=2, skip_kv_gather=skip)
    tiles = list(owner._tiles(chunk, 32, 512 * 1024**2))
    assert tiles[0].skip_kv_gather == skip and all(t.skip_kv_gather for t in tiles[1:])
    assert [t.token_start for t in tiles] == [7] + [t.token_end for t in tiles[:-1]]
    assert tiles[-1].token_end == 8199 and chunk.token_start == 7
    assert torch.equal(torch.cat([t.cu_seqlen_ks for t in tiles]), rows)
    assert torch.equal(torch.cat([t.cu_seqlen_ke for t in tiles]), rows + 1)
    assert all(4 * 32 * (t.token_end - t.token_start) * t.total_seq_lens * 4
               <= 512 * 1024**2 for t in tiles)


def test_too_small_logits_budget_rejects_before_scoring():
    with pytest.raises(ValueError, match="one query row"):
        list(owner._tiles(NS(total_seq_lens=16384), 32, 1))
