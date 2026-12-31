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
              index_head_dim=128, index_n_heads=32, index_topk=2048,
              kv_lora_rank=512, qk_rope_head_dim=0, num_attention_heads=64)
    cfg = NS(model_config=NS(hf_text_config=text, dtype=torch.bfloat16, max_model_len=8192),
             attention_config=NS(backend="FLASHMLA_SPARSE", hisparse_config=None),
             cache_config=NS(cache_dtype="fp8_ds_mla"),
             kernel_config=NS(sparse_indexer_topk_backend="auto"),
             parallel_config=NS(tensor_parallel_size=8, pipeline_parallel_size=1,
                                decode_context_parallel_size=1, prefill_context_parallel_size=1,
                                data_parallel_size=1, nnodes=1), speculative_config=None)
    monkeypatch.setattr(owner, "current_platform", NS(device_name="hcu"))
    monkeypatch.setattr(owner, "_device_architecture", lambda: "gfx936")
    monkeypatch.setattr(owner.native.rocm_aiter_ops, "is_enabled", lambda: None)
    original = owner.native.SparseAttnIndexerKpool
    monkeypatch.setitem(custom_op.op_registry, original.name, original)
    monkeypatch.setitem(custom_op.op_registry_oot, original.__name__, owner.HcuGlm5NextKpool)
    for name in ("top_k_per_row_prefill", "top_k_per_row_decode"):
        if not hasattr(torch.ops._C, name):
            monkeypatch.setattr(torch.ops._C, name, Mock(), raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    return cfg


@pytest.mark.parametrize("case", [
    "master", "vendor", "platform", "tp", "pcp", "dcp", "pp", "dp", "mtp", "nodes",
    "latent", "rope", "qheads", "pool", "compress", "dim", "heads", "topk", "dtype",
    "backend", "hisparse", "cache", "transfer",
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
    elif case == "platform":
        monkeypatch.setattr(owner.current_platform, "device_name", "cpu")
    else:
        obj, key, value = {
            "tp": (parallel, "tensor_parallel_size", 2),
            "nodes": (parallel, "nnodes", 2),
            "pcp": (parallel, "prefill_context_parallel_size", 2),
            "dcp": (parallel, "decode_context_parallel_size", 2),
            "pp": (parallel, "pipeline_parallel_size", 2),
            "dp": (parallel, "data_parallel_size", 2),
            "mtp": (config, "speculative_config", object()),
            "latent": (text, "kv_lora_rank", 448),
            "rope": (text, "qk_rope_head_dim", 64),
            "qheads": (text, "num_attention_heads", 65),
            "backend": (config.attention_config, "backend", "TRITON_MLA"),
            "hisparse": (config.attention_config, "hisparse_config", object()),
            "cache": (config.cache_config, "cache_dtype", "auto"),
            "transfer": (config, "kv_transfer_config", NS(kv_role="kv_producer")),
            "pool": (text, "index_kpool", 1),
            "compress": (text, "index_kpool_compress", False),
            "dim": (text, "index_head_dim", 64),
            "heads": (text, "index_n_heads", 16),
            "topk": (text, "index_topk", 1024),
            "dtype": (model, "dtype", torch.float16),
        }[case]
        setattr(obj, key, value)
    assert not owner._eligible(config)


@pytest.fixture
def shuffle_abi(monkeypatch):
    # Isolate constructor tests from the installed Core build. Both APIs
    # have the same names but no layout keywords on vanilla v0.33.0.
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    kernel = NS(fn=lambda *, SHUFFLE_CACHE: None)
    monkeypatch.setattr(ops, "_fp8_paged_mqa_logits_decode_kernel", kernel)
    monkeypatch.setattr(ops, "rocm_fp8_paged_mqa_logits_triton", lambda *, cache_layout: None)
    return ops


@pytest.mark.parametrize("length,topk", [
    (8192, "auto"), (8193, "torch"), (8194, "per_row"),
    (8195, "auto"), (16384, "torch"), (65536, "per_row"),
])
@pytest.mark.parametrize("native_aiter", [False, True])
def test_forward_uses_exact_core_arguments(config, monkeypatch, length, topk, native_aiter, shuffle_abi):
    from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as dtk

    config.model_config.max_model_len = length
    native = owner.native
    config.kernel_config.sparse_indexer_topk_backend = topk
    config.model_config.quantization = "slimquant_w4a8"
    if hasattr(dtk, "supports_packed_nope"):
        monkeypatch.setattr(owner, "_device_architecture", lambda: "gfx938")
        config.parallel_config.tensor_parallel_size = 4 if length < 8195 else 8
    monkeypatch.setattr(native.rocm_aiter_ops, "is_enabled", lambda: native_aiter)
    call = Mock()
    monkeypatch.setattr(native, "get_forward_context", lambda: NS(attn_metadata=None))
    monkeypatch.setattr(native, "sparse_attn_indexer_kpool", call)
    monkeypatch.setattr(native, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(native.CustomOp, "__init__", torch.nn.Module.__init__)
    cache = NS(prefix="layer.k", kv_cache=object())
    tail = NS(prefix="layer.tail", kv_cache=object())
    layer = native.SparseAttnIndexerKpool(cache, 128, "ue8m0", 2048, 128, length // 4,
                                         4096, object(), tail_cache=tail)
    assert isinstance(layer, owner.HcuGlm5NextKpool)
    assert layer._hcu_kpool is not native_aiter
    if not native_aiter:
        with pytest.raises(ValueError, match="tail cache"):
            native.SparseAttnIndexerKpool(cache, 128, "ue8m0", 2048, 128, length // 4, 4096, object())
    q = torch.empty(2, 32, 128)
    args = (object(), q, object(), object())
    kwargs = dict(gate_score=object(), compress_ape=object(), positions=object(), index_kpool=4)
    assert layer.forward_native(*args, **kwargs) is call.return_value
    received = call.call_args
    assert received.args[11] == length // 4
    assert received.args[-1] == topk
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
    from vllm.config import VllmConfig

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
    context = ExtensionContext("0.0.1", "0.36.0")
    if case in ("foreign", "factor"):
        mapping, slot = (registry, key) if case == "foreign" else (factors, hook.FACTOR)
        existing = mapping[slot] = object()
        with pytest.raises(RuntimeError, match="existing registry owner"):
            hook.activate(context)
        assert mapping[slot] is existing and len(registry) + len(factors) == 1
        return
    policy = "_uses_breakable_cudagraph_by_default"
    with patch.object(VllmConfig, policy, getattr(VllmConfig, policy)):
        hook.activate(context)
        hook.activate(context)
        if case == "success":
            assert any(when is owner.use_packed_breakable
                       for _, when in getattr(VllmConfig, policy)._hcu_breakable_rules)
    if case != "success":
        assert not registry and not factors
        return
    assert registry == {key: owner.HcuGlm5NextKpool}
    assert registry[key].name == native.name
    assert len(factors[hook.FACTOR]()) == 64
    del registry[key]
    with pytest.raises(ExtensionCommitError, match="changed owner"):
        hook.check_health()


@pytest.mark.parametrize("case", [
    "automatic", "inner", "unknown", "eager", "master", "opt-out", "compiled",
    "decode", "o0", "o1", "no-reader", "foreign", "vendor", "transfer", "topk", "torch", "per_row",
])
def test_breakable_default_requires_core_and_packed_reader(config, monkeypatch, case):
    from inspect import unwrap
    from hcu_adapter.infra.native_namespace import bind_native
    from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as dtk
    from hcu_vllm_das.graph_defaults import register_breakable_architectures
    from vllm.config import vllm as core
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    class Config:
        _uses_breakable_cudagraph_by_default = bind_native(
            unwrap(core.VllmConfig._uses_breakable_cudagraph_by_default),
            {"default_breakable_cudagraph_architectures": lambda: frozenset({"native"})},
        )

    hcu = type("HCU", (), {"__module__": "hcu_adapter.bridges.vllm"})
    module = NS(VllmConfig=Config, current_platform=object() if case == "foreign" else hcu())
    register_breakable_architectures(
        module, core.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES, when=owner.use_packed_breakable,
    )
    cfg = Config()
    vars(cfg).update(vars(config))
    cfg.compilation_config = cc = CompilationConfig()
    cfg.optimization_level = core.OptimizationLevel[case.upper() if case in ("o0", "o1") else "O2"]
    cfg.model_config.enforce_eager = case == "eager"
    cfg.model_config.architectures = ["Glm5NextForConditionalGeneration"]
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setattr(dtk, "supports_packed_nope", lambda c: True, raising=False)
    if case in ("inner", "unknown"):
        cfg.model_config.architectures = ["Other"]
        if case == "inner":
            cfg.model_config.hf_text_config.architectures = ["Glm5NextForCausalLM"]
    elif case == "compiled":
        cc.mode = CompilationMode.VLLM_COMPILE
    elif case == "decode":
        cc.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    elif case == "no-reader":
        monkeypatch.delattr(dtk, "supports_packed_nope")
    elif case == "master":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    elif case == "opt-out":
        monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    elif case == "vendor":
        monkeypatch.setattr(owner.native.rocm_aiter_ops, "is_enabled", lambda: True)
    elif case == "transfer":
        cfg.kv_transfer_config = object()
    elif case == "topk":
        cfg.kernel_config.sparse_indexer_topk_backend = "other"
    elif case in ("torch", "per_row"):
        cfg.kernel_config.sparse_indexer_topk_backend = case
    enabled = case in ("automatic", "inner", "o1", "torch", "per_row")
    assert core.VllmConfig._maybe_enable_breakable_cudagraph(cfg) is enabled
    if enabled:
        cc.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        assert core.VllmConfig._maybe_enable_breakable_cudagraph(cfg)
    cfg.model_config.architectures = ["native"]
    assert cfg._uses_breakable_cudagraph_by_default()


@pytest.mark.parametrize("split", [4095, 4096, 4097, 4098])
def test_prefill_resumes_each_request_from_its_own_tail(config, monkeypatch, split, shuffle_abi):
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


@pytest.mark.parametrize("page", [32, 64])
@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_decode_reads_shuffled_pools(config, monkeypatch, page, permuted, strided):
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata, DeepseekV32IndexerMetadata,
    )
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    rng = torch.Generator().manual_seed(715)
    count, heads, dim = 1024, 32, 128
    lens = torch.tensor([513, 777, count], dtype=torch.int32)
    batch, pages = len(lens), count // page
    order = torch.stack([
        torch.randperm(pages, generator=rng) if permuted else torch.arange(pages)
        for _ in range(batch)
    ])
    # Exercise real row and page strides, not just tightly packed storage.
    table = torch.full((batch, pages + 1), -1, dtype=torch.int32)[:, :pages]
    table.copy_(order)
    values = torch.randn(pages, page, dim, generator=rng).to(ops.FP8_DTYPE)
    scales = torch.rand(pages, page, generator=rng) if permuted else torch.ones(pages, page)
    width = page * (dim + 4)
    cache = torch.zeros(pages, width + 128, dtype=torch.uint8)[:, :width]
    # The writer packs each 16-row group as [column tile, row, column].
    packed = values.view(torch.uint8).view(pages, page // 16, 16, dim // 16, 16)
    cache[:, :page * dim] = packed.transpose(2, 3).reshape(pages, -1)
    cache[:, page * dim:] = scales.view(torch.uint8)
    q = torch.randn(batch, heads + 1, dim, generator=rng).to(ops.FP8_DTYPE)[:, :heads]
    weights = torch.rand(batch, heads + 2, generator=rng)[:, :heads]
    sentinel = -12345.0
    expected = torch.full((batch, count), sentinel)
    for row, length in enumerate(lens.tolist()):
        keys = values.float()[order[row]].reshape(-1, dim)[:length]
        logits = (keys @ q[row].float().T).relu()
        expected[row, :length] = (logits * weights[row]).sum(1) * scales[order[row]].flatten()[:length]
    launches = []

    class Kernel:
        # Emulate the launch with its own arguments, independent of the reference.
        def __getitem__(self, grid):
            def run(query, keys, scale, w, lengths, blocks, out, *args, **kw):
                assert kw["SHUFFLE_CACHE"] and kw["BLOCK_KV"] == kw["BLOCK_SIZE"] == page
                assert kw["NEXT_N"] == 1 and kw["CTX_PER_ROW"] and grid[0] == batch
                assert args == (*query.stride()[:3], w.stride(0), keys.stride(0), scale.stride(0),
                                page * dim // 4, blocks.stride(0), out.stride(0), pages, count)
                assert lengths.shape == (batch,) and lengths.is_contiguous()
                assert torch.equal(lengths, lens)
                raw = keys[:, :page * dim].view(pages, page // 16, dim // 16, 16, 16)
                decoded = raw.transpose(2, 3).reshape(pages, page, dim).float()
                for row, length in enumerate(lengths.tolist()):
                    ids = blocks[row, :(length + page - 1) // page].long()
                    x = decoded[ids].flatten(0, 1)[:length]
                    logits = (x @ query[row, 0].float().T).relu()
                    scores = (logits * w[row]).sum(1)
                    out[row, :length] = scores * scale[ids, args[6]:].flatten()[:length]
                launches.append(grid)
            return run

    native = owner.native
    monkeypatch.setattr(ops, "_fp8_paged_mqa_logits_decode_kernel", Kernel())
    monkeypatch.setattr(ops, "_decode_cu_count", lambda: 64)
    monkeypatch.setattr(ops, "current_workspace_manager", lambda: NS(
        get_simultaneous=lambda spec: (torch.full(spec[0], sentinel, dtype=spec[1]),)))
    monkeypatch.setattr(native.rocm_aiter_ops, "is_rdna_aiter_enabled", lambda: False)
    seq = lens[:, None]
    if strided:
        seq = torch.stack((lens, lens.new_tensor([12, 5, 7])), dim=1)[:, :1]
        assert seq.reshape(-1).stride() == (2,)
    dec = DeepSeekV32IndexerDecodeMetadata(table, seq, torch.ones_like(lens), False, None)
    meta = DeepseekV32IndexerMetadata(lens * 4, count * 4, torch.full((batch,), -1),
                                     batch, batch, 0, 0, decode=dec)
    ctx = NS(attn_metadata={"k": meta}, cudagraph_runtime_mode=native.CUDAGraphMode.FULL)
    monkeypatch.setattr(native, "get_forward_context", lambda: ctx)
    observed = []

    def topk(logits, lengths, n, out, k, maximum):
        assert lengths.is_contiguous() and torch.equal(lengths.flatten(), lens)
        observed.append(logits.clone())
        for row, length in enumerate(lengths.flatten().tolist()):
            out[row].copy_(logits[row, :length].topk(k).indices)

    monkeypatch.setattr(native, "get_indexer_topk", lambda backend: topk)
    monkeypatch.setattr(native.kpool_ops, "expand_pools_and_append_tail", lambda ids, *args: ids)
    original = ops.rocm_fp8_paged_mqa_logits
    out = torch.empty(batch, 2048, dtype=torch.int32)
    owner._pooled(q, "k", cache.view(pages, page, dim + 4), q, None, None, weights,
                  dim, "ue8m0", 2048, dim, count, count, out, True, False, None, None, 4,
                  None, tail_kv_cache=None, tail_prefix="tail", topk_backend="auto")
    assert ctx.attn_metadata["k"] is meta and meta.decode is dec and dec.seq_lens is seq
    assert ops.rocm_fp8_paged_mqa_logits is original
    for row, length in enumerate(lens.tolist()):
        actual = observed[0][row]
        assert torch.equal(actual[:length], expected[row, :length])
        # The 0.36 public fallback masks unused cells with -inf. The
        # legacy tile32 ABI preserves untouched workspace cells instead.
        if page == 64:
            assert torch.isneginf(actual[length:]).all()
        else:
            assert (actual[length:] == sentinel).all()
        assert set(out[row, :512].tolist()) == set(expected[row, :length].topk(512).indices.tolist())
    assert len(launches) == (1 if page == 32 else 0)
    with pytest.raises(ValueError, match="decode page"):
        owner._pooled(q, "k", cache.reshape(-1, 16, dim + 4), q,
                      tail_kv_cache=None, tail_prefix="tail", topk_backend="auto")


@pytest.mark.parametrize("missing", ["SHUFFLE_CACHE", "cache_layout"])
def test_incompatible_core_rejected_before_decode(config, monkeypatch, missing, shuffle_abi):
    ops = shuffle_abi

    monkeypatch.setattr(owner.native, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(owner.native.CustomOp, "__init__", torch.nn.Module.__init__)
    if missing == "SHUFFLE_CACHE":
        def legacy(q, *, BLOCK_KV, CTX_PER_ROW):
            pytest.fail("legacy kernel launched")

        monkeypatch.setattr(ops, "_fp8_paged_mqa_logits_decode_kernel", NS(fn=legacy))
    else:
        monkeypatch.setattr(ops, "rocm_fp8_paged_mqa_logits_triton", lambda *a, **kw: None)

    def make():
        return owner.HcuGlm5NextKpool(object(), 128, "ue8m0", 2048, 128, 2048,
                                      4096, object(), tail_cache=object())

    with pytest.raises(RuntimeError, match="DTK.*SHUFFLE_CACHE"):
        make()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not make()._hcu_kpool


@pytest.mark.parametrize("mode", ["prefill", "decode", "mixed"])
@pytest.mark.parametrize("saved_lanes", [1, 2, 3])
def test_normal_pool_private_metadata(monkeypatch, mode, saved_lanes):
    from dataclasses import make_dataclass

    decode = mode != "prefill"
    prefill = mode != "decode"
    lens = torch.tensor([[5, 999], [9, 999]])[:, 0]
    assert not lens.is_contiguous()
    dec = make_dataclass("Decode", ["seq_lens"])(lens)
    slots = torch.tensor([-1] * 3 + [-1] * (3 - saved_lanes) + [0])
    tail_slots = torch.tensor([4, 5, 6] + list(range(8 + saved_lanes, 12)))
    offset = 2 if decode else 0
    padding = torch.full((offset,), -1)
    meta = make_dataclass("Meta", [
        "num_prefills", "num_decodes", "num_decode_tokens", "slot_mapping", "decode",
    ])(2 if prefill else 0, offset, offset, torch.cat((padding, slots)), dec)
    ctx = NS(attn_metadata={"k": meta, "t": NS(slot_mapping=torch.cat((padding, tail_slots)))})
    monkeypatch.setattr(owner.native, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(owner.native, "_resolve_layer_name", lambda name: name)

    def probe():
        return get_forward_context().attn_metadata["k"], _kpool_compress_insert  # noqa: F821

    # Use the same global lookups as the Core function, without launching GPU ops.
    from types import FunctionType
    run = FunctionType(probe.__code__, dict(get_forward_context=lambda: ctx,
                                            _kpool_compress_insert=None))
    saved = torch.full((3, 2, 4, 1), -99.)
    saved[2, 0, :, 0] = torch.arange(4)
    saved[2, 1] = saved[2, 0] + 17
    writer = Mock()
    bound, _ = owner._bind_metadata(run, "k", None, saved, "t", normal_writer=writer)
    current, insert = bound()
    if decode:
        assert current.decode.seq_lens.is_contiguous()
        assert current.decode.seq_lens.tolist() == [5, 9]
    assert ctx.attn_metadata["k"] is meta and meta.decode.seq_lens is lens
    assert not lens.is_contiguous()
    if prefill:
        rows = torch.tensor([-1] * 3 + list(range(saved_lanes, 4))).float()[:, None]
        insert(rows, rows + 17, None, None, slots, 4, 1, False)
        writer.assert_called_once()
        keys, scores = writer.call_args.args[1:3]
        assert keys[-1, :, 0].tolist() == [0, 1, 2, 3]
        assert scores[-1, :, 0].tolist() == [17, 18, 19, 20]
    else:
        assert insert is None


@pytest.mark.parametrize("ring", [4, 8])
@pytest.mark.parametrize("start", [0, 2, 6, 7, 10])
def test_prefill_tail_ring(ring, start):
    # One complete request, 12 resumed tokens on block 1, then padding.
    # Uncommitted draft lanes in the tail must lose to recomputed rows.
    tail = torch.full((2, 2, ring, 128), -999.)
    base = start - start % 4
    for pos in range(base, start):
        tail[1, 0, pos % ring] = pos
        tail[1, 1, pos % ring] = pos + 100
    positions = torch.arange(start, start + 12)
    slots = torch.cat((torch.arange(4), ring + positions % ring, torch.tensor([-1])))
    mapping = torch.full_like(slots, -1)
    mapping[3] = 0
    mapping[7 - start % 4:16:4] = torch.arange(1, 4)
    mapping[-1] = 4  # Invalid tail slot must suppress this write.
    rows = torch.cat((torch.arange(40, 44), positions, torch.tensor([-1])))
    keys = rows.float()[:, None].expand(-1, 128).contiguous()
    writer = Mock()
    owner._insert(keys, keys + 100, None, None, mapping, 4, 128, False,
                  tail=tail, tail_slots=slots, writer=writer)
    writer.assert_called_once()
    mask = writer.call_args.kwargs["write_mask"]
    assert mapping[mask].tolist() == [0, 1, 2, 3]
    expected = torch.cat((torch.arange(40, 44), torch.arange(base, base + 12)))
    expected = expected.float().view(4, 4, 1).expand(-1, -1, 128)
    actual_keys, actual_gates = writer.call_args.args[1:3]
    assert torch.equal(actual_keys[mask], expected)
    assert torch.equal(actual_gates[mask], expected + 100)


@pytest.mark.parametrize("ring", [0, 2, 6])
def test_invalid_tail_ring(ring):
    rows = torch.zeros(4, 128)
    slots = torch.arange(4)
    with pytest.raises(ValueError, match="tail"):
        owner._insert(rows, rows, None, None, slots, 4, 128, False,
                      tail=torch.empty(1, 2, ring, 128), tail_slots=slots, writer=Mock())


@pytest.mark.parametrize("page", [32, 64])
def test_core_shuffled_paged_logits_match_unpacked_keys(page):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    owner._require_shuffle_decode()
    assert owner._core_owns_shuffle()
    generator = torch.Generator().manual_seed(36)
    dim = 128
    values = torch.randn((2, page, dim), generator=generator).to(ops.FP8_DTYPE)
    scales = torch.rand((2, page), generator=generator)
    packed = values.view(torch.uint8).reshape(2, page // 16, 16, dim // 16, 16)
    cache = torch.cat((packed.transpose(2, 3).reshape(2, -1), scales.view(torch.uint8)), 1)
    query = torch.randn((1, 1, 32, dim), generator=generator).to(ops.FP8_DTYPE)
    weights = torch.rand((1, 32), generator=generator)
    length = page + 3
    logits = ops.fp8_paged_mqa_logits_torch(
        query, cache.view(2, page, 1, dim + 4), weights, torch.tensor([length]),
        torch.tensor([[1, 0]]), 2 * page, shuffled=True,
    )
    keys = values.float().flip(0).reshape(-1, dim)
    scores = (keys @ query[0, 0].float().T).relu()
    expected = (scores * weights).sum(1) * scales.flip(0).reshape(-1)
    torch.testing.assert_close(logits[0, :length], expected[:length])
    assert torch.isneginf(logits[0, length:]).all()


@pytest.mark.parametrize("arch,tp,heads,weights", [
    ("gfx936", 4, 64, None), ("gfx938", 8, 128, "slimquant_w4a8"),
    ("gfx938", 8, 64, "slimquant_w4a8"), ("gfx938", 4, 64, "slimquant_w4a8"),
])
def test_pooled_indexer_follows_adapter_packed_abi(config, monkeypatch, arch, tp, heads, weights):
    from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as dtk

    monkeypatch.setattr(owner, "_device_architecture", lambda: arch)
    config.parallel_config.tensor_parallel_size = tp
    del config.model_config.hf_text_config.model_type
    config.model_config.hf_text_config.num_attention_heads = heads
    config.model_config.quantization = weights
    # Old companion wheels intentionally keep their narrower admission.
    assert owner._eligible(config) is hasattr(dtk, "supports_packed_nope")


def test_legacy_adapter_retains_its_own_limits(config, monkeypatch):
    from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as dtk

    monkeypatch.delattr(dtk, "supports_packed_nope", raising=False)
    legacy = Mock(return_value=False)
    monkeypatch.setattr(dtk, "supports_glm5next_packed_nope", legacy, raising=False)
    assert not owner._eligible(config)
    legacy.assert_called_once_with(config, "gfx936")
    monkeypatch.delattr(dtk, "supports_glm5next_packed_nope")
    assert not owner._eligible(config)


@pytest.mark.hcu
@pytest.mark.parametrize("page", [32, 64])
def test_shuffled_graph_replay_reads_new_lengths(page):
    """Compare real HCU eager and replay outputs to the upstream reference."""
    from hcu_vllm_das.glm5next_paged_logits import shuffled_logits
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    rng = torch.Generator().manual_seed(36)
    values = torch.randn((4, page, 128), generator=rng).to(ops.FP8_DTYPE)
    scales = torch.rand((4, page), generator=rng)
    packed = values.view(torch.uint8).reshape(4, page // 16, 16, 8, 16)
    cache = torch.cat([packed.transpose(2, 3).reshape(4, -1), scales.view(torch.uint8)], 1)
    cache = cache.view(4, page, 1, 132).cuda()
    q = torch.randn(3, 1, 32, 128, generator=rng).to(ops.FP8_DTYPE).cuda()
    weights = torch.rand(3, 32, generator=rng).cuda()
    tables = torch.tensor([[1, 0], [2, 3], [0, 2]], dtype=torch.int32, device="cuda")
    lens = torch.tensor([page + 3, page, 2], dtype=torch.int32, device="cuda")

    def run():
        return shuffled_logits(q, cache, weights, lens, tables, None, 2 * page)

    def check(actual):
        ref = ops.fp8_paged_mqa_logits_torch(q, cache, weights, lens, tables,
                                            2 * page, shuffled=True)
        torch.testing.assert_close(actual, ref, atol=1e-4, rtol=1e-4)

    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    lens.copy_(torch.tensor([0, 2 * page, 7], device="cuda", dtype=torch.int32))
    graph.replay()
    check(out)
