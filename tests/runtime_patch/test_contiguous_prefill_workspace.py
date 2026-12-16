"""Portable contracts; the separate accelerator benchmark checks the real ABI."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


class _CudaLike(torch.Tensor):
    @property
    def is_cuda(self):
        return True


@pytest.fixture
def workspace(monkeypatch):
    source = Path(__file__).with_name("contiguous_prefill_workspace.py")
    if not source.exists():
        source = (
            Path(__file__).resolve().parents[2]
            / "vllm_hcu/v1/attention/backends/contiguous_prefill_workspace.py"
        )
    spec = importlib.util.spec_from_file_location("prefill_workspace_contract", source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_MIN_TOKENS", 256)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device=None: SimpleNamespace(cuda_stream=8)
    )
    calls = []

    def gather(kt, vt, k, v, table, lengths, cu, max_k, layout):
        assert layout == 2
        offset = 0
        cu[0] = 0
        for index, length in enumerate(lengths.as_subclass(torch.Tensor).tolist()):
            pages = (length + 63) // 64
            ids = table[index, :pages].as_subclass(torch.Tensor).long()
            kt[offset : offset + length].copy_(
                k.index_select(0, ids).flatten(0, 1)[:length]
            )
            vt[offset : offset + length].copy_(
                v.index_select(0, ids).flatten(0, 1)[:length]
            )
            offset += length
            cu[index + 1] = offset
        calls.append((kt.data_ptr(), vt.data_ptr()))

    def varlen(*args):
        assert len(args) == 25
        q, k, v, out, cuq, cuk = args[:6]
        assert args[6:10] == (None,) * 4
        assert args[12] == 0 and args[14:20] == (False, True, -1, -1, 0.0, False)
        assert args[23:] == (None, None)
        result = native_contract(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cuq,
            cu_seqlens_k=cuk,
            softmax_scale=args[13],
            block_table=None,
            seqused_k=None,
        )
        return (result,) + (None,) * 7

    monkeypatch.setitem(
        sys.modules,
        "flash_attn_2_cuda",
        SimpleNamespace(pagedkv_to_contiguouskv=gather, varlen_fwd=varlen),
    )
    return module, calls


def arguments():
    torch.manual_seed(88)
    pool = torch.randn(12, 2, 64, 2, 256, dtype=torch.bfloat16).as_subclass(_CudaLike)
    return dict(
        q=(torch.randn(36, 16, 256, dtype=torch.bfloat16) * 0.2).as_subclass(_CudaLike),
        k=pool[:, 0],
        v=pool[:, 1],
        cu_seqlens_q=torch.tensor([0, 17, 36], dtype=torch.int32).as_subclass(
            _CudaLike
        ),
        block_table=torch.tensor([[7, 0], [11, 0]], dtype=torch.int32).as_subclass(
            _CudaLike
        ),
        seqused_k=torch.tensor([31, 63], dtype=torch.int32).as_subclass(_CudaLike),
        max_seqlen_q=19,
        max_seqlen_k=64,
        softmax_scale=256**-0.5,
        causal=True,
        layout="bshd",
        window_size=(-1, -1),
        out=None,
    )


def dense_attention(q, k, v, scale):
    q, k, v = (t.as_subclass(torch.Tensor).float() for t in (q, k, v))
    k = k.repeat_interleave(8, dim=1)
    v = v.repeat_interleave(8, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) * scale
    query = torch.arange(q.shape[0])[:, None] + k.shape[0] - q.shape[0]
    scores.masked_fill_(torch.arange(k.shape[0])[None, :] > query, float("-inf"))
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v).to(torch.bfloat16)


def native_contract(**kw):
    assert kw["block_table"] is None and kw["seqused_k"] is None
    out = kw.get("out")
    if out is None:
        out = torch.empty_like(kw["q"])
    cuq = kw["cu_seqlens_q"].as_subclass(torch.Tensor).tolist()
    cuk = kw["cu_seqlens_k"].as_subclass(torch.Tensor).tolist()
    assert torch.count_nonzero(kw["k"][cuk[-1] : cuk[-1] + 256]) == 0
    assert torch.count_nonzero(kw["v"][cuk[-1] : cuk[-1] + 256]) == 0
    for i in range(len(cuq) - 1):
        out[cuq[i] : cuq[i + 1]].copy_(
            dense_attention(
                kw["q"][cuq[i] : cuq[i + 1]],
                kw["k"][cuk[i] : cuk[i + 1]],
                kw["v"][cuk[i] : cuk[i + 1]],
                kw["softmax_scale"],
            )
        )
    return out


def oracle(kw):
    results = []
    cu = kw["cu_seqlens_q"].as_subclass(torch.Tensor).tolist()
    for i, length in enumerate(kw["seqused_k"].as_subclass(torch.Tensor).tolist()):
        ids = (
            kw["block_table"][i, : (length + 63) // 64].as_subclass(torch.Tensor).long()
        )
        k, v = (
            kw[name].index_select(0, ids).flatten(0, 1)[:length] for name in ("k", "v")
        )
        results.append(
            dense_attention(kw["q"][cu[i] : cu[i + 1]], k, v, kw["softmax_scale"])
        )
    return torch.cat(results)


def test_prefill_compaction_matches_dense_oracle_and_preserves_output(workspace):
    module, calls = workspace
    kw = arguments()
    expected = oracle(kw)
    kw["out"] = torch.empty_like(kw["q"])
    result = module.try_contiguous_prefill(kw, lambda device: True)
    assert result is kw["out"]
    torch.testing.assert_close(
        result.as_subclass(torch.Tensor), expected, rtol=0, atol=0
    )
    assert len(calls) == 1 and kw["block_table"] is not None


def test_shorter_reuse_clears_nan_tail_and_reuses_allocation(workspace):
    module, calls = workspace
    kw = arguments()
    module.try_contiguous_prefill(kw, lambda device: True)
    buffers = next(iter(module._WORKSPACES.values()))
    buffers.key[40:200].fill_(float("nan"))
    buffers.value[40:200].fill_(float("nan"))
    kw["seqused_k"] = torch.tensor([17, 21], dtype=torch.int32).as_subclass(_CudaLike)
    result = module.try_contiguous_prefill(kw, lambda device: True)
    torch.testing.assert_close(
        result.as_subclass(torch.Tensor), oracle(kw), rtol=0, atol=0
    )
    assert calls[0] == calls[1] and torch.isfinite(result).all()


@pytest.mark.parametrize(
    "change",
    [
        {"max_seqlen_q": 1},
        {"max_seqlen_k": 200},
        {"layout": "bhsd"},
        {"causal": False},
        {"return_softmax_lse": True},
        {"return_attn_probs": True},
        {"softcap": 1.0},
        {"dropout_p": 0.1},
        {"cp_world_size": 2},
        {"window_size": (128, 0)},
    ],
)
def test_unqualified_calls_fall_back_without_allocating(workspace, change):
    module, calls = workspace
    kw = dict(arguments(), **change)
    assert module.try_contiguous_prefill(kw, lambda device: True) is NotImplemented
    assert not calls and not module._WORKSPACES


def test_capture_and_other_architectures_retain_original_route(workspace, monkeypatch):
    module, calls = workspace
    kw = arguments()
    assert module.try_contiguous_prefill(kw, lambda device: False) is NotImplemented
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert module.try_contiguous_prefill(kw, lambda device: True) is NotImplemented
    assert not calls and not module._WORKSPACES


def test_distinct_streams_do_not_share_mutable_workspace(workspace, monkeypatch):
    module, calls = workspace
    kw = arguments()
    module.try_contiguous_prefill(kw, lambda device: True)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device=None: SimpleNamespace(cuda_stream=9)
    )
    module.try_contiguous_prefill(kw, lambda device: True)
    assert calls[0] != calls[1] and len(module._WORKSPACES) == 2


def test_scalar_descales_are_preserved_and_non_scalar_descales_fall_back(
    workspace, monkeypatch
):
    module, calls = workspace
    kw = arguments()
    scales = [
        torch.tensor([value], dtype=torch.float32).as_subclass(_CudaLike)
        for value in (0.5, 1.0, 2.0)
    ]
    kw.update(zip(("q_descale", "k_descale", "v_descale"), scales))
    native = sys.modules["flash_attn_2_cuda"]
    original = native.varlen_fwd

    def check(*args):
        assert all(a is b for a, b in zip(args[20:23], scales))
        return original(*args)

    monkeypatch.setattr(native, "varlen_fwd", check)
    module.try_contiguous_prefill(kw, lambda device: True)
    kw["k_descale"] = torch.ones(2, dtype=torch.float32).as_subclass(_CudaLike)
    assert module.try_contiguous_prefill(kw, lambda device: True) is NotImplemented
    assert len(calls) == 1


def test_autograd_inputs_retain_original_route(workspace):
    module, calls = workspace
    kw = arguments()
    kw["q"].requires_grad_(True)
    assert module.try_contiguous_prefill(kw, lambda device: True) is NotImplemented
    assert not calls


def test_callers_on_the_same_stream_do_not_interleave_scratch_use(
    workspace, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time

    module, calls = workspace
    first, second = arguments(), arguments()
    second["v"].add_(1)
    expected = [oracle(first), oracle(second)]
    native = sys.modules["flash_attn_2_cuda"]
    original = native.pagedkv_to_contiguouskv

    def delayed_gather(*args):
        original(*args)
        time.sleep(0.01)

    monkeypatch.setattr(native, "pagedkv_to_contiguouskv", delayed_gather)
    barrier = threading.Barrier(2)

    def invoke(kw):
        barrier.wait(timeout=5)
        return module.try_contiguous_prefill(kw, lambda device: True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(invoke, kw) for kw in (first, second)]
        results = [future.result(timeout=30) for future in futures]
    for actual, reference in zip(results, expected):
        torch.testing.assert_close(
            actual.as_subclass(torch.Tensor), reference, rtol=0, atol=0
        )
    assert calls[0] == calls[1]


def test_default_device_admission_is_gfx936_only(workspace, monkeypatch):
    module, calls = workspace
    kw = arguments()
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(gcnArchName="gfx936:sramecc+"),
    )
    module.try_contiguous_prefill(kw)
    module._gfx936_device.cache_clear()
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(gcnArchName="gfx938"),
    )
    assert module.try_contiguous_prefill(kw) is NotImplemented
    assert len(calls) == 1


def test_unqualified_cache_span_keeps_original_path(workspace, monkeypatch):
    module, calls = workspace
    kw = arguments()
    monkeypatch.setattr(module, "_MAX_CACHE_SPAN", 1024)
    assert module.try_contiguous_prefill(kw, lambda device: True) is NotImplemented
    assert not calls and not module._WORKSPACES


def test_stream_scratch_cache_is_bounded_and_keeps_recent_stream(
    workspace, monkeypatch
):
    module, calls = workspace
    kw = arguments()
    for stream in (8, 9, 8, 10):
        monkeypatch.setattr(
            torch.cuda,
            "current_stream",
            lambda device=None, s=stream: SimpleNamespace(cuda_stream=s),
        )
        module.try_contiguous_prefill(kw, lambda device: True)
    assert len(module._WORKSPACES) == 2
    assert {key[2] for key in module._WORKSPACES} == {8, 10}
    assert calls[0] == calls[2]
