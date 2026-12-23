# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das import dspine2, qwen4_aux
from hcu_vllm_das.dspine2.memory import (
    advance_boundary,
    gather_qsa,
    selected_positions,
    ssm_slots,
)
from hcu_vllm_das.dspine2.model import (
    GDN_LAYERS,
    QSA_LAYERS,
    TAPS,
    Qwen4DSpine2DraftModel,
    _weighted_embedding,
    causal_attention,
    gdn_read,
)


def test_draft_chunks_cover_each_request_once():
    from hcu_vllm_das.dspine2.speculator import _chunks

    for n in range(129):
        for limit in (2, 8):
            batches = list(_chunks(n, limit))
            assert [i for s in batches for i in range(s.start, s.stop)] == list(
                range(n)
            )
            assert all(s.stop - s.start in (1, 2, 4, 8) for s in batches)
            assert all(s.stop - s.start <= limit for s in batches)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 8])
def test_embedding_reduction_preserves_rows(n):
    gen = torch.Generator().manual_seed(47)
    emb = torch.randn(64, 16, dtype=torch.bfloat16, generator=gen)
    ids = torch.randint(64, (n, 6, 512), generator=gen)
    weights = torch.rand(n, 6, 512, dtype=torch.bfloat16, generator=gen)
    expected = (weights.float()[..., None] * emb[ids].float()).sum(-2)
    assert torch.equal(_weighted_embedding(emb, ids, weights), expected)


@pytest.mark.parametrize(
    "arch,override,master,expected",
    [
        ("gfx936:sramecc+", None, None, True),
        ("gfx936", "0", None, False),
        ("gfx936", None, "0", False),
        ("gfx936", "1", "false", False),
        ("gfx938", None, "1", False),
        ("gfx938", "1", None, True),
        ("", None, None, False),
    ],
)
def test_tail_graph_policy(monkeypatch, arch, override, master, expected):
    from hcu_vllm_das.dspine2.speculator import _tail_graph_enabled

    for key, value in (
        ("VLLM_HCU_QWEN4_DSPINE2_TAIL_GRAPH", override),
        ("VLLM_HCU_USE_CUSTOM_OPS", master),
    ):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: NS(gcnArchName=arch)
    )
    assert _tail_graph_enabled(torch.device("cuda:0")) is expected
    assert not _tail_graph_enabled(torch.device("cpu"))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_tail_refresh_and_chunk_isolation(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires graph-capable device")
    config = NS(speculative_config=NS(draft_model_config=NS(hf_config=None)))
    model = Qwen4DSpine2DraftModel(vllm_config=config)
    model.correct = lambda h, tok, spine, exp: h + tok[:, None] + spine + exp
    results = []
    for i, n in enumerate([2, 1, 2, 1]):
        x = torch.arange(n * 7, device=device).view(n, 7) + i
        args = x, x[:, 0], x * 3, x * 5
        expected = model.correct(*args)
        out = model._run_tail(*args, capture=device == "cuda" and i < 2)
        results.append((expected, out))
    assert set(model._tails) == ({1, 2} if device == "cuda" else set())
    for expected, out in results:
        torch.testing.assert_close(out, expected)


def test_dense_and_long_selection():
    raw = torch.arange(2051, dtype=torch.int32).repeat(2, 1)
    raw[1, 4:8] = torch.tensor([1, 0, -1, 2999])
    pos = selected_positions(raw, torch.tensor([3, 3000]))
    assert pos[0, :3].tolist() == [0, 1, 2]
    assert pos[0, 3:].eq(-1).all()
    assert pos[1, :6].tolist() == [0, 1, 2, 3, 8, 9]
    assert pos[1, 1536:].tolist() == list(range(2488, 3000))
    assert pos[1].unique().numel() == 2048


def test_paged_qsa():
    cache = torch.arange(12).view(3, 1, 4, 1).expand(-1, 2, -1, 512).bfloat16()
    cache[0].fill_(torch.nan)
    rows, valid = gather_qsa(cache, torch.tensor([[2, 1]]), torch.tensor([[2, 4, -1]]))
    assert rows[0, :, 0, 0].tolist() == [10, 4, 0]
    assert valid.tolist() == [[True, True, False]]
    assert cache[0].isnan().all()


def test_commit_only_accepted_boundary_and_reset_slot():
    pool = torch.tensor([[[1], [2], [3]], [[4], [5], [6]]])
    x = torch.tensor([[7], [99], [99], [8], [9]])
    result = advance_boundary(
        pool,
        torch.tensor([1, 0]),
        torch.tensor([0, 3]),
        torch.tensor([1, 5]),
        torch.tensor([6, 7, 8, 0, 1]),
        x,
    )
    assert result.squeeze(-1).tolist() == [[5, 6, 7], [0, 8, 9]]
    assert pool.squeeze(-1).tolist() == [[0, 8, 9], [5, 6, 7]]


def test_mixed_ssm_slots():
    meta = NS(
        spec_state_indices_tensor=torch.tensor([[11, 12, 13], [21, 22, 23]]),
        non_spec_state_indices_tensor=torch.tensor([7, 9]),
        spec_sequence_masks=torch.tensor([False, True, True, False]),
    )
    assert ssm_slots(meta, torch.tensor([100, 2, 1, 4])).tolist() == [7, 12, 21, 9]
    meta.non_spec_state_indices_tensor = None
    assert ssm_slots(meta, torch.tensor([3, 1])).tolist() == [13, 21]
    meta.non_spec_state_indices_tensor = torch.tensor([5, 7])
    meta.spec_state_indices_tensor = None
    assert ssm_slots(meta, torch.tensor([300, 400])).tolist() == [5, 7]


def test_gdn_delta_is_local_and_causal():
    state = torch.eye(2).view(1, 1, 2, 2)
    q = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]])
    v = q.flip(-1)
    ones = torch.ones(1, 2, 1)
    assert torch.allclose(gdn_read(state, q), q / 2**0.5)
    assert torch.allclose(gdn_read(state, q, (q, v, ones, ones)), v / 2**0.5)
    assert torch.equal(state[0, 0], torch.eye(2))


def test_causal_walk_matches_parallel():
    q, k, v = torch.randn(3, 2, 7, 16).bfloat16()
    full = causal_attention(q, k, v, 2)
    for i in range(7):
        one = causal_attention(q[:, i : i + 1], k[:, : i + 1], v[:, : i + 1], 2)
        torch.testing.assert_close(one, full[:, i : i + 1])


@pytest.mark.parametrize("arch", [dspine2.ARCH, "DFlash" + dspine2.ARCH])
def test_taps_and_width(arch):
    draft = NS(architectures=[arch])
    spec = NS(
        draft_model_config=NS(hf_config=draft),
        method="dflash",
        target_model_config=NS(),
        num_speculative_tokens=8,
    )
    assert qwen4_aux._source(spec) == "hc_mix"
    with pytest.raises(ValueError, match="num_speculative_tokens=7"):
        dspine2.validate(NS(speculative_config=spec))
    draft.aux_hidden_state = "hc_mean"
    with pytest.raises(ValueError, match="hc_mix"):
        qwen4_aux._source(spec)
    draft.architectures = ["DFlash2DraftModel"]
    assert not dspine2.is_dspine2(spec)
    assert qwen4_aux._source(spec) == "hc_mean"


@pytest.mark.skipif(
    not os.getenv("DSPINE2_TEST_DRAFT"), reason="needs local Qwen4 checkpoints"
)
@torch.inference_mode()
def test_checkpoint_propose():
    """Real BF16 weights and target vocabulary, synthetic mixed verification batch."""
    from hcu_vllm_das.dspine2.speculator import DSpine2Speculator
    from safetensors import safe_open

    root = Path(os.environ["DSPINE2_TEST_TARGET"])
    draft = Path(os.environ["DSPINE2_TEST_DRAFT"])
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def weight(key):
        with safe_open(root / index[key], framework="pt") as f:
            return f.get_tensor(key)

    torch.manual_seed(123)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16) * 0.1

    layers = [NS() for _ in range(40)]
    metadata = {}
    for i in QSA_LAYERS:
        layers[i].self_attn = NS(
            layer_name=i,
            kv_cache=rand(3, 2, 16, 512),
            topk_indices_buffer=torch.arange(2051).expand(12, -1),
        )
        metadata[i] = NS(max_seq_len=12, block_table=torch.tensor([[1], [2]]))
    for i in GDN_LAYERS:
        layers[i].linear_attn = NS(prefix=i, kv_cache=(None, rand(10, 32, 128, 128)))
        metadata[i] = NS(
            spec_sequence_masks=torch.tensor([True, False]),
            spec_state_indices_tensor=torch.arange(1, 9)[None],
            non_spec_state_indices_tensor=torch.tensor([9]),
        )
    taps = []
    target = NS(
        model=NS(
            layers=layers,
            embed_tokens=NS(weight=weight("model.language_model.embed_tokens.weight")),
        ),
        lm_head=NS(weight=weight("lm_head.weight")),
        set_aux_hidden_state_layers=taps.extend,
    )
    obj = object.__new__(DSpine2Speculator)
    obj.max_num_reqs = 2
    obj.device = torch.device("cpu")
    obj.draft_tokens = torch.zeros(2, 7, dtype=torch.long)
    obj.draft_model_config = NS(
        model=str(draft),
        hf_config=NS(**json.loads((draft / "config.json").read_text())),
    )
    obj.vllm_config = NS(
        cache_config=NS(enable_prefix_caching=False),
        speculative_config=NS(draft_model_config=obj.draft_model_config),
    )
    obj.model = obj.load_draft_model(target, set())
    assert tuple(taps) == TAPS + GDN_LAYERS
    batch = NS(
        num_reqs=2,
        idx_mapping=torch.tensor([1, 0]),
        query_start_loc=torch.tensor([0, 8, 12]),
        positions=torch.tensor([*range(4, 12), *range(4)]),
    )
    last, aux = rand(12, 2048), [rand(12, 2048) for _ in range(7)]

    def run():
        return obj.propose(
            batch,
            metadata,
            {},
            last,
            aux,
            torch.tensor([3, 0]),
            torch.tensor([5, 0]),
            torch.tensor([[45], [123]]),
            torch.tensor([[35, 24]]),
            None,
            None,
        ).clone()

    first = run()
    assert first.shape == (2, 7) and first.min() >= 0 and first.max() < 248320
    assert first.unique().numel() > 1
    # Poison rejected target rows. Identical proposals must result.
    for x in [last, *aux]:
        x[3:8] = torch.nan
    for layer in obj.qsa.values():
        layer.kv_cache[1, :, 7:12] = torch.nan
    for layer in obj.gdn.values():
        layer.kv_cache[1][4:9] = torch.nan
    assert torch.equal(first, run())


def test_registration_and_dispatch(monkeypatch):
    """Cover the factory binding both before and after model_runner import."""
    import sys

    from hcu_vllm_das.dspine2 import speculator
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.v1.worker.gpu import spec_decode

    registered = {}
    monkeypatch.setattr(ModelRegistry, "register_model", registered.__setitem__)

    def original(vllm_config, device, req_states):
        return "original"

    runner = NS(init_speculator=original)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.model_runner", runner)
    monkeypatch.setattr(spec_decode, "init_speculator", original)
    monkeypatch.setattr(speculator, "DSpine2Speculator", lambda config, device: "b8")
    monkeypatch.setattr(dspine2, "validate", lambda config: None)
    dspine2.install()
    installed = spec_decode.init_speculator
    dspine2.install()
    assert runner.init_speculator is spec_decode.init_speculator is installed
    assert set(registered) == {dspine2.ARCH, "DFlash" + dspine2.ARCH}
    hf = NS(architectures=["DFlash" + dspine2.ARCH])
    cfg = NS(speculative_config=NS(draft_model_config=NS(hf_config=hf)))
    assert installed(cfg, "cpu", None) == "b8"
    hf.architectures = ["DFlash2DraftModel"]
    assert installed(cfg, "cpu", None) == "original"


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e5m2])
def test_gather_e5m2_scales_and_padding(dtype):
    pages = torch.ones(3, 2, 4, 512)
    pages[2] = 2
    pages[0] = float("nan")
    raw = pages.to(torch.float8_e5m2).view(dtype)
    table = torch.tensor([[2, 1]])
    logical = torch.tensor([[3, 4, -1]])
    with pytest.raises(ValueError, match="scales"):
        gather_qsa(raw, table, logical)
    rows, valid = gather_qsa(
        raw, table, logical, torch.tensor([0.5]), torch.tensor(2.0)
    )
    assert valid.tolist() == [[True, True, False]]
    assert rows.dtype == torch.bfloat16
    assert rows[0, :, 0, 0].tolist() == [1, 0.5, 0]
    assert rows[0, :, 1, 256].tolist() == [4, 2, 0]


def test_prefix_hit_slot_reuse_clears_only_new_owner():
    from hcu_vllm_das.dspine2.speculator import DSpine2Speculator

    obj = object.__new__(DSpine2Speculator)
    obj.device = torch.device("cpu")
    obj.vllm_config = NS(cache_config=NS(enable_prefix_caching=True))
    obj._owners = ["gone", "active"]
    obj.boundaries = {i: torch.full((2, 3, 1), 9.0) for i in GDN_LAYERS}
    obj.gdn = {i: NS(prefix=i, kv_cache=(None, torch.zeros(2))) for i in GDN_LAYERS}
    obj.draft_tokens = torch.zeros(2, 7, dtype=torch.long)
    obj.model = lambda *args, **kwargs: torch.zeros(2, 7, dtype=torch.long)
    batch = NS(
        num_reqs=2,
        req_ids=["active", "fresh"],
        idx_mapping_np=[1, 0],
        idx_mapping=torch.tensor([1, 0]),
        query_start_loc=torch.arange(3),
        positions=torch.tensor([2304, 2304]),
    )
    meta = NS(
        spec_state_indices_tensor=None, non_spec_state_indices_tensor=torch.arange(2)
    )
    taps = [torch.ones(2, 1) for _ in range(7)]
    obj.propose(
        batch,
        dict.fromkeys(GDN_LAYERS, meta),
        {},
        taps[0],
        taps,
        torch.ones(2, dtype=torch.long),
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, 1),
        torch.zeros(1, 2),
        None,
        None,
    )
    for pool in obj.boundaries.values():
        assert pool[:, :, 0].tolist() == [[0, 0, 1], [9, 9, 1]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires gfx936")
def test_dspine2_lookup_ragged_strides():
    if (
        getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
        != "gfx936"
    ):
        pytest.skip("requires gfx936")
    from hcu_vllm_das.dspine2 import lookup

    torch.manual_seed(19)
    weight = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="512 candidates"):
        lookup.reduce_embedding(
            weight,
            torch.zeros(1, 511, device="cuda", dtype=torch.long),
            torch.ones(1, 511, device="cuda"),
        )
    with pytest.raises(ValueError, match="matching queries"):
        lookup.score(
            weight,
            torch.zeros(1, 512, device="cuda", dtype=torch.long),
            torch.ones(1, 256, device="cuda"),
        )
    for n in (1, 2, 4, 8):
        ids = torch.randint(0, 4096, (n, 7, 1024), device="cuda")
        query = torch.randn(n, 7, 2048, device="cuda", dtype=torch.bfloat16)
        scores = lookup.score(weight, ids[:, 4], query[:, 4])
        ref = (weight[ids[:, 4]].float() * query[:, 4, None].float()).sum(-1)
        torch.testing.assert_close(scores, ref, atol=1e-4, rtol=1e-4)
        selected = ids[:, :6, :512]
        prob = torch.randn(n, 6, 8704, device="cuda").softmax(-1).bfloat16()[..., -512:]
        got = lookup.reduce_embedding(weight, selected, prob)
        ref = _weighted_embedding(weight, selected, prob)
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU replay")
@pytest.mark.parametrize("wide", [False, True])
def test_draft_graph_shared_pool_dynamic_inputs(wide):
    cfg = NS(speculative_config=NS(draft_model_config=NS(hf_config=None)))
    model = Qwen4DSpine2DraftModel(vllm_config=cfg)
    model._lookup = object()
    if wide:
        model._packed = NS(_ws=NS(max_bs=16))

    def compute(tokens, pos, *, last, aux, qsa_memory, gdn_memory):
        result = tokens + pos + last + aux
        for layer in QSA_LAYERS:
            kv, valid = qsa_memory(layer)
            result = result + (kv * valid).sum(-1)
        for layer in GDN_LAYERS:
            state, history = gdn_memory[layer]
            result = result + state + history
        return result

    model._compute = compute
    results = []
    limit = 16 if wide else 8
    for step, n in enumerate((limit, 1, 4, 2, 8, 3, 5, 6, 7, 1, limit)):
        a = torch.arange(n, device="cuda") + step
        data = a[:, None].expand(-1, 64 - step).contiguous()
        kw = {
            "last": a + 2,
            "aux": a + 3,
            "qsa_memory": lambda i, data=data: (data + i, data > 0),
            "gdn_memory": {i: (a + i, a * i) for i in GDN_LAYERS},
        }
        results.append((compute(a, a, **kw), model(a, a, **kw, capture_tail=step == 0)))
    assert set(model._full) == set(range(1, 9)) | {limit}
    for expected, actual in results:
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e5m2])
def test_draft_qsa_read_vs_torch(dtype):
    if (
        getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
        != "gfx936"
    ):
        pytest.skip("gfx936-only fast path")
    from hcu_vllm_das.dspine2.qsa_read import read

    device = "cuda"
    # Non-contiguous pages, padding, repeated sink tokens and sparse holes.
    kv = torch.randn(6, 2304, 2, 512, device=device).to(torch.float8_e5m2)
    kv = kv.transpose(1, 2)[::2].view(dtype)
    lens = torch.tensor([1, 2048, 2049, 4608, 5300, 5200, 3000, 5000], device=device)
    table = (
        torch.tensor([[2, 1, 0, -1]], device=device, dtype=torch.int32)
        .expand(8, -1)
        .clone()
    )
    table[3, 1] = -1
    raw = torch.arange(2051, dtype=torch.int32, device=device).repeat(8, 1)
    raw[:, 4:7] = raw[:, :3]
    raw[4].fill_(-1)
    raw[6, 800:] = -1
    k = torch.tensor(0.137, device=device)
    v = torch.tensor([1.834], device=device)
    for n in (1, 2, 4, 8):
        expected = gather_qsa(
            kv, table[:n], selected_positions(raw[:n], lens[:n]), k, v
        )
        actual = read(kv, table[:n], raw[:n], lens[:n], k, v)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert read(kv, table, raw, lens, None, v) is None
    assert read(kv, table, raw[:, :-1], lens, k, v) is None
    assert read(kv, table, raw, lens, k, v.cpu()) is None


def test_exact_draft_graph_chunks_cover_ragged_batches():
    from hcu_vllm_das.dspine2.speculator import _chunks

    for n in range(129):
        chunks = list(_chunks(n, 8, exact_graphs=True))
        assert len(chunks) == (n + 7) // 8
        assert [i for s in chunks for i in range(s.start, s.stop)] == list(range(n))


def test_packed_wide_graph_chunks_cover_ragged_batches():
    from hcu_vllm_das.dspine2.speculator import _chunks

    for n in range(129):
        chunks = list(_chunks(n, 16, exact_graphs=True))
        sizes = [s.stop - s.start for s in chunks]
        assert sizes.count(16) == n // 16
        assert all(1 <= k <= 8 or k == 16 for k in sizes)
        assert [i for s in chunks for i in range(s.start, s.stop)] == list(range(n))
