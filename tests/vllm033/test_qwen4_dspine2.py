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
    causal_attention,
    gdn_read,
)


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
@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda:0"] if os.getenv("DSPINE2_TEST_HCU") else [])
)
def test_checkpoint_propose(device):
    with torch.device(device):
        _checkpoint_propose(torch.device(device))


def _checkpoint_propose(device):
    """Real BF16 weights and target vocabulary, synthetic mixed verification batch."""
    from safetensors import safe_open
    from hcu_vllm_das.dspine2.speculator import DSpine2Speculator

    root = Path(os.environ["DSPINE2_TEST_TARGET"])
    draft = Path(os.environ["DSPINE2_TEST_DRAFT"])
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def weight(key):
        with safe_open(root / index[key], framework="pt") as f:
            return f.get_tensor(key).to(device)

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
    obj.device = device
    obj.draft_tokens = torch.zeros(2, 7, dtype=torch.long)
    obj.draft_model_config = NS(
        model=str(draft),
        hf_config=NS(**json.loads((draft / "config.json").read_text())),
    )
    obj.vllm_config = NS(
        speculative_config=NS(draft_model_config=obj.draft_model_config)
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
    if device.type == "cuda":
        from hcu_vllm_das.dspine2.graph import DraftGraphs

        if os.getenv("VLLM_HCU_DSPINE2_FUSED") == "1":
            lib = obj.model.vocab_ops
            assert lib is not None
            obj.model.vocab_ops = None
            assert torch.equal(first, run())
            obj.model.vocab_ops = lib
        graphs = object.__new__(DraftGraphs)
        graphs.device, graphs.graphs = device, {}
        graphs.capture_draft(obj.model, 2)
        obj.draft_graphs = graphs
        assert torch.equal(first, run())
        aux[0][2].neg_()
        last[2].neg_()
        obj.draft_graphs = None
        second = run()
        obj.draft_graphs = graphs
        assert torch.equal(second, run())
        assert torch.equal(first[1], second[1])
        assert not torch.equal(first[0], second[0])


def test_registration_and_dispatch(monkeypatch):
    """Cover the factory binding both before and after model_runner import."""
    import sys
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.v1.worker.gpu import spec_decode
    from hcu_vllm_das.dspine2 import speculator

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


@pytest.mark.parametrize("per_head", [True, False])
def test_paged_e5m2(per_head):
    raw = torch.ones(3, 2, 4, 512)
    raw[0] = torch.nan
    raw[2] = 2
    pages = raw.to(torch.float8_e5m2).view(torch.uint8)
    k = torch.tensor([2.0, 3.0] if per_head else [2.0])
    v = k * 4
    data, mask = gather_qsa(
        pages, torch.tensor([[2, 1, -1]]), torch.tensor([[3, 4, -1, 8]]), (k, v)
    )
    assert data.dtype == torch.bfloat16
    assert mask.tolist() == [[True, True, False, False]]
    assert torch.equal(data[0, 0, :, 0], 2 * k.expand(2))
    assert torch.equal(data[0, 1, :, 256], v.expand(2))
    assert data[0, 2:].eq(0).all()
    with pytest.raises(ValueError, match="scales"):
        gather_qsa(pages, torch.tensor([[1]]), torch.tensor([[1]]))


def test_imported_prefix_resets_only_reused_request():
    from hcu_vllm_das.dspine2.speculator import DSpine2Speculator

    obj = object.__new__(DSpine2Speculator)
    obj.boundaries = {34: torch.ones(2, 3, 5)}
    calls = []
    state = NS(add_request=lambda idx, req: calls.append((idx, req)))
    for _ in range(2):
        obj.set_attn(state, None, None, None, None)
    state.add_request(1, "remote")
    assert calls == [(1, "remote")]
    assert obj.boundaries[34][1].eq(0).all()
    assert obj.boundaries[34][0].eq(1).all()


@pytest.mark.parametrize(
    "mode,target_eager,draft_eager,switch,expected",
    [
        ("NONE", True, False, "1", False),
        ("FULL_AND_PIECEWISE", False, True, "1", False),
        ("FULL_AND_PIECEWISE", False, False, "0", False),
        ("FULL_AND_PIECEWISE", False, False, "1", True),
        ("PIECEWISE", False, False, "1", True),
    ],
)
def test_graph_dispatch(monkeypatch, mode, target_eager, draft_eager, switch, expected):
    from vllm.config.compilation import CUDAGraphMode
    from hcu_vllm_das.dspine2 import speculator

    obj = object.__new__(speculator.DSpine2Speculator)
    obj.vllm_config = NS(model_config=NS(enforce_eager=target_eager))
    obj.speculative_config = NS(enforce_eager=draft_eager)
    obj.device = "cpu"
    monkeypatch.setenv("VLLM_HCU_DSPINE2_GRAPH", switch)
    monkeypatch.setattr(speculator, "DraftGraphs", lambda *args: args)
    obj.init_cudagraph_manager(getattr(CUDAGraphMode, mode))
    assert (obj.draft_graphs is not None) == expected
    obj.init_cudagraph_manager(CUDAGraphMode.NONE)
    assert obj.draft_graphs is None


def test_graph_staging_clears_long_history():
    from hcu_vllm_das.dspine2.graph import DraftInputs

    buf = DraftInputs(1, "cpu")
    for target, mask in buf.qsa.values():
        target.fill_(torch.nan)
        mask.fill_(True)
    buf.stage(
        torch.tensor([43]),
        torch.tensor([2]),
        last=buf.last,
        aux=buf.aux,
        qsa_memory=lambda _: (
            torch.ones(1, 2, 2, 512),
            torch.ones(1, 2, dtype=torch.bool),
        ),
        gdn_memory=buf.gdn,
    )
    for target, mask in buf.qsa.values():
        assert target[:, :2].eq(1).all() and target[:, 2:].eq(0).all()
        assert mask.sum() == 2


@pytest.mark.skipif(not os.getenv("DSPINE2_TEST_HCU"), reason="needs gfx936")
def test_hip_vocab(monkeypatch):
    from hcu_vllm_das.dspine2.fused import (
        indexed_scores,
        load_vocab_ops,
        weighted_embedding,
    )

    monkeypatch.setenv("VLLM_HCU_DSPINE2_FUSED", "1")
    torch.manual_seed(42)
    table = torch.randn(8192, 2048, dtype=torch.bfloat16, device="cuda")
    lib = load_vocab_ops(table, table)
    assert lib is not None
    for batch, slots, width in [(1, 6, 512), (3, 6, 512), (8, 1, 1024)]:
        q = torch.randn(batch, slots, 2048, dtype=torch.bfloat16, device="cuda")
        ids = torch.randint(8192, (batch, slots, width), device="cuda")
        ids[..., 0] = 8191
        ids[..., 1] = 0
        actual = indexed_scores(lib, table, q, ids)
        ref = indexed_scores(None, table, q, ids)
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=5e-5)
        if width == 512:
            p = (
                torch.randn(batch, slots, 8704, device="cuda")
                .softmax(-1)
                .bfloat16()[..., -512:]
            )
            actual = weighted_embedding(lib, table, p, ids)
            ref = weighted_embedding(None, table, p, ids)
            torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-7)
