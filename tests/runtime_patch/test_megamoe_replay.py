# SPDX-License-Identifier: Apache-2.0
"""CPU controls for the distributed MegaMoE replay verifier."""
import importlib.util
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def replay():
    path = Path(__file__).parents[1] / "distributed/single_node/tp_ep/deepgemm_megamoe_replay.py"
    spec = importlib.util.spec_from_file_location("megamoe_replay", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_and_backend_fp8_boundary(replay):
    boundary = replay.clamp_boundary("cpu")
    native, backend = boundary["swiglustep"], boundary["swiglu_nv"]
    assert native["scale"] == backend["scale"] == pytest.approx(11.9375 / 448)
    assert (native["bf16"], backend["bf16"]) == (4.5, 4.46875)
    assert (native["fp8"], backend["fp8"]) == (176., 160.)
    expected = torch.tensor([[176.], [160.]])
    with pytest.raises(AssertionError):
        replay.compare_references(expected[1], expected)
    report = replay.compare_references(expected[0], expected)
    assert report["swiglustep"]["max_abs"] == 0.
    assert report["swiglu_nv"]["max_abs"] == 16.


def test_reference_input_and_one_hot_probe_are_independent_of_preprocess(replay):
    x = torch.tensor([[1., 0.], [0., 0.], [1.e-6, 0.]], dtype=torch.bfloat16)
    decoded = replay.reference_input(x)
    assert decoded[0].tolist() == [1., 0.]
    assert decoded[1].tolist() == [0., 0.]
    assert decoded[2, 0].item() == pytest.approx(4.5e-4 / 448.)
    assert replay.reference_input(x[:0]).shape == (0, 2)
    gate = decoded[:1, :1] * torch.tensor([8., 4.])
    up = decoded[:1, :1] * torch.tensor([.640625, 3.03125])
    expected = []
    for act in replay.activation_references(gate, up):
        q, scale = replay.quantize(act, floor=1e-10)
        expected.append((q.float()[:, 0] * scale).bfloat16())
    expected = torch.stack(expected)
    assert expected[:, 0].tolist() == [4.6875, 4.25]
    replay.compare_references(expected[0], expected)
    for invalid in (expected[1], torch.zeros_like(expected[1])):
        with pytest.raises(AssertionError):
            replay.compare_references(invalid, expected)


def test_swiglustep_down_projection_sign_flip(replay):
    # The third activation is zero. Its weight fixes the down scale to 1/256.
    x = replay.reference_input(torch.tensor([[1.]]))
    w1, s1 = replay.quantize(torch.tensor([[8.], [2.], [0.], [.640625], [6.78125], [0.]]))
    w2, s2 = replay.quantize(torch.tensor([[1., -.375, 1.75]]))
    gate, up = (x @ (w1.float() * s1[:, None]).T).bfloat16().chunk(2, dim=-1)
    outputs = []
    for activation in replay.activation_references(gate, up):
        q, scale = replay.quantize(activation, floor=1e-10)
        outputs.append(((q.float() * scale[:, None]) @ (w2.float() * s2[:, None]).T).bfloat16())
    expected = torch.stack(outputs)
    assert expected.flatten().tolist() == [.212890625, -.212890625]
    replay.compare_references(expected[0], expected)
    with pytest.raises(AssertionError):
        replay.compare_references(expected[1], expected)


def test_python_entry_starts_standalone_torchrun(replay, monkeypatch):
    import torch.distributed.run as launcher

    calls = []
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setattr(launcher, "main", calls.append)
    runpy.run_path(replay.__file__, run_name="__main__")
    assert calls == [["--standalone", "--local-addr=127.0.0.1", "--nproc-per-node=8",
                      str(Path(replay.__file__).resolve())]]


@pytest.mark.parametrize("rank,local,world,local_world", [
    (3, 3, 8, 8), (3, 3, 4, 4), (4, 0, 8, 4), (1, 2, 8, 8), (8, 8, 8, 8),
])
def test_single_node_launch_contract(replay, monkeypatch, rank, local, world, local_world):
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("LOCAL_RANK", str(local))
    monkeypatch.setenv("WORLD_SIZE", str(world))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local_world))
    if rank == 3 and world == 8:
        assert replay.worker_rank() == rank
    else:
        with pytest.raises(RuntimeError, match="eight ranks"):
            replay.worker_rank()
    monkeypatch.delenv("LOCAL_RANK")
    with pytest.raises(RuntimeError, match="torchrun"):
        replay.worker_rank()


def test_reference_tolerance_is_local_to_each_token(replay):
    expected = torch.tensor([[1., -1.], [.01, -.01]])
    broken = expected.clone()
    broken[1].zero_()
    with pytest.raises(AssertionError):
        replay.compare_references(broken, torch.stack([expected, expected]))
    # A small, within-tolerance difference must still pass.
    replay.error_report(expected + .001, expected)


def test_replay_varies_uniform_scores_without_changing_row_totals(replay):
    weights = torch.full((5, 8), 1. / 8)
    a, b = replay.replay_variants((torch.ones(5, 16), torch.zeros(5, 8), weights))
    assert torch.equal(a[2], weights)
    assert (a[2] != b[2]).any(dim=1).all()
    torch.testing.assert_close(a[2].sum(1), b[2].sum(1))


@pytest.mark.parametrize("behavior", ["correct", "noop", "partial", "stale", "stale_weights"])
def test_graph_must_rewrite_outputs_and_consume_current_inputs(replay, behavior):
    inputs = (torch.tensor([[2., 3.]]), torch.tensor([[0, 1]]), torch.tensor([[.25, .75]]))
    addresses = [t.data_ptr() for t in inputs]
    variants = replay.replay_variants(inputs)

    def compute(x, ids, scores):
        return x + ids * scores

    refs = [torch.stack([compute(*v)] * 2) for v in variants]
    output = compute(*inputs)
    seen = []

    def run():
        assert addresses == [t.data_ptr() for t in inputs]
        seen.append(inputs[1][0, 0].item())
        if behavior == "correct":
            output.copy_(compute(*inputs))
        elif behavior == "partial":
            output[:, 0].copy_(compute(*inputs)[:, 0])
        elif behavior == "stale":
            output.copy_(refs[0][0])
        elif behavior == "stale_weights":
            output.copy_(compute(inputs[0], inputs[1], variants[0][2]))

    graph = SimpleNamespace(replay=run)
    if behavior == "correct":
        checks = replay.check_replays(graph, output, inputs, variants, refs, repeats=3)
        assert seen == [0, 44, 0]
        assert [c["case"] for c in checks] == ["A", "B", "A"]
    else:
        with pytest.raises(AssertionError):
            replay.check_replays(graph, output, inputs, variants, refs, repeats=3)
        assert seen == ([0, 44] if behavior in ("stale", "stale_weights") else [0])
