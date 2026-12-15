# SPDX-License-Identifier: Apache-2.0
"""CPU controls for the distributed MegaMoE replay verifier."""
import importlib.util
from pathlib import Path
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
    report = replay.compare_references(torch.tensor([160.]), torch.tensor([[176.], [160.]]))
    assert report["swiglustep"]["max_abs"] == 16.
    assert report["swiglu_nv"]["max_abs"] == 0.


@pytest.mark.parametrize("behavior", ["correct", "noop", "partial", "stale"])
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

    graph = SimpleNamespace(replay=run)
    if behavior == "correct":
        checks = replay.check_replays(graph, output, inputs, variants, refs, repeats=3)
        assert seen == [0, 44, 0]
        assert [c["case"] for c in checks] == ["A", "B", "A"]
    else:
        with pytest.raises(AssertionError):
            replay.check_replays(graph, output, inputs, variants, refs, repeats=3)
        assert seen == ([0, 44] if behavior == "stale" else [0])
