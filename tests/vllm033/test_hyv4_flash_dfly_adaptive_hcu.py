"""Real native acceptance estimation and sampling under replay-varying HIP graphs.

This does not qualify variable-length target attention or whole-model generation.
"""

from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash.dfly_speculator import HYV4DFlySpeculator
from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import OnlineAcceptanceEstimator


pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None,
                                reason='requires an HCU HIP device')


@pytest.mark.parametrize('probabilistic', [False, True])
def test_native_acceptance_and_sampling_replay(probabilistic):
    device = torch.device('cuda', 0)
    draft = HYV4DFlySpeculator.__new__(HYV4DFlySpeculator)
    draft.enable_adaptive_verification = True
    draft.use_confidence_head = False
    draft.use_local_argmax_reduction = False
    draft.use_fp64_gumbel = False
    draft.draft_watermarker = None
    draft.draft_logits = (torch.zeros(8, 5, 64, device=device)
                          if probabilistic else None)
    draft.anchors = torch.tensor([17, 39, 100, 200], device=device)
    draft.idx_mapping = torch.tensor([2, 0, 3, -1], device=device)
    draft.temperature = torch.tensor([0.6, 0., 0.9, 1.2, 1., 1., 1., 1.], device=device)
    draft.seeds = torch.arange(8, device=device) + 42
    draft._step_cols = torch.arange(5, dtype=torch.int32, device=device)
    draft.draft_token_confidence_probs = torch.full((4, 5), -1., device=device)
    draft.acceptance_estimator = OnlineAcceptanceEstimator(8, 5, device)
    draft.model = NS(compute_logits=lambda hidden: hidden,
                     greedy_draft_tokens=lambda hidden: hidden.argmax(-1))
    logits = torch.linspace(-2., 2., 256, device=device).reshape(4, 64).clone()
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            draft._sample_step(2, logits)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = draft._sample_step(2, logits)
    output_ptr = output.data_ptr()

    for indices, offset in (([2, 0, 3, -1], .5), ([-1, -1, -1, -1], 1.5),
                             ([3, -1, 0, -1], -1.), ([0, 2, -1, -1], 2.)):
        draft.idx_mapping.copy_(torch.tensor(indices, device=device))
        logits.copy_(torch.sin(torch.arange(256, device=device).reshape(4, 64) + offset))
        draft.draft_token_confidence_probs.fill_(-1.)
        draft.acceptance_estimator.features.fill_(-123.)
        graph.replay()
        torch.cuda.synchronize(device)
        actual = output.clone()
        assert output.data_ptr() == output_ptr
        # Existing fixed-DFly sampling must draw exactly the same tokens.
        draft.enable_adaptive_verification = False
        expected = draft._sample_step(2, logits)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        draft.enable_adaptive_verification = True
        weights = draft.acceptance_estimator.slope.cpu()[0].double()
        bias = draft.acceptance_estimator.intercepts.cpu()[2].double()
        temps, values = draft.temperature.cpu().double(), logits.cpu().double()
        probabilities = draft.draft_token_confidence_probs.cpu()
        features = draft.acceptance_estimator.features.cpu()
        live_slots = set()
        for row, slot in enumerate(indices):
            if slot < 0:
                assert probabilities[row, 2] == -1.
                continue
            live_slots.add(slot)
            distribution = (values[row] / (temps[slot] if temps[slot] > 0 else 1.)).softmax(-1)
            qmax = distribution.max()
            feature = torch.log(qmax / (1. - qmax))
            torch.testing.assert_close(features[slot, 2].double(), feature, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(probabilities[row, 2].double(),
                                       torch.sigmoid(weights * feature + bias), rtol=1e-4, atol=1e-4)
        for slot in set(range(8)) - live_slots:
            assert (features[slot] == -123.).all()

    # Verification feedback is on unpadded target rows, not draft padding rows.
    draft.observe_verification(torch.tensor([0, 2], device=device),
                               torch.tensor([3, 1], device=device),
                               torch.tensor([3, 5], device=device))
    torch.cuda.synchronize(device)
    assert draft.acceptance_estimator.counts.cpu().tolist() == [2., 1., 1., 0., 0.]
