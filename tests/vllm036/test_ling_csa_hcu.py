# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from hcu_vllm_das.models.ling_csa.csa import csa_select_tokens
from hcu_vllm_das.models.ling_csa.csa_decode import select_decode_indices

pytestmark = pytest.mark.hcu


def test_csa_long_decode_matches_stable_selection():
    scores = torch.zeros((6, 65536), device="cuda")
    scores[:, -1] = 1
    scores[:, 1023:1026] = 2
    lengths = torch.tensor([0, 2051, 2052, 131077, 262143, 262144], device="cuda")
    expected = csa_select_tokens(scores, lengths, ratio=4, budget=2048)
    # Exercise a nonzero row offset and leave the padding untouched.
    output = torch.full((7, 2176), -1, device="cuda", dtype=torch.int32)
    select_decode_indices(scores, lengths - 1, lengths > 0, output[1:], 4, 2048)
    assert torch.equal(output[1:, :2051], expected)
    assert (output[0] == -1).all()
    assert (output[:, 2051:] == -1).all()
