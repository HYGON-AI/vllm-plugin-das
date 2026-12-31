# SPDX-License-Identifier: Apache-2.0
"""Exercise the ordinary compressed-tensors AITER path on eight real EP ranks."""
import os

import pytest

from tests.vllm036.test_aiter_ct_w4a8_tp_hcu import EP8, _distributed_ep8


@pytest.mark.hcu
@pytest.mark.multi_hcu
@pytest.mark.hcu_count(8)
def test_ct_w4a8_ep8():
    if os.getenv("HCU_VLLM036_AITER_INT8_LIVE") != "1" or "LOCAL_RANK" not in os.environ:
        pytest.skip("use the dedicated ct-w4a8-ep8 tier")
    report = _distributed_ep8()
    assert report["ep"] and report["distributed"] and report["tp"] == EP8.tp
    assert report["rank"] == int(os.environ["LOCAL_RANK"])
    assert len(report["replays"]) == 2
    for replay in report["replays"]:
        assert 0 <= replay["nrmse"] <= .03 and 0 <= replay["local"]["nrmse"] <= .03
