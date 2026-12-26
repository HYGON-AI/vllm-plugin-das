# SPDX-License-Identifier: Apache-2.0
"""PR350 gather accuracy and native fallback on the vLLM 0.33 ABI."""
import pytest
import torch
from vllm import _custom_ops as ops
from hcu_vllm_das.hy4_cp_gather import (
    _supports_fp8_e4m3, cp_gather_and_upconvert_fp8_kv_cache,
)

pytestmark = pytest.mark.hcu


from tests.vllm036.gfx938.test_hy4_cp_gather_hcu import (
    _fill_cache, _valid_gather_arguments, _assert_native_rejection,
)


@pytest.mark.multi_hcu
@pytest.mark.hcu_count(2)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two GPUs required")
@pytest.mark.parametrize("current_device,cache_device", [(0, 1), (1, 0)])
def test_cp_gather_uses_cache_device_stream(monkeypatch, current_device,
                                          cache_device):
    import hcu_vllm_das.hy4_cp_gather as gather

    device = torch.device("cuda", cache_device)
    if not _supports_fp8_e4m3(device):
        pytest.skip("the plugin kernel targets gfx938 FP8 E4M3")
    monkeypatch.setenv("VLLM_HCU_ENABLE_TRITON_CP_GATHER", "1")
    stream = torch.cuda.Stream(device=device)
    original_kernel = gather._cp_gather_fp8_flat
    launches = []

    class CheckedKernel:
        def __getitem__(self, grid):
            assert torch.cuda.current_device() == cache_device
            assert torch.cuda.current_stream(device).cuda_stream == stream.cuda_stream
            launches.append(grid)
            return original_kernel[grid]

    with torch.cuda.stream(stream):
        cache = torch.empty((3, 64, 656), dtype=torch.uint8, device=device)
        _fill_cache(cache)
        table = torch.tensor([[2, 0], [0, 1]], dtype=torch.int32, device=device)
        starts = torch.tensor([0, 7], dtype=torch.int32, device=device)
        output = torch.full((77, 576), -123, dtype=torch.bfloat16, device=device)
        expected = torch.empty_like(output)
        ops.cp_gather_and_upconvert_fp8_kv_cache(
            cache, expected, table, starts, 2)
        monkeypatch.setattr(
            ops, "cp_gather_and_upconvert_fp8_kv_cache",
            lambda *args: pytest.fail("candidate unexpectedly used native fallback"),
        )
        monkeypatch.setattr(gather, "_cp_gather_fp8_flat", CheckedKernel())
        with torch.cuda.device(current_device):
            cp_gather_and_upconvert_fp8_kv_cache(
                cache, output, table, starts, 2)
            assert torch.cuda.current_device() == current_device
    stream.synchronize()
    assert len(launches) == 1
    assert torch.equal(output.view(torch.int16), expected.view(torch.int16))



@pytest.mark.multi_hcu
@pytest.mark.hcu_count(2)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two GPUs required")
@pytest.mark.parametrize("argument", [1, 2, 3],
                         ids=["dst", "block_table", "workspace_starts"])
def test_cp_gather_rejects_mixed_devices(monkeypatch, argument):
    arguments = _valid_gather_arguments()
    arguments[argument] = arguments[argument].to("cuda:1")
    _assert_native_rejection(monkeypatch, arguments, "same device")
