# SPDX-License-Identifier: Apache-2.0
"""PR350 gather accuracy and native fallback on the vLLM 0.33 ABI."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from vllm import _custom_ops as ops
from hcu_vllm_das.hy4_cp_gather import (
    _supports_fp8_e4m3, cp_gather_and_upconvert_fp8_kv_cache,
)
from tests.vllm033.test_hy4_prefill_workspace_gpu import (
    test_native_prefill_coalescing_and_changed_input_graph as _native_workspace_case,
)

pytestmark = pytest.mark.hcu


def _fill_cache(cache):
    device = cache.device
    generator = torch.Generator(device=device).manual_seed(42)
    cache[:, :, :512].random_(0, 256, generator=generator)
    cache[0, 0, :256].copy_(
        torch.arange(256, device=device).to(torch.uint8))
    token = torch.arange(cache.shape[0] * cache.shape[1], device=device,
                         dtype=torch.float32).view(*cache.shape[:2], 1)
    base = torch.tensor([0.0, -0.125, 1.0, 19.75], device=device,
                        dtype=torch.float32)
    step = torch.tensor([1.0, -2.0, 3.0, -4.0], device=device,
                        dtype=torch.float32)
    cache[:, :, 512:528].view(torch.float32).copy_(base + token * step / 4096)
    rope = cache[:, :, 528:].view(torch.int16)
    rope.copy_(torch.arange(rope.numel(), device=device).to(torch.int16)
               .reshape_as(rope))



@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize("lengths", [
    [0, 0, 0], [1], [7, 0, 1, 9], [31, 1, 0, 65], [0, 127, 257, 4097],
    [1] * 33,
])
@pytest.mark.parametrize("strided", [False, True])
def test_cp_gather_bitwise(monkeypatch, block_size, lengths, strided):
    if not _supports_fp8_e4m3(torch.device("cuda:0")):
        pytest.skip("the plugin kernel targets gfx938 FP8 E4M3")
    monkeypatch.setenv("VLLM_HCU_ENABLE_TRITON_CP_GATHER", "1")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        count = len(lengths)
        blocks = (max(lengths) + block_size - 1) // block_size
        storage = torch.empty(max(count * blocks, 1), block_size,
                              672 if strided else 656,
                              dtype=torch.uint8, device="cuda")
        cache = storage[:, :, :656]
        _fill_cache(cache)
        table_storage = torch.zeros(count, blocks + 5,
                                    dtype=torch.int32, device="cuda")
        table = table_storage[:, :blocks]
        table.copy_(torch.randperm(count * blocks, device="cuda",
                                  dtype=torch.int32).reshape_as(table))
        starts = torch.tensor([sum(lengths[:i]) for i in range(count)],
                              dtype=torch.int32, device="cuda")
        dst_storage = torch.full((sum(lengths), 592 if strided else 576), -123,
                                 dtype=torch.bfloat16, device="cuda")
        dst = dst_storage[:, :576]
        expected = torch.empty_like(dst)
        ops.cp_gather_and_upconvert_fp8_kv_cache(
            cache, expected, table, starts, count)
        monkeypatch.setattr(
            ops, "cp_gather_and_upconvert_fp8_kv_cache",
            lambda *args: pytest.fail("candidate unexpectedly used native fallback"),
        )
        cp_gather_and_upconvert_fp8_kv_cache(
            cache, dst, table, starts, count)
        assert torch.equal(dst.view(torch.int16), expected.view(torch.int16))
        if strided:
            assert (dst_storage[:, 576:] == -123).all()



def test_cp_gather_large_table_stride():
    # Triton's interpreter mode must be selected before importing its JIT helpers.
    result = subprocess.run(
        [sys.executable, "-c",
         "import runpy, sys; runpy.run_path(sys.argv[1])['_check_large_table_stride']()",
         str(Path(__file__).resolve())],
        env=dict(os.environ, TRITON_INTERPRET="1"),
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr



def _check_large_table_stride():
    from hcu_vllm_das.hy4_cp_gather import _cp_gather_fp8_flat

    # Execute the real kernel with sparse CPU virtual storage, avoiding an 8 GiB
    # GPU allocation. The int32 stride fits, but request 2's offset does not.
    table = torch.empty_strided((3, 1), (1 << 30, 1), dtype=torch.int32)
    table[:, 0] = torch.tensor([2, 0, 1], dtype=torch.int32)
    cache = torch.zeros((3, 32, 656), dtype=torch.uint8)
    cache[:, :, :512] = 0x38  # FP8 E4M3 1.0
    cache[:, :, 512:528].view(torch.float32).copy_(
        torch.arange(1, 4, dtype=torch.float32)[:, None, None].expand(3, 32, 4))
    cache[:, :, 528:].view(torch.int16).copy_(
        torch.arange(3 * 32 * 64, dtype=torch.int16).view(3, 32, 64))
    starts = torch.arange(3, dtype=torch.int32)
    output = torch.empty((3, 576), dtype=torch.bfloat16)
    _cp_gather_fp8_flat[(1,)](
        cache, output, table, starts, 3, 3, 32,
        table.stride(0), cache.stride(0), cache.stride(1), output.stride(0), 8,
        num_warps=2, enable_fp_fusion=False,
    )
    expected_nope = torch.tensor([3., 1., 2.])[:, None].expand(3, 512)
    assert torch.equal(output[:, :512], expected_nope)
    assert torch.equal(output[:, 512:].view(torch.int16),
                       cache[[2, 0, 1], 0, 528:].view(torch.int16))



def _valid_gather_arguments():
    return [
        torch.zeros((1, 32, 656), dtype=torch.uint8, device="cuda:0"),
        torch.empty((1, 576), dtype=torch.bfloat16, device="cuda:0"),
        torch.zeros((1, 1), dtype=torch.int32, device="cuda:0"),
        torch.zeros((1,), dtype=torch.int32, device="cuda:0"),
        1,
    ]



def _assert_native_rejection(monkeypatch, arguments):
    import hcu_vllm_das.hy4_cp_gather as gather

    monkeypatch.setenv("VLLM_HCU_ENABLE_TRITON_CP_GATHER", "1")
    native = ops.cp_gather_and_upconvert_fp8_kv_cache
    with pytest.raises(RuntimeError) as reference:
        native(*arguments)
    calls = []

    def fallback(*values):
        calls.append(values)
        return native(*values)

    class UnexpectedKernel:
        def __getitem__(self, grid):
            pytest.fail("invalid inputs reached the Triton kernel")

    monkeypatch.setattr(ops, "cp_gather_and_upconvert_fp8_kv_cache", fallback)
    monkeypatch.setattr(gather, "_cp_gather_fp8_flat", UnexpectedKernel())
    with pytest.raises(type(reference.value)):
        cp_gather_and_upconvert_fp8_kv_cache(*arguments)
    assert len(calls) == 1
    assert all(actual is expected
               for actual, expected in zip(calls[0], arguments))



@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("argument", [2, 3],
                         ids=["block_table", "workspace_starts"])
def test_cp_gather_invalid_metadata_dtype(monkeypatch, argument):
    arguments = _valid_gather_arguments()
    arguments[argument] = arguments[argument].to(torch.int64)
    _assert_native_rejection(monkeypatch, arguments)


@pytest.mark.parametrize('arguments', _native_workspace_case.pytestmark[0].args[1])
def test_native_prefill_and_graph_with_opt_in(monkeypatch, arguments):
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin
    hcu_runtime_plugin()
    from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as adapter
    from hcu_vllm_das.hy4_d576_backend import wrap_backend

    monkeypatch.setenv('VLLM_HCU_ENABLE_TRITON_CP_GATHER', '1')
    base = adapter.HcuSparseFlashMLABackend
    owned = wrap_backend(base).get_impl_cls()
    monkeypatch.setattr(base, 'get_impl_cls', staticmethod(lambda: owned))
    # Reuse the native FP8 writer, builder, sink and Graph oracle: the original
    # plan uses Triton while coalesced plans retain the native gather.
    _native_workspace_case(*arguments)


def test_non_deduplicated_prefill_graph_uses_triton_and_native_eager(monkeypatch):
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin
    hcu_runtime_plugin()
    from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as adapter
    from hcu_vllm_das import hy4_cp_gather as gather
    from hcu_vllm_das.hy4_d576_backend import wrap_backend

    if not torch.cuda.is_available() or not _supports_fp8_e4m3(torch.device('cuda:0')):
        pytest.skip('the plugin kernel targets gfx938 FP8 E4M3')
    monkeypatch.setenv('VLLM_HCU_ENABLE_TRITON_CP_GATHER', '1')
    original_kernel = gather._cp_gather_fp8_flat
    original_gather = gather.cp_gather_and_upconvert_fp8_kv_cache
    native_gather = ops.cp_gather_and_upconvert_fp8_kv_cache
    captures = []

    class CheckedKernel:
        def __getitem__(self, grid):
            if torch.cuda.is_current_stream_capturing():
                captures.append(grid)
            return original_kernel[grid]

    def native_eager(*args):
        assert not torch.cuda.is_current_stream_capturing(), 'capture fell back to native gather'
        return native_gather(*args)

    def capture_gather(*args):
        # Warm the same Triton specialization, but leave native eager values as
        # the oracle. The captured graph contains only the Triton gather.
        original_gather(*args)
        if not torch.cuda.is_current_stream_capturing():
            return native_eager(*args)

    base = adapter.HcuSparseFlashMLABackend
    owned = wrap_backend(base).get_impl_cls()
    forward = owned._forward_fp8_kv_separate_prefill_decode
    def non_deduplicated(self, q, cache, indices, metadata):
        assert not getattr(metadata.fp8_extra_metadata, 'hcu_workspace_dedup', False)
        return forward(self, q, cache, indices, metadata)

    gather.bind_prefill.cache_clear()
    try:
        monkeypatch.setattr(gather, '_cp_gather_fp8_flat', CheckedKernel())
        monkeypatch.setattr(gather, 'cp_gather_and_upconvert_fp8_kv_cache', capture_gather)
        monkeypatch.setattr(ops, 'cp_gather_and_upconvert_fp8_kv_cache', native_eager)
        monkeypatch.setattr(owned, '_forward_fp8_kv_separate_prefill_decode', non_deduplicated)
        monkeypatch.setattr(base, 'get_impl_cls', staticmethod(lambda: owned))
        # Distinct request IDs force an explicitly non-coalesced workspace.
        _native_workspace_case([115, 257], [2, 3], [7, 9], 512, False, 0)
        assert len(captures) == 1
    finally:
        gather.bind_prefill.cache_clear()
