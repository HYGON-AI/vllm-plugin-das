# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the optional PCP16 SWA producer."""

import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch


def _config(**parallel):
    topology = dict(tensor_parallel_size=1, prefill_context_parallel_size=16,
                    data_parallel_size=1, pipeline_parallel_size=1,
                    decode_context_parallel_size=1, enable_expert_parallel=True)
    topology.update(parallel)
    return NS(additional_config={"hyv4_flash_fused_swa": True},
              kv_transfer_config=NS(kv_role="kv_producer"),
              parallel_config=NS(**topology))


def test_explicit_hcu_pcp16_ep_producer_only(monkeypatch):
    from hcu_vllm_das.models.hy_v4_flash import swa

    monkeypatch.setattr(swa, "is_hcu_platform", lambda: True)
    assert not swa._fused_swa_enabled(None)
    config = _config()
    assert swa._fused_swa_enabled(config)
    for value in ({}, {"hyv4_flash_fused_swa": False}, {"hyv4_flash_fused_swa": "1"}):
        config.additional_config = value
        assert not swa._fused_swa_enabled(config)
    for role in ("kv_consumer", "kv_both", None):
        config = _config()
        config.kv_transfer_config.kv_role = role
        assert not swa._fused_swa_enabled(config)
    for change in (dict(prefill_context_parallel_size=8), dict(data_parallel_size=16),
                   dict(enable_expert_parallel=False), dict(pipeline_parallel_size=2),
                   dict(decode_context_parallel_size=2), dict(tensor_parallel_size=2)):
        assert not swa._fused_swa_enabled(_config(**change))
    monkeypatch.setattr(swa, "is_hcu_platform", lambda: False)
    assert not swa._fused_swa_enabled(_config())


def test_unsupported_layout_leaves_buffer_untouched():
    from hcu_vllm_das.models.hy_v4_flash.fused_swa import try_fill_window_indices

    out = torch.full((2, 2048), 17, dtype=torch.int32)
    starts = torch.tensor([0, 1, 2], dtype=torch.int32)
    lengths = torch.tensor([7, 8], dtype=torch.int32)
    for dst, begin, lens, window in [
        (out[:, :512], starts, lengths, 512),
        (out, starts.long(), lengths, 512),
        (out, starts, lengths[:1], 512),
        (out, starts, lengths, 128),
        (out, starts, lengths.repeat_interleave(2)[::2], 512),
    ]:
        assert not try_fill_window_indices(dst, begin, lens, 2, window)
        assert torch.all(out == 17)


def test_offline_hcu_signature_and_compilation(tmp_path, monkeypatch):
    triton = pytest.importorskip("triton")
    from triton.backends import backends

    if "hcu" not in backends:
        pytest.skip("requires Triton's HCU backend, no device needed")
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.runtime.jit import create_function_from_signature
    import vllm.triton_utils as utils
    from hcu_vllm_das.models.hy_v4_flash import fused_swa

    with monkeypatch.context() as patch, triton.knobs.runtime.scope():
        patch.setattr(utils, "triton", triton)
        patch.setattr(utils, "tl", tl)
        triton.knobs.runtime.interpret = False
        kernel = runpy.run_path(fused_swa.__file__)["_fill_window_indices"]
    for param in kernel.params[3:5]:
        assert not param.is_constexpr
        assert param.do_not_specialize and param.do_not_specialize_on_alignment
    target = GPUTarget("hcu", "gfx938", 64)
    backend = backends["hcu"].compiler(target)
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)
    args = [torch.empty(64, dtype=torch.int32, device="cpu") for _ in range(3)]
    bound, expected, opts = bind(*args, 12, 2072, 512, 2048)
    for counts in [(1, 1), (12, 2225), (12, 2198), (12, 2082), (10, 1763),
                   (65, 256), (128, 40960)]:
        assert bind(*args, *counts, 512, 2048)[1] == expected
    opts, sig, constexprs, attrs = kernel._pack_args(backend, {}, bound, expected, opts)
    ast = ASTSource(kernel, signature=sig, constexprs=constexprs, attrs=attrs)
    with triton.knobs.cache.scope():
        triton.knobs.cache.dir = str(tmp_path)
        compiled = triton.compile(ast, target=target, options=opts.__dict__)
        assert compiled.asm["hsaco"]


def test_real_triton_interpreter():
    # tl.sum's own JIT decorator also needs interpreter mode at import time.
    pytest.importorskip("triton")
    result = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve())],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="-1",
                 HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1"),
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_cpu():
    import triton
    import triton.language as tl
    import vllm.triton_utils as utils
    from hcu_vllm_das.models.hy_v4_flash import swa

    assert not torch.cuda.is_initialized()
    # No device is present. Replace only vLLM's no-driver placeholders.
    utils.triton, utils.tl = triton, tl
    storage = torch.full((2166, 2048), -71, dtype=torch.int32)
    with patch.object(swa, "is_hcu_platform", return_value=True), \
            patch.object(swa, "get_current_vllm_config_or_none", return_value=_config()):
        fused = swa.FlashWindowIndexer(512, storage[1:-1], "layer")
    with patch.object(swa, "get_current_vllm_config_or_none", return_value=None):
        original = swa.FlashWindowIndexer(512, torch.empty_like(storage[1:-1]), "layer")
    assert fused._fill_window is not None and original._fill_window is None

    # Last example uses trace step 1's rank 0 shape with synthetic segments.
    cases = [
        ([0], [], 0, 0),
        ([0], [], 0, 8),
        ([0, 0, 0], [0, 0], 0, 5),
        ([0, 1], [1], 1, 1),
        ([0, 0, 3, 3, 6, 6], [0, 3, 7, 79053, 0], 6, 13),
        ([0, 3, 5], [2, 135168], 4, 8),
        ([0, 2], [512], 5, 7),
        ([0, 3, 5], [513, 90000], 5, 3),
        ([0] * 66 + [2], [0] * 65 + [124000], 2, 4),
        (list(range(0, 2001, 200)) + [2036, 2072],
         [79050 + 200 * i for i in range(1, 13)], 2072, 2164),
    ]
    for offsets, seq, actual, rows in cases:
        starts = torch.tensor(offsets, dtype=torch.int32)
        lengths = torch.tensor(seq, dtype=torch.int32)
        metadata = NS(seq_lens=lengths, query_start_loc=starts, num_actual_tokens=actual)
        ctx = NS(attn_metadata={"layer": metadata})
        hidden = torch.empty((rows, 1))
        storage.fill_(-71)
        with patch.object(swa, "get_forward_context", return_value=ctx):
            expected = original(hidden, None, None)
            with patch.object(swa, "window_indices", side_effect=AssertionError("fallback")):
                got = fused(hidden, None, None)
        assert torch.equal(got, expected), (offsets, seq, actual, rows)
        assert torch.all(got[:, 512:] == -1)
        assert torch.all(storage[0] == -71) and torch.all(storage[1 + rows:] == -71)
        assert starts.tolist() == offsets and lengths.tolist() == seq
        if rows:
            assert got.data_ptr() == storage[1].data_ptr()
    with patch.object(swa, "get_forward_context", return_value=NS(attn_metadata=None)):
        assert torch.all(fused(torch.empty((3, 1)), None, None) == -1)
    origins = torch.tensor([3520, 89408], dtype=torch.int32)
    metadata = NS(seq_lens=torch.tensor([4096,90000],dtype=torch.int32),
                  query_start_loc=torch.tensor([0,3,5],dtype=torch.int32),
                  num_actual_tokens=5,
                  fp8_extra_metadata=NS(hcu_swa_workspace_origins=origins))
    with patch.object(swa, 'get_forward_context', return_value=NS(attn_metadata={'layer':metadata})):
        expected=original(torch.empty((5,1)),None,None).clone()
        assert torch.equal(fused(torch.empty((5,1)),None,None),expected)
        origins.zero_()
        expected=original(torch.empty((5,1)),None,None).clone()
        assert torch.equal(fused(torch.empty((5,1)),None,None),expected)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    _check_cpu()
