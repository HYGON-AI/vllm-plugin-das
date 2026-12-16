# SPDX-License-Identifier: Apache-2.0
"""CPU-only D16 dispatch contract, interpreter parity and offline HCU compilation."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch


def test_only_explicit_d16_consumer(monkeypatch):
    from hcu_vllm_das.models.hy_v4_flash import deepep1536_w4a8_moe as native
    from hcu_vllm_das.models.hy_v4_flash.deepep1536_w4a8_moe import _fused_dispatch_enabled

    flags = {'hy4_flash_supernode16': True}
    parallel = NS(data_parallel_size=16, enable_expert_parallel=True, tensor_parallel_size=1,
                  pipeline_parallel_size=1, prefill_context_parallel_size=1,
                  decode_context_parallel_size=1)
    cfg = NS(additional_config=flags, parallel_config=parallel, kv_transfer_config=NS(kv_role='kv_consumer'))
    assert not _fused_dispatch_enabled(None)
    assert not _fused_dispatch_enabled(cfg)
    flags['hyv4_flash_fused_dispatch'] = 1
    with pytest.raises(ValueError, match='boolean'):
        _fused_dispatch_enabled(cfg)
    flags['hyv4_flash_fused_dispatch'] = True
    assert _fused_dispatch_enabled(cfg)
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16', '1')
    monkeypatch.setattr(native, 'get_current_vllm_config_or_none', lambda: cfg)
    parallel_moe = NS(tp_size=1, pcp_size=1, dp_size=16, ep_size=16, ep_rank=0,
                      use_ep=True, enable_eplb=False, is_sequence_parallel=False,
                      all2all_backend='deepep_low_latency')
    moe = NS(moe_parallel_config=parallel_moe, moe_backend='deep_gemm',
             num_experts=512, num_logical_experts=512, num_local_experts=32,
             hidden_dim=1536, intermediate_size=1536, experts_per_token=16,
             in_dtype=torch.bfloat16, activation=NS(value='silu'), has_bias=False,
             is_lora_enabled=False, swiglu_limit=10, swiglu_alpha=None, swiglu_beta=None,
             apply_router_weight_on_input=False, max_num_tokens=72)
    buffer = NS(group=NS(size=lambda: 16, rank=lambda: 0),
                runtime=NS(get_num_rdma_ranks=lambda: 2), low_latency_mode=True, num_rdma_bytes=4096)
    assert native.FlashDeepEP1536Method(moe, buffer, 128)._fused_dispatch is True
    for field, value in [('data_parallel_size', 8), ('prefill_context_parallel_size', 16),
                         ('enable_expert_parallel', False), ('tensor_parallel_size', 2),
                         ('pipeline_parallel_size', 2), ('decode_context_parallel_size', 2)]:
        cfg.parallel_config = NS(**{**vars(parallel), field: value})
        assert not _fused_dispatch_enabled(cfg)
    cfg.parallel_config = parallel
    cfg.kv_transfer_config = NS(kv_role='kv_producer')
    assert not _fused_dispatch_enabled(cfg)
    assert native.FlashDeepEP1536Method(moe, buffer, 128)._fused_dispatch is False
    cfg.kv_transfer_config = None
    assert not _fused_dispatch_enabled(cfg)


@pytest.mark.parametrize('mode', ['default', 'enabled', 'strided', 'empty'])
def test_dispatch_contract_with_fake_transport(monkeypatch, mode):
    from hcu_vllm_das.models.hy_v4_flash import fused_dispatch
    from hcu_vllm_das.models.hy_v4_flash.deepep1536_w4a8_moe import Native1536LLPrepare

    fused = Mock(side_effect=_reference)
    monkeypatch.setattr(fused_dispatch, 'prepare_dispatch_inputs', fused)
    handle = object()
    received = (torch.empty(4, dtype=torch.int8), torch.empty(4))
    buffer = NS(low_latency_dispatch=Mock(
        return_value=(received, torch.empty(32, dtype=torch.int32), handle, NS(event=None), None)))
    layer = Native1536LLPrepare(buffer, 128, 16, fused_dispatch=mode != 'default')
    quant = NS(quant_dtype=torch.int8, per_act_token_quant=True, block_shape=None)
    rows = 0 if mode == 'empty' else 6
    x = torch.ones((rows, 1536), dtype=torch.bfloat16)
    w = torch.ones((rows, 16), dtype=torch.float32)
    ids = torch.zeros((rows, 16), dtype=torch.int64)
    if mode == 'strided':
        w = torch.ones((rows, 32), dtype=torch.float32)[:, ::2]
    ids[::2] = -1
    result = layer.prepare(x, w, ids, 512, None, False, quant)
    assert fused.call_count == int(mode == 'enabled')
    assert result[3] is ids and layer._handle is handle
    args, kwargs = buffer.low_latency_dispatch.call_args
    assert args[1] is ids and args[2] is result[4] and args[3:] == (128, 512)
    assert kwargs['quant_type'] == 1 and kwargs['quant_group_size'] == 0
    expected = _reference(x, w, ids)
    assert torch.equal(args[0], expected[0]) and torch.equal(args[2], expected[1])
    assert args[2].is_contiguous()
    with pytest.raises(RuntimeError, match='unfinished combine'):
        layer.prepare(x, w, ids, 512, None, False, quant)


def _reference(x, weights, ids):
    valid = ids >= 0
    return (torch.where(valid.any(-1, keepdim=True), x, 0),
            torch.where(valid, weights, 0).contiguous())


def test_single_gfx938_signature(tmp_path):
    pytest.importorskip('triton')
    import triton
    from triton.backends import backends
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.runtime.jit import create_function_from_signature
    from hcu_vllm_das.models.hy_v4_flash.fused_dispatch import _prepare_dispatch as kernel
    if "hcu" not in backends:
        pytest.skip("requires HCU compiler, no device needed")
    target = GPUTarget("hcu", "gfx938", 64)
    backend = backends["hcu"].compiler(target)
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)

    def inputs(n):
        x = torch.empty((n, 1536), dtype=torch.int16)
        w = torch.empty((n, 16), dtype=torch.int32)
        ids = torch.empty_like(w, dtype=torch.int64)
        return x, w, ids, torch.empty_like(x), torch.empty_like(w), torch.empty(2, dtype=torch.int32)

    bound, spec, opts = bind(*inputs(1), num_warps=4)
    for rows in (5, 30, 36, 42, 64, 66, 72, 128, 384):
        assert bind(*inputs(rows), num_warps=4)[1] == spec
    opts, sig, constants, attrs = kernel._pack_args(backend, {}, bound, spec, opts)
    ast = ASTSource(kernel, signature=sig, constexprs=constants, attrs=attrs)
    with triton.knobs.cache.scope():
        triton.knobs.cache.dir = str(tmp_path)
        compiled = triton.compile(ast, target=target, options=opts.__dict__)
        assert compiled.asm["hsaco"]
        assert compiled.asm["ttir"].count("tt.atomic_rmw") == 2


def test_dispatch_interpreter():
    pytest.importorskip('triton')
    # Set before Triton imports its own reduction primitives.
    result = subprocess.run(
        [sys.executable, '-B', str(Path(__file__).resolve())], capture_output=True,
        env=dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='-1',
                 HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1'),
        text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def _cpu_parity():
    from hcu_vllm_das.models.hy_v4_flash.fused_dispatch import prepare_dispatch_inputs

    assert not torch.cuda.is_initialized()
    rng = torch.Generator().manual_seed(198)
    for n in (1, 6, 36, 72, 128, 384):
        x = torch.randn((n, 1536), generator=rng, dtype=torch.bfloat16)
        w = torch.randn((n, 16), generator=rng)
        ids = torch.randint(-1, 512, (n, 16), generator=rng)
        # All inactive rows and inactive slots may contain nonfinite values.
        ids[::3] = -1
        x[::3] = float('nan')
        w[::3] = float('-inf')
        if n > 1:
            ids[1] = -1
            ids[1, 15] = 511
            ids[2, 0] = 0
            w[1, :15] = float('nan')
            x[1, :4].view(torch.int16).copy_(torch.tensor([-32768, 1, -32767, 0x7F7F]))
            w[1, 15] = -0.0
            w[2, 0].view(torch.int32).fill_(1)
        before = [t.clone() for t in (x, w, ids)]
        got = prepare_dispatch_inputs(x, w, ids)
        for actual, expected, source in zip(got, _reference(x, w, ids), (x, w)):
            assert actual.is_contiguous() and actual.data_ptr() != source.data_ptr()
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        for source, saved in zip((x, w, ids), before):
            assert torch.equal(source.view(torch.uint8), saved.view(torch.uint8))

    for bad in (-2, 512, -(1 << 63), (1 << 63) - 1):
        ids.fill_(-1)
        ids[3, 1] = bad
        ids[0, 15] = bad
        with pytest.raises(RuntimeError, match='Flash expert ID out of range'):
            prepare_dispatch_inputs(x[:5], w[:5], ids[:5])
    for bad in (float('nan'), float('inf'), float('-inf')):
        for is_weight in (True, False):
            x.zero_()
            w.zero_()
            ids.zero_()
            (w if is_weight else x)[4, -1] = bad
            with pytest.raises(RuntimeError, match='Flash LL input or router weights are nonfinite'):
                prepare_dispatch_inputs(x[:5], w[:5], ids[:5])
            # New launches must not inherit a previous failed flag.
            ids[4] = -1
            prepare_dispatch_inputs(x[:5], w[:5], ids[:5])
    assert not torch.cuda.is_initialized()


if __name__ == '__main__':
    _cpu_parity()
