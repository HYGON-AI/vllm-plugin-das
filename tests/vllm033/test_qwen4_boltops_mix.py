# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das import qwen4_new_kernels as hc


def _tensor(*dims, inner=1, dtype=torch.bfloat16):
    # CPU-only metadata: no accelerator initialisation is required.
    tensor = torch.empty((*dims[:-1], dims[-1] * inner), device="meta", dtype=dtype)[..., ::inner]
    return SimpleNamespace(shape=tensor.shape, size=tensor.size, numel=tensor.numel,
                           stride=tensor.stride, dtype=dtype, device="cuda:0", is_cuda=True,
                           is_contiguous=tensor.is_contiguous)


@pytest.fixture
def tp_group(monkeypatch):
    from vllm.distributed import parallel_state

    group = SimpleNamespace(world_size=1)
    monkeypatch.setattr(parallel_state, "_TP", group)
    monkeypatch.setattr(parallel_state, "_PP", SimpleNamespace(world_size=1))
    return group


@pytest.mark.parametrize("inject", [True, False])
def test_hc_mix_requires_initialized_tp1(tp_group, inject, monkeypatch):
    from vllm.distributed import parallel_state

    inputs = [_tensor(24, 8192), _tensor(24, 2048), _tensor(24, 4),
              _tensor(8192), _tensor(272 if inject else 256, 8192), _tensor(8192, 256)]
    # HC projections are replicated, so tensor shapes cannot distinguish TP1/TP2.
    assert hc._bolt_hc_eligible(*inputs, with_inj=inject)
    tp_group.world_size = 2
    assert not hc._bolt_hc_eligible(*inputs, with_inj=inject)
    monkeypatch.setattr(parallel_state, "_TP", None)
    assert not hc._bolt_hc_eligible(*inputs, with_inj=inject)


@pytest.mark.parametrize("rows", [1, 4, 24, 8704, 10240, 10241])
@pytest.mark.parametrize("inject", [True, False])
def test_hc_mix_layout(rows, inject, tp_group):
    inputs = [_tensor(rows, 8192), _tensor(rows, 2048), _tensor(rows, 4),
              _tensor(8192), _tensor(272 if inject else 256, 8192), _tensor(8192, 256)]
    assert hc._bolt_hc_eligible(*inputs, with_inj=inject) == (4 <= rows <= 10240)
    if rows != 24:
        return
    for index, bad in [(1, _tensor(rows, 2048, inner=2)), (2, _tensor(rows, 4, inner=2)),
                       (3, _tensor(8192, dtype=torch.float32)), (4, _tensor(260, 8192)),
                       (5, _tensor(8192, 256, inner=2))]:
        args = inputs.copy()
        args[index] = bad
        assert not hc._bolt_hc_eligible(*args, with_inj=inject)


def test_mix_backend_requires_supported_arch_and_callable(monkeypatch):
    name = "boltops.generic.triton.hc_combine"
    props = SimpleNamespace(gcnArchName="gfx938")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    mod = SimpleNamespace(hc_combine_and_mix=lambda *xs, eps, use_combine: None)
    monkeypatch.setitem(sys.modules, name, mod)
    assert hc._load_bolt_hc_mix() is None
    props.gcnArchName = "gfx936:sramecc+"
    assert hc._load_bolt_hc_mix() == (mod.hc_combine_and_mix, None)
    mod.hc_combine_and_mix = lambda x: None
    assert hc._load_bolt_hc_mix() is None
    monkeypatch.setitem(sys.modules, name, None)
    assert hc._load_bolt_hc_mix() is None


def test_hc_mix_compile_factor_tracks_resolved_backend(monkeypatch):
    loader = hc._load_hc_combine_mix_tp1
    monkeypatch.setattr(hc, "_load_bolt_hc_mix", lambda: (object(), None))
    try:
        for mode, enabled in [("0", False), ("boltops", True)]:
            monkeypatch.setenv("VLLM_HCU_QWEN4_HC_TP1", mode)
            loader.cache_clear()
            assert hc._bolt_hc_mix_enabled() is enabled
        monkeypatch.setattr(hc, "_load_bolt_hc_mix", lambda: None)
        loader.cache_clear()
        assert not hc._bolt_hc_mix_enabled()
    finally:
        loader.cache_clear()
