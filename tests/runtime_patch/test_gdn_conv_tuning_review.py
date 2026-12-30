# SPDX-License-Identifier: Apache-2.0
"""CPU checks for causal-convolution source specialization and shadow audit."""

import functools
import inspect
import runpy
import sys
from pathlib import Path
from types import FunctionType, ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

_CONV_MODULE = "vllm.model_executor.layers.mamba.ops.causal_conv1d"
_causal_conv1d_fwd_kernel = {}  # Rebound in the launcher's own module.


def causal_conv1d_fn(x, weight, conv_states, cache_indices, launch):
    grid = 0
    _causal_conv1d_fwd_kernel = {grid: launch}
    return _causal_conv1d_fwd_kernel[grid](conv_states, BLOCK_N=256)


def _proxy(x, weight, conv_states, cache_indices, launch):
    return causal_conv1d_fn(x, weight, conv_states, cache_indices, launch)


@pytest.fixture
def launcher(monkeypatch):
    # Give the source-backed test launcher its own module namespace, as in vLLM.
    module = ModuleType(_CONV_MODULE)
    module.causal_conv1d_fn = FunctionType(causal_conv1d_fn.__code__, vars(module))
    monkeypatch.setitem(sys.modules, _CONV_MODULE, module)
    return module.causal_conv1d_fn


@pytest.fixture
def invoke(monkeypatch):
    # Load the helper without registering the plugin's Triton operators.
    path = Path(__file__).resolve().parents[2] / "vllm_hcu/ops/gdn_causal_conv_tuning.py"
    monkeypatch.setitem(sys.modules, "vllm.logger", SimpleNamespace(init_logger=Mock()))
    run = runpy.run_path(str(path))["run"]
    monkeypatch.setitem(run.__globals__, "_gfx936", lambda _: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("VLLM_HCU_GDN_CONV_TILE_AUDIT", "1")

    class CpuInput(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    @torch.no_grad()
    def call(original, launch, tokens=8192):
        x = torch.empty(8192, 1, dtype=torch.bfloat16).expand(8192, tokens)
        weight = torch.empty(8192, 4, dtype=x.dtype)
        states = torch.tensor([[float("nan")], [0.0]], dtype=x.dtype)
        bound = inspect.signature(original).bind(
            x.as_subclass(CpuInput), weight, states, torch.tensor([1, 0]), launch
        )
        return run(original, bound)

    return call


@pytest.mark.parametrize("kind", ["plain", "same_module", "reexport"])
def test_module_proxy_keeps_original_call(invoke, launcher, monkeypatch, kind):
    proxy = _proxy
    if kind == "same_module":
        proxy = FunctionType(_proxy.__code__, launcher.__globals__)
    elif kind == "reexport":
        # The copy has the same name, module metadata and kernel call, but
        # resolves its globals outside vLLM.
        proxy = causal_conv1d_fn
        monkeypatch.setattr(proxy, "__module__", _CONV_MODULE)
        monkeypatch.setattr(sys.modules[_CONV_MODULE], "causal_conv1d_fn", proxy)
    getsource = Mock(wraps=inspect.getsource)
    monkeypatch.setattr(inspect, "getsource", getsource)
    launch = Mock(return_value=torch.zeros(1, dtype=torch.bfloat16))
    assert invoke(proxy, launch) is launch.return_value
    getsource.assert_not_called()
    launch.assert_called_once()
    assert launch.call_args.kwargs == {"BLOCK_N": 256}


def test_decorated_launcher_keeps_wrapper_and_runs_once(invoke, launcher):
    observed = Mock()

    @functools.wraps(launcher)
    def wrapped(*args, **kwargs):
        observed()
        return launcher(*args, **kwargs)

    launch = Mock()
    assert invoke(wrapped, launch) is launch.return_value
    observed.assert_called_once_with()
    launch.assert_called_once()


def test_cached_variant_follows_replaced_kernel(invoke, launcher, monkeypatch):
    def causal_conv1d_fn(x, weight, conv_states, cache_indices, launch):
        return _causal_conv1d_fwd_kernel[0](conv_states, BLOCK_N=256)

    owner = sys.modules[_CONV_MODULE]
    fn = FunctionType(causal_conv1d_fn.__code__, vars(owner))
    owner.causal_conv1d_fn = fn
    kernel = {0: lambda x, **kwargs: x[1] + 2}
    owner._causal_conv1d_fwd_kernel = kernel
    monkeypatch.setenv("VLLM_HCU_GDN_CONV_TILE_AUDIT", "0")
    assert invoke(fn, None).item() == 2
    owner._causal_conv1d_fwd_kernel = {0: lambda *a, **kw: kernel[0](*a, **kw) + 7}
    assert invoke(fn, None).item() == 9
    owner._causal_conv1d_fwd_kernel = kernel
    assert invoke(fn, None).item() == 2
    assert owner.causal_conv1d_fn is fn


def test_closure_preserves_local_binding(invoke):
    local_tile = 256

    def original(x, weight, conv_states, cache_indices, launch):
        return launch(conv_states, BLOCK_N=local_tile)

    launch = Mock()
    assert invoke(original, launch) is launch.return_value
    launch.assert_called_once()


@pytest.mark.parametrize("before,after", [
    ("BLOCK_N=256", "BLOCK_N=512"),
    ("BLOCK_N=256", "BLOCK_N=256, num_warps=4"),
    ("BLOCK_N=256", "OTHER=256"),
    ("_causal_conv1d_fwd_kernel", "_different_kernel"),
])
def test_changed_launch_contract_still_fails(invoke, launcher, monkeypatch, before, after):
    source = inspect.getsource(launcher).replace(before, after)
    monkeypatch.setattr(inspect, "getsource", Mock(return_value=source))
    with pytest.raises(RuntimeError, match="launch site changed"):
        invoke(launcher, Mock())


@pytest.mark.parametrize("error", [OSError, TypeError])
def test_missing_source_uses_original_once(invoke, launcher, monkeypatch, error):
    monkeypatch.setattr(inspect, "getsource", Mock(side_effect=error))
    launch = Mock()
    assert invoke(launcher, launch) is launch.return_value
    launch.assert_called_once()


@pytest.mark.parametrize("tokens,tile", [(8192, 1024), (16384, 2048)])
@pytest.mark.parametrize("changed", [None, "output", "state"])
def test_audit_compares_bf16_bits(invoke, launcher, tokens, tile, changed):
    calls = []

    def launch(states, **options):
        calls.append(options)
        output = torch.zeros(2, 3, dtype=states.dtype).T
        if len(calls) == 2:
            if changed == "output":
                output[0, 0] = -0.0
            if changed == "state":
                states[1, 0] = -0.0
        return output

    if changed:
        with pytest.raises(RuntimeError, match="cached state differs"):
            invoke(launcher, launch, tokens)
    else:
        # The untouched NULL slot holds an unchanged NaN payload.
        invoke(launcher, launch, tokens)
    assert calls == [{"BLOCK_N": 256}, {"BLOCK_N": tile, "num_warps": 8}]
