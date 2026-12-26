"""Exercise the real Core breakpoint wrapper with changing static operands."""

import torch
import pytest
from vllm.compilation import breakable_cudagraph as core

from hcu_vllm_das.dsv4_breakable import apply_ht_capture, apply_ht_out


def test_breakpoint_replays_dynamic_ht_into_the_same_output(monkeypatch):
    class Capture:
        _capturing = True

        def __init__(self):
            self.callbacks = []

        def add_eager(self, callback):
            self.callbacks.append(callback)
            self._capturing = False
            try:
                return callback()
            finally:
                self._capturing = True

    capture = Capture()
    monkeypatch.setattr(core.BreakableCUDAGraphCapture, "current", lambda: capture)
    monkeypatch.setattr(core, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(core, "_weak_ref_capture_arg", lambda argument: argument)

    class Kernel:
        def apply(self, inputs, first_weight, second_weight, routes):
            assert not capture._capturing
            return inputs * routes + first_weight + second_weight

    inputs = torch.ones(2, 4)
    routes = torch.ones(2, 1)
    first, second = torch.ones(2, 4), torch.full((2, 4), 2.0)
    output = torch.empty_like(inputs)
    address = output.data_ptr()
    assert apply_ht_out(output, Kernel(), inputs, first, second, routes=routes) is None
    torch.testing.assert_close(output, torch.full_like(output, 4))
    assert len(capture.callbacks) == 1
    inputs.fill_(3)
    routes.fill_(2)
    capture._capturing = False
    capture.callbacks[0]()
    torch.testing.assert_close(output, torch.full_like(output, 9))
    assert output.data_ptr() == address


def test_breakpoint_rejects_nonfinalized_or_incompatible_outputs():
    class Kernel:
        def apply(self, *args, **kwargs):
            return None

    with pytest.raises(RuntimeError, match="finalized"):
        apply_ht_out(torch.empty(1, 4), Kernel(), torch.ones(1, 4), None, None)


def test_breakpoint_consumes_real_shared_expert_state_on_every_replay(monkeypatch):
    from types import SimpleNamespace
    from vllm.model_executor.layers.fused_moe.runner import shared_experts as official

    class Capture:
        _capturing = True

        def __init__(self):
            self.callbacks = []

        def add_eager(self, callback):
            self.callbacks.append(callback)
            self._capturing = False
            try:
                return callback()
            finally:
                self._capturing = True

    capture = Capture()
    monkeypatch.setattr(core.BreakableCUDAGraphCapture, "current", lambda: capture)
    monkeypatch.setattr(core, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(core, "_weak_ref_capture_arg", lambda argument: argument)
    monkeypatch.setattr(official.envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", True)
    parallel = SimpleNamespace(enable_eplb=False, use_fi_nvl_two_sided_kernels=False)
    shared = official.SharedExperts(
        torch.nn.Identity(), SimpleNamespace(moe_parallel_config=parallel),
        enable_dbo=False, mk_can_overlap_shared_experts=lambda: True,
    )

    class Kernel:
        def apply(self, inputs, first_weight, second_weight, *, shared_experts,
                  shared_experts_input):
            shared_experts(shared_experts_input, official.SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)
            return inputs * 2

    inputs = torch.ones(2, 4)
    shared_input = torch.ones(2, 4)
    output = apply_ht_capture(Kernel(), inputs, None, None,
                              shared_experts=shared, shared_experts_input=shared_input)
    static_shared = shared.output
    assert shared._output == [None, None]
    address = static_shared.data_ptr()
    for wave in (1, 2, 3):
        inputs.fill_(wave)
        shared_input.fill_(wave + 1)
        capture._capturing = False
        capture.callbacks[0]()
        torch.testing.assert_close(output, torch.full_like(output, 2 * wave))
        torch.testing.assert_close(static_shared, torch.full_like(static_shared, wave + 1))
        assert static_shared.data_ptr() == address
        assert shared._output == [None, None]
