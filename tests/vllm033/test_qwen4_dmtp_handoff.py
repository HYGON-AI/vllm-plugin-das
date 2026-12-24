# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest

from hcu_vllm_das.qwen4_dmtp import _install_mooncake_dmtp_handoff


class DMTP:
    pass


class AsyncOutput:
    pass


@pytest.fixture
def runner():
    calls = Mock()
    output = AsyncOutput()
    output.copy_event = calls.event

    class Runner:
        def sample_tokens(self, grammar_output):
            calls.sample(grammar_output)
            # Core schedules the D2H copy before it submits the draft writes.
            calls.event.record(self.output_copy_stream)
            calls.propose()
            return self.output

    module = NS(GPUModelRunner=Runner, AsyncOutput=AsyncOutput)
    _install_mooncake_dmtp_handoff(module, DMTP)
    _install_mooncake_dmtp_handoff(module, DMTP)
    r = Runner()
    r.speculator = DMTP()
    r.vllm_config = NS(
        kv_transfer_config=NS(kv_connector="MooncakeConnector", kv_role="kv_producer")
    )
    r.main_stream = object()
    r.output_copy_stream = calls.copy_stream
    r.output = output
    r.calls = calls
    return r


def test_producer_extends_private_event_after_proposal(runner):
    assert runner.sample_tokens(grammar_output="grammar") is runner.output
    assert runner.calls.mock_calls == [
        call.sample("grammar"),
        call.event.record(runner.output_copy_stream),
        call.propose(),
        call.copy_stream.wait_stream(runner.main_stream),
        call.event.record(runner.output_copy_stream),
    ]


@pytest.mark.parametrize(
    "kv",
    [
        None,
        NS(kv_connector="MooncakeConnector", kv_role="kv_consumer"),
        NS(kv_connector="MooncakeConnector", kv_role="kv_both"),
        NS(kv_connector="OtherConnector", kv_role="kv_producer"),
    ],
)
def test_preserves_other_transfer_modes(runner, kv):
    runner.vllm_config.kv_transfer_config = kv
    assert runner.sample_tokens(None) is runner.output
    runner.calls.copy_stream.wait_stream.assert_not_called()
    runner.calls.event.record.assert_called_once_with(runner.output_copy_stream)


@pytest.mark.parametrize("speculator", [None, object()])
def test_preserves_other_speculators(runner, speculator):
    runner.speculator = speculator
    assert runner.sample_tokens(None) is runner.output
    runner.calls.copy_stream.wait_stream.assert_not_called()
    runner.calls.event.record.assert_called_once_with(runner.output_copy_stream)


@pytest.mark.parametrize("output", [None, object()])
def test_preserves_non_async_outputs(runner, output):
    runner.output = output
    assert runner.sample_tokens(None) is output
    runner.calls.copy_stream.wait_stream.assert_not_called()
