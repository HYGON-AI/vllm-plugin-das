# SPDX-License-Identifier: Apache-2.0
"""Compare both iHC outputs with Core after changing inputs on graph replay."""
import pytest
import torch

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize("tokens", [96, 97, 191, 192, 240, 768, 1025, 4095, 4096, 4097, 8192])
@torch.inference_mode()
def test_ihc_rows_exact(tokens, monkeypatch):
    from hcu_vllm_das.models.hy_v4_flash import ihc_rows as op
    from hcu_vllm_das.models.hy_v4_flash import wave30

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    target = (props.gcnArchName.split(":")[0], props.multi_processor_count) == ("gfx936", 80)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    wave30.prepare()
    calls = []
    if target:
        native = wave30.operator
        assert native is not None, "gfx936/80CU test requires the HIP iHC extension"

        def counted(x, weight, partial):
            calls.append(x.shape[0])
            assert native(x, weight, partial) is None

        monkeypatch.setattr(wave30, "operator", counted)

    x = torch.randn(tokens, 4, 3072, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(8, 12288, device="cuda", dtype=torch.float32)
    scale = torch.randn(2, device="cuda", dtype=torch.float32)
    base = torch.randn(8, device="cuda", dtype=torch.float32)
    args = (x, weight, scale, base, 1.0, 1e-6, 1e-5)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Other HCU targets still exercise the tiled Triton implementation.
        candidate = op.select_pre(x) if target else op._bound_pre()
        assert candidate is not op.core.triton_ihc_pre
        candidate(*args)
        expected_calls = [tokens] if target and tokens >= 192 else []
        assert calls == expected_calls
        calls.clear()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output, post = candidate(*args)
        assert calls == expected_calls
        for _ in range(3):
            x.normal_()
            weight.normal_()
            graph.replay()
            expected, gates = op.core.triton_ihc_pre(*args)
            assert torch.equal(output, expected)
            assert torch.equal(post, gates)
