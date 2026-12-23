# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "experiments/hy4_tp8/serve_tp8.sh"


@pytest.mark.parametrize("mode", ["eager", "cudagraph", "dfly5"])
def test_installed_tp8_launch(tmp_path, mode):
    cli = tmp_path / "vllm"
    cli.write_text("""#!/bin/bash
set -eu
test "$VLLM_PLUGINS" = hcu_adapter
test -z "${PYTHONPATH-}"
echo "$HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES"
printf '%s\n' "$@"
""")
    cli.chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}"}
    output = subprocess.check_output(["bash", SCRIPT, mode], cwd=tmp_path, env=env, text=True)
    caps, *args = output.splitlines()
    assert "hy4-tp8" in caps.split(",")
    assert ("hy4-dfly" in caps.split(",")) == (mode == "dfly5")

    def option(name):
        return args[args.index(name) + 1]

    assert option("--tensor-parallel-size") == "8"
    graph = mode != "eager"
    arch = "HYV4TP8GraphVLForConditionalGeneration" if graph else "HYV4TP8VLForConditionalGeneration"
    assert json.loads(option("--hf-overrides")) == {"architectures": [arch]}
    assert option("--quantization") == ("hcu_hy4_tp8_graph_w4a8" if graph else "hcu_hy4_tp8_w4a8")
    assert ("--enforce-eager" in args) == (not graph)
    assert ("--compilation-config" in args) == graph
    assert ("--speculative-config" in args) == (mode == "dfly5")
    if graph:
        config = json.loads(option("--compilation-config"))
        assert config["cudagraph_mode"] == "FULL_DECODE_ONLY"
        stride = 6 if mode == "dfly5" else 1
        assert config["cudagraph_capture_sizes"] == [stride * i for i in (1, 2, 4, 8)]
    if mode == "dfly5":
        assert json.loads(option("--speculative-config")) == {
            "method": "dfly", "num_speculative_tokens": 5, "enforce_eager": True,
        }


def test_invalid_mode_rejected():
    result = subprocess.run(["bash", SCRIPT, "dfly6"], capture_output=True, text=True)
    assert result.returncode == 2
    assert "Usage" in result.stderr


def test_tp8_graph_admission():
    from hcu_vllm_das.models.hy4_standard.decode_graph import requested
    from hcu_vllm_das.models.hy_v4_flash.dfly_topology import validate_standard_dfly_parallel

    model = NS(quantization="hcu_hy4_tp8_graph_w4a8", enforce_eager=False,
               architectures=["HYV4TP8GraphVLForConditionalGeneration"])
    parallel = NS(tensor_parallel_size=8, data_parallel_size=1, data_parallel_rank=0,
                  pipeline_parallel_size=1, prefill_context_parallel_size=1,
                  decode_context_parallel_size=1, enable_expert_parallel=False)
    assert requested(model, parallel)
    validate_standard_dfly_parallel(parallel, enforce_eager=False, allow_decode_graph=True)
    with pytest.raises(ValueError):
        validate_standard_dfly_parallel(parallel, enforce_eager=False)
    model.architectures = ["HYV4TP8VLForConditionalGeneration"]
    assert not requested(model, parallel)
    parallel.enable_expert_parallel = True
    with pytest.raises(ValueError):
        validate_standard_dfly_parallel(parallel, enforce_eager=False, allow_decode_graph=True)


def test_tp8_graph_accepts_only_plain_or_eager_dfly5():
    from hcu_vllm_das.models.hy4_standard.tp8_graph import validate_graph_execution

    config = NS(
        parallel_config=NS(
            tensor_parallel_size=8, data_parallel_size=1, pipeline_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            enable_expert_parallel=False, enable_elastic_ep=False, enable_eplb=False,
            use_sequence_parallel_moe=False, enable_dbo=False,
            eplb_config=NS(num_redundant_experts=0),
        ),
        model_config=NS(enforce_eager=False, quantization="hcu_hy4_tp8_graph_w4a8"),
        compilation_config=NS(mode=NS(name="NONE"), cudagraph_mode=NS(name="FULL_DECODE_ONLY")),
        kernel_config=NS(moe_backend="aiter"), use_v2_model_runner=True,
        kv_transfer_config=None, lora_config=None, speculative_config=None,
    )
    assert validate_graph_execution(config)
    spec = NS(method="dfly", enforce_eager=True, num_speculative_tokens=5)
    config.speculative_config = spec
    assert validate_graph_execution(config)
    for change in (dict(method="mtp"), dict(enforce_eager=False), dict(num_speculative_tokens=6)):
        config.speculative_config = NS(**(vars(spec) | change))
        with pytest.raises(ValueError, match="DFly5"):
            validate_graph_execution(config)
